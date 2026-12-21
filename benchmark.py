"""Time and peak memory as the files grow, against loading both with the safetensors library.

Writes results.json. Needs `pip install safetensors` and 2 GB of free disk.
"""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

MB = 1 << 20
OURS = "import sys, tensordiff; print(len(tensordiff.compare(*sys.argv[1:3])))"
LOAD = """
import sys
import numpy as np
from safetensors.numpy import load_file
a, b = load_file(sys.argv[1]), load_file(sys.argv[2])
print(sum(not np.array_equal(a[n], b[n]) for n in a))
"""


def write(path, tensors, size, change):
    """`tensors` float32 tensors of `size` numbers. With `change`, every third is nudged."""
    header, at = {}, 0
    for i in range(tensors):
        header[f"layer.{i}"] = {
            "dtype": "F32",
            "shape": [size],
            "data_offsets": [at, at + 4 * size],
        }
        at += 4 * size
    head = json.dumps(header).encode()
    with open(path, "wb") as file:
        file.write(len(head).to_bytes(8, "little") + head)
        for i in range(tensors):
            data = np.random.default_rng(i).standard_normal(size, "f4")
            if change and i % 3 == 0:
                data[:: size // 100] += 0.01
            file.write(data.tobytes())


def measure(code, *paths):
    """Seconds, peak megabytes and the printed answer, in a process of its own."""
    wrapped = f"{code}\nimport resource\nprint(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)"
    begin = time.perf_counter()
    done = subprocess.run(
        [sys.executable, "-c", wrapped, *map(str, paths)],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    seconds = time.perf_counter() - begin
    answer, peak = map(int, done.stdout.split())
    unit = 1 if sys.platform == "darwin" else 1024  # macOS counts bytes, Linux kilobytes
    return round(seconds, 2), round(peak * unit / MB), answer


if __name__ == "__main__":
    table = []
    with tempfile.TemporaryDirectory() as folder:
        old, new = Path(folder, "old"), Path(folder, "new")
        for megabytes in (128, 512, 1024):
            tensors = 16
            size = megabytes * MB // 4 // tensors
            write(old, tensors, size, False)
            write(new, tensors, size, True)
            for name, code in (("tensordiff", OURS), ("load both", LOAD)):
                seconds, peak, answer = measure(code, old, new)
                assert answer == 6  # tensors 0, 3, 6, 9, 12 and 15
                table.append(
                    {"file_mb": megabytes, "method": name, "seconds": seconds, "peak_mb": peak}
                )
                print(table[-1])
    with open("results.json", "w") as file:
        json.dump(table, file, indent=2)
