"""Show what changed between two safetensors files, one tensor at a time.

Reads the files in small pieces, so memory use does not grow with their size. The format is
described at https://github.com/safetensors/safetensors: eight bytes with the header's length, a
JSON header, then the raw numbers.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass

import numpy as np

_TYPES = {
    "F64": "<f8", "F32": "<f4", "F16": "<f2", "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1",
    "U64": "<u8", "U32": "<u4", "U16": "<u2", "U8": "u1", "BOOL": "u1", "BF16": "<u2",
}  # fmt: skip
_PIECE = 1 << 20  # numbers compared at a time
_MAX_HEADER = 100_000_000  # the limit the reference implementation uses


@dataclass(frozen=True)
class Info:
    dtype: str
    shape: tuple[int, ...]
    start: int  # from the beginning of the file
    end: int


@dataclass(frozen=True)
class Change:
    name: str
    kind: str  # "added", "removed", "reshaped", "retyped" or "changed"
    detail: str = ""
    relative: float = 0.0  # size of the difference compared with the old tensor
    largest: float = 0.0
    share: float = 0.0  # of numbers that differ


def read_header(path: str) -> dict[str, Info]:
    """Names, types, shapes and positions. Checks them, since a file can claim anything."""
    size = os.path.getsize(path)
    with open(path, "rb") as file:
        first = file.read(8)
        length = int.from_bytes(first, "little")
        if len(first) < 8 or length > min(size - 8, _MAX_HEADER):
            raise ValueError(f"{path}: not a safetensors file")
        try:
            header = json.loads(file.read(length))
            header.pop("__metadata__", None)
            found = {
                name: Info(
                    raw["dtype"],
                    tuple(raw["shape"]),
                    8 + length + raw["data_offsets"][0],
                    8 + length + raw["data_offsets"][1],
                )
                for name, raw in header.items()
            }
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
            raise ValueError(f"{path}: the header is damaged") from error
    at = 8 + length
    for name, info in sorted(found.items(), key=lambda item: (item[1].start, item[1].end)):
        if info.dtype not in _TYPES:
            raise ValueError(f"{path}: {name} has the unknown type {info.dtype}")
        wanted = math.prod(info.shape) * np.dtype(_TYPES[info.dtype]).itemsize
        if min(info.shape, default=0) < 0 or info.start != at or info.end - info.start != wanted:
            raise ValueError(f"{path}: the position of {name} does not add up")
        at = info.end
    if at != size:
        raise ValueError(f"{path}: {size - at} bytes at the end belong to no tensor")
    return found


def _pieces(path: str, info: Info) -> Iterator[np.ndarray]:
    dtype = np.dtype(_TYPES[info.dtype])
    with open(path, "rb") as file:
        file.seek(info.start)
        left = (info.end - info.start) // dtype.itemsize
        while left:
            piece = np.fromfile(file, dtype, min(left, _PIECE))
            if not len(piece):
                raise ValueError(f"{path}: the file ends too early")
            left -= len(piece)
            yield piece


def _numbers(piece: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "BF16":  # the top half of a 32-bit float
        piece = (piece.astype("<u4") << 16).view("<f4")
    return piece.astype(np.float64)


def _tensors(path: str, prefix: str) -> dict[str, Info]:
    header = read_header(path)
    short = {name.removeprefix(prefix): info for name, info in header.items()}
    if len(short) != len(header):
        raise ValueError(f"{path}: two tensors share a name without {prefix!r}")
    return short


def compare(old: str, new: str, prefix: str = "") -> list[Change]:
    """What changed. A prefix is taken off the names in both files, since the same model is often
    saved with and without one."""
    before, after = _tensors(old, prefix), _tensors(new, prefix)
    changes = [Change(n, "removed", _shape(before[n])) for n in before.keys() - after.keys()]
    changes += [Change(n, "added", _shape(after[n])) for n in after.keys() - before.keys()]
    for name in before.keys() & after.keys():
        a, b = before[name], after[name]
        if a.shape != b.shape:
            changes.append(Change(name, "reshaped", f"{_shape(a)} -> {_shape(b)}"))
            continue
        gap = norm = largest = 0.0
        differ = count = 0
        for x, y in zip(_pieces(old, a), _pieces(new, b)):
            count += len(x)
            if a.dtype == b.dtype and np.array_equal(x.view("u1"), y.view("u1")):
                x = _numbers(x, a.dtype)
                norm += float(np.nansum(x * x))
                continue
            if a.dtype == b.dtype and a.dtype[0] in "IU":
                # Floats cannot tell large integers apart, and unsigned ones cannot overflow here.
                same, p, q = x == y, x.astype("u8"), y.astype("u8")
                delta = np.where(y > x, q - p, p - q).astype(np.float64)
                x = _numbers(x, a.dtype)
            else:
                x, y = _numbers(x, a.dtype), _numbers(y, b.dtype)
                same = (x == y) | (np.isnan(x) & np.isnan(y))
                with np.errstate(invalid="ignore"):
                    delta = np.where(same, 0.0, y - x)
            differ += len(x) - int(same.sum())
            gap += float(np.sum(delta * delta))
            norm += float(np.nansum(x * x))
            largest = max(largest, float(np.max(np.abs(delta))))
        if differ or a.dtype != b.dtype:
            relative = math.sqrt(gap / norm) if norm else (math.inf if gap else 0.0)
            kind = "changed" if a.dtype == b.dtype else "retyped"
            detail = _shape(a) if a.dtype == b.dtype else f"{_shape(a)} -> {b.dtype}"
            changes.append(Change(name, kind, detail, relative, largest, differ / max(count, 1)))
    # Most changed first, and NaN before everything.
    size = {c.name: math.inf if math.isnan(c.relative) else c.relative for c in changes}
    return sorted(changes, key=lambda c: (c.kind, -size[c.name], c.name))


def _shape(info: Info) -> str:
    return f"{info.dtype}[{','.join(map(str, info.shape))}]"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tensordiff", description=(__doc__ or "").split("\n")[0])
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--strip", default="", metavar="PREFIX", help="take this off tensor names")
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args(argv)
    try:
        changes = compare(args.old, args.new, args.strip)
        total = len(_tensors(args.old, args.strip).keys() | _tensors(args.new, args.strip).keys())
    except (OSError, ValueError) as error:
        print(f"tensordiff: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps([asdict(c) for c in changes], indent=2))
    else:
        width = max((len(c.name) for c in changes), default=0)
        for c in changes:
            line = f"{c.kind:9} {c.name:{width}}  {c.detail}"
            if c.kind in ("changed", "retyped"):
                line += (
                    f"  moved {c.relative:.3%}, largest {c.largest:.3g}, {c.share:.1%} of numbers"
                )
            print(line)
        print(f"{len(changes)} of {total} tensors differ")
    return 1 if changes else 0  # like diff


if __name__ == "__main__":
    raise SystemExit(main())
