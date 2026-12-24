import json
import math

import numpy as np
import pytest

import tensordiff
from tensordiff import compare, main, read_header


def save(path, tensors, dtypes=None):
    """A small writer, so the tests do not depend on the library being right."""
    names = {"f8": "F64", "f4": "F32", "f2": "F16", "i8": "I64", "u1": "U8"}
    header, body = {}, b""
    for name, array in tensors.items():
        data = array.tobytes()
        header[name] = {
            "dtype": (dtypes or {}).get(name) or names[array.dtype.str[1:]],
            "shape": list(array.shape),
            "data_offsets": [len(body), len(body) + len(data)],
        }
        body += data
    head = json.dumps(header | {"__metadata__": {"made": "by a test"}}).encode()
    path.write_bytes(len(head).to_bytes(8, "little") + head + body)
    return str(path)


@pytest.fixture
def base():
    rng = np.random.default_rng(0)
    return {n: rng.normal(size=(50, 40)).astype("f4") for n in ("a", "b", "c")}


def test_a_file_matches_itself(tmp_path, base):
    path = save(tmp_path / "x", base)
    assert compare(path, path) == []
    assert main([path, path]) == 0


def test_every_kind_of_change(tmp_path, base, capsys):
    new = dict(base)
    del new["a"]
    new["b"] = base["b"].copy()
    new["b"][3, 4] += 0.5
    new["c"] = base["c"].reshape(40, 50)
    new["d"] = np.zeros(3, "f4")
    old_path, new_path = save(tmp_path / "old", base), save(tmp_path / "new", new)
    found = {c.name: c for c in compare(old_path, new_path)}
    assert {n: c.kind for n, c in found.items()} == {
        "a": "removed", "b": "changed", "c": "reshaped", "d": "added",
    }  # fmt: skip
    assert found["b"].largest == pytest.approx(0.5, abs=1e-6)
    assert found["b"].share == 1 / 2000
    assert found["b"].relative == pytest.approx(0.5 / np.linalg.norm(base["b"]), rel=1e-5)
    assert main([old_path, new_path]) == 1
    assert "4 of 4 tensors differ" in capsys.readouterr().out


def test_pieces_add_up_to_the_same_answer(tmp_path, base, monkeypatch):
    rng = np.random.default_rng(1)
    new = {n: t + rng.normal(size=t.shape).astype("f4") for n, t in base.items()}
    paths = save(tmp_path / "old", base), save(tmp_path / "new", new)
    whole = compare(*paths)
    monkeypatch.setattr(tensordiff, "_PIECE", 7)
    for a, b in zip(whole, compare(*paths)):
        assert a.name == b.name and a.share == b.share
        assert a.relative == pytest.approx(b.relative)


def test_a_new_type_is_reported_with_what_it_cost(tmp_path, base):
    half = {n: t.astype("f2") for n, t in base.items()}
    found = compare(save(tmp_path / "old", base), save(tmp_path / "new", half))
    assert {c.kind for c in found} == {"retyped"}
    assert all(0 < c.relative < 1e-3 for c in found)


def test_bf16_is_read_as_numbers(tmp_path):
    values = np.array([1.0, -2.0, 0.5], "f4")
    raw = (values.view("u4") >> 16).astype("u2")
    old = save(tmp_path / "old", {"x": values})
    new = save(tmp_path / "new", {"x": raw}, {"x": "BF16"})
    (change,) = compare(old, new)
    assert change.kind == "retyped" and change.relative == 0


def test_nan_and_infinity(tmp_path):
    old = np.array([1, np.nan, np.inf], "f4")
    assert compare(save(tmp_path / "a", {"x": old}), save(tmp_path / "b", {"x": old})) == []
    new = np.array([np.nan, np.nan, np.inf], "f4")
    (change,) = compare(save(tmp_path / "a", {"x": old}), save(tmp_path / "b", {"x": new}))
    assert change.share == pytest.approx(1 / 3) and math.isnan(change.relative)


def test_files_that_lie_are_refused(tmp_path, base, capsys):
    good = (tmp_path / "x", base)
    path = save(*good)
    data = (tmp_path / "x").read_bytes()
    bad = {
        "empty": b"",
        "short": data[:-4],
        "long": data + b"0000",
        "huge header": (2**60).to_bytes(8, "little") + data[8:],
        "not json": data[:8] + b"!" + data[9:],
        "wrong place": data.replace(b"[0, 8000]", b"[4, 8004]"),
        "wrong type": data.replace(b'"F32"', b'"F99"'),
        "a list": (2).to_bytes(8, "little") + b"[]",
    }
    for name, content in bad.items():
        broken = tmp_path / "bad"
        broken.write_bytes(content)
        with pytest.raises(ValueError):
            read_header(str(broken))
        assert main([path, str(broken)]) == 2, name
    assert main([path, str(tmp_path / "missing")]) == 2


def test_a_prefix_can_be_ignored(tmp_path, base):
    old = save(tmp_path / "old", base)
    new = save(tmp_path / "new", {f"model.{n}": t for n, t in base.items()})
    assert len(compare(old, new)) == 6
    assert compare(old, new, "model.") == []
    both = save(tmp_path / "both", {"a": base["a"], "model.a": base["b"]})
    with pytest.raises(ValueError, match="share a name"):
        compare(old, both, "model.")


def test_large_integers_are_compared_exactly(tmp_path):
    low, high = -(2**63), 2**63 - 1
    old = save(tmp_path / "old", {"ids": np.array([2**60, 5, low], "i8")})
    new = save(tmp_path / "new", {"ids": np.array([2**60 + 1, 3, high], "i8")})
    (change,) = compare(old, new)
    assert (change.kind, change.share, change.largest) == ("changed", 1, 2.0**64)

    near = save(tmp_path / "near", {"ids": np.array([2**60 + 1, 5, low], "i8")})
    (change,) = compare(old, near)
    assert (change.kind, change.share, change.largest) == ("changed", 1 / 3, 1)
