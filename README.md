# tensordiff

[![tests](https://github.com/solomonriaz/tensordiff/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/tensordiff/actions/workflows/tests.yml)

Shows what changed between two `.safetensors` files, one tensor at a time. It
reads them in small pieces: comparing two 1 GB files peaks at 86 MB of memory,
where loading both takes 3.1 GB.

```
$ tensordiff --strip transformer. gpt2.safetensors distilgpt2.safetensors
changed   h.5.attn.c_proj.bias     F32[768]  moved 464.127%, largest 5.51, 100.0% of numbers
changed   h.5.mlp.c_proj.weight    F32[3072,768]  moved 228.090%, largest 8.25, 100.0% of numbers
...
removed   h.10.attn.c_attn.weight  F32[768,2304]
...
153 of 160 tensors differ
```

The seven tensors that do not differ tell a story. Six are fixed attention
masks. The seventh is `wpe.weight`, the position embeddings: DistilGPT2 still
has GPT-2's, identical to the last bit.

## Inspired by Hugging Face

Hugging Face made [safetensors](https://github.com/safetensors/safetensors), a
file format for model weights that is safe to open and simple enough to
describe in a few lines. Because the header says where every tensor is, a tool
can go straight to the part it needs. I wanted a `git diff` for these files.

This is an independent project. It is not affiliated with Hugging Face.

## Use it

```bash
pip install git+https://github.com/solomonriaz/tensordiff
tensordiff old.safetensors new.safetensors
```

| Word | Meaning |
|---|---|
| `added`, `removed` | the tensor is in only one of the files |
| `reshaped` | the shape is different, so the numbers are not compared |
| `retyped` | another number type, with how far the values moved |
| `changed` | same type and shape, other values |

"Moved 2%" means that the difference is 2% of the size of the old tensor (both as
Euclidean norms). `--strip PREFIX` ignores a prefix in tensor names, and `--json`
prints JSON. Like `diff`, it exits with 0 when nothing changed, 1 when something
did and 2 when a file cannot be read.

## Results

From `results.json`, written by `python benchmark.py` on an M4 laptop. Two
files of the given size, against loading both with the safetensors library and
comparing them with NumPy.

| Size of each file | Peak memory | Peak memory, loading both | Time | Time, loading both |
|---:|---:|---:|---:|---:|
| 128 MB | **86 MB** | 413 MB | 0.14 s | **0.09 s** |
| 512 MB | **85 MB** | 1,565 MB | 0.37 s | **0.22 s** |
| 1 GB | **86 MB** | 3,101 MB | 0.69 s | **0.56 s** |

Loading is faster as long as everything fits in memory. The times are with
files the system had just written, so they leave out most of the disk.

## Files you did not make

A file can claim anything in its header. Before reading any numbers, tensordiff
checks that the header has a sensible size, that every tensor's length matches
its shape and type, and that the tensors fill the file with no gaps or overlaps. The
tests try eight kinds of broken files.

## Limitations

- Models split over several files have to be compared file by file.
- Number types smaller than a byte and the newer 8-bit floats are not
  supported. It says so instead of guessing.
- A tensor that was renamed shows up as one removed and one added.

## License

MIT, for the code in this repository.
