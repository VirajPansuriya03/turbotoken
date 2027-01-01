# TurboToken

A byte-level BPE (byte pair encoding) tokenizer written in C++17, with Python bindings through pybind11.

Status: first version, written in January 2027.

- Trains merges from raw text, with deterministic tie-breaking
- Encodes each chunk in O(n log n) using a linked list and a min-heap
- Encodes batches on several threads with the Python GIL released
- Works on bytes, so any Unicode text round-trips exactly

## Install

Needs Python 3.10+ and a C++17 compiler.

```bash
git clone https://github.com/virajpansuriya1703-bit/turbotoken.git
cd turbotoken
pip install ".[dev]"
```

## Use

```python
from turbotoken import Tokenizer

tok = Tokenizer.train(open("corpus.txt", encoding="utf-8").read(), vocab_size=1000)

ids = tok.encode("hello world")
assert tok.decode(ids) == "hello world"

batches = tok.encode_batch(["first text", "second text"], threads=4)

# Save and restore: the merge list is the whole model.
restored = Tokenizer(tok.merges)
```

`decode` raises `UnicodeDecodeError` if the ids stop in the middle of a character. Use `decode_bytes` for partial sequences.

## How it works

1. Text is split into chunks: whitespace followed by non-whitespace. Merges never cross a chunk.
2. Training counts adjacent pairs over the unique chunks and merges the most frequent pair until the vocabulary is full or no pair repeats.
3. Encoding applies the earliest learned merge first. Outdated heap entries are skipped when popped.

The tests compare the C++ encoder with a simple pure-Python version on random input.

## Limits

- Training recounts pairs after every merge, so it suits small and medium corpora.
- There are no special tokens, and vocabularies from other tokenizers can't be loaded.

## Test

```bash
pytest
```

## License

MIT
