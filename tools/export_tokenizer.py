"""Train the byte-level BPE, export models/tokenizer.bin, and dump tokenizer
test vectors to models/tok_reference.bin for the C++ round-trip gate (Phase 3).

  python tools/export_tokenizer.py
"""

import os
import struct

import tokenizer as T

N_MERGES = 30  # -> vocab_size 288, matching the model

# Training corpus: English, code, whitespace, unicode. Bytes.
CORPUS = [
    b"the quick brown fox jumps over the lazy dog",
    b"the cat sat on the mat and the dog ran",
    b"tokenization turns text into tokens and back again",
    b"def add(a, b):\n    return a + b\n",
    b"for i in range(10): print(i)",
    b"hello world, hello there, hello again",
    b"the the the and and to to of of in in",
    "café naïve résumé — élan".encode("utf-8"),
    "emoji: 😀 🚀 ✨".encode("utf-8"),
    b"     leading and trailing spaces     ",
    b"numbers 12345 and 67890 and 42",
]

# Round-trip test cases, including deliberately malformed UTF-8 (raw bytes).
CASES = [
    b"hello world",
    b"tokenization",
    b"the dog and the cat",
    b"def add(a, b): return a + b",
    "café".encode("utf-8"),
    "😀🚀".encode("utf-8"),
    b"   leading spaces",
    b"12345",
    b"\xff\xfe\x00\x80 malformed \xc3\x28 utf8",  # invalid UTF-8 on purpose
    b"",
]


def write_tok_reference(path, merges):
    b = bytearray()
    b += b"LTKR"
    b += struct.pack("<I", 1)
    b += struct.pack("<I", len(CASES))
    for text in CASES:
        ids = T.encode(text, merges, add_bos=False)
        # sanity: round-trip must hold for our own reference
        assert T.decode(ids, merges) == text, repr(text)
        b += struct.pack("<I", len(text)) + text
        b += struct.pack("<I", len(ids))
        for i in ids:
            b += struct.pack("<i", i)
    with open(path, "wb") as f:
        f.write(b)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    models = os.path.join(root, "models")
    os.makedirs(models, exist_ok=True)

    merges = T.train(CORPUS, N_MERGES)
    T.write_tokenizer(os.path.join(models, "tokenizer.bin"), merges)
    write_tok_reference(os.path.join(models, "tok_reference.bin"), merges)

    vocab = T.MERGE_BASE + len(merges)
    print(f"trained {len(merges)} merges -> vocab_size {vocab}")
    print(f"wrote {os.path.join(models, 'tokenizer.bin')}")
    print(f"wrote {os.path.join(models, 'tok_reference.bin')}")
    demo = b"hello world"
    print(f"  encode({demo!r}) = {T.encode(demo, merges)}")


if __name__ == "__main__":
    main()
