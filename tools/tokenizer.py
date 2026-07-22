"""Byte-level BPE tokenizer: trainer, encoder, decoder, and exporter.

Layout of the vocabulary (matches the model's vocab_size):
  ids 0..255    single raw bytes  (every byte is representable -> exact round-trip)
  id  256       BOS   (decodes to nothing)
  id  257       EOS   (decodes to nothing)
  ids 258..     learned merges, in priority order (earlier = higher priority)

Build-time only (ADR-017). The C++ tokenizer in src/tokenizer.cpp implements the
SAME encode/decode and must reproduce these results (Section 18).

tokenizer.bin format (little-endian):
  magic 'LTOK'; u32 version=1; u32 vocab_size; i32 bos; i32 eos;
  u32 merge_base_id; u32 n_merges; per merge: u32 left_id, u32 right_id
"""

import struct

BASE = 256          # number of byte tokens
BOS_ID = 256
EOS_ID = 257
MERGE_BASE = 258    # first merge token id


def train(corpus, n_merges):
    """corpus: list[bytes]. Returns merges: list[(left_id, right_id)]."""
    docs = [list(b) for b in corpus]
    merges = []
    for _ in range(n_merges):
        counts = {}
        for d in docs:
            for i in range(len(d) - 1):
                pair = (d[i], d[i + 1])
                counts[pair] = counts.get(pair, 0) + 1
        if not counts:
            break
        # Deterministic: highest count, then smallest pair (stable across runs).
        best = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
        new_id = MERGE_BASE + len(merges)
        merges.append(best)
        for d in docs:
            i = 0
            out = []
            while i < len(d):
                if i < len(d) - 1 and d[i] == best[0] and d[i + 1] == best[1]:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(d[i])
                    i += 1
            d[:] = out
    return merges


def make_ranks(merges):
    return {pair: i for i, pair in enumerate(merges)}


def encode(data, merges, add_bos=False):
    """data: bytes. Returns list[int] token ids."""
    ranks = make_ranks(merges)
    ids = list(data)
    while len(ids) >= 2:
        best_rank = None
        best_pos = -1
        for i in range(len(ids) - 1):
            r = ranks.get((ids[i], ids[i + 1]))
            if r is not None and (best_rank is None or r < best_rank):
                best_rank = r
                best_pos = i
        if best_pos < 0:
            break
        ids[best_pos:best_pos + 2] = [MERGE_BASE + best_rank]
    if add_bos:
        ids = [BOS_ID] + ids
    return ids


def id_to_bytes_table(merges):
    table = {i: bytes([i]) for i in range(BASE)}
    table[BOS_ID] = b""
    table[EOS_ID] = b""
    for i, (l, r) in enumerate(merges):
        table[MERGE_BASE + i] = table[l] + table[r]
    return table


def decode(ids, merges):
    table = id_to_bytes_table(merges)
    return b"".join(table.get(i, b"") for i in ids)


def write_tokenizer(path, merges):
    b = bytearray()
    b += b"LTOK"
    b += struct.pack("<I", 1)
    b += struct.pack("<I", MERGE_BASE + len(merges))  # vocab_size
    b += struct.pack("<ii", BOS_ID, EOS_ID)
    b += struct.pack("<I", MERGE_BASE)
    b += struct.pack("<I", len(merges))
    for l, r in merges:
        b += struct.pack("<II", l, r)
    with open(path, "wb") as f:
        f.write(b)
