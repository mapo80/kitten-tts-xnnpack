"""Static rANS coding of integer weights, without loss.

A row of integers belongs to one output channel. Rows with a similar spread
share a frequency table. All tensors draw from one library of tables: the
shapes repeat across the model, so separate tables per tensor cost more.

Tables: uint8 count, then per table int8 first symbol, uint8 symbols - 1 and one
frequency per symbol: a byte, or 255 and a little-endian uint16.

Stream: uint8 first table, uint8 bits per index, the packed table index of each
row (low bit first), padding to an even size, LANES little-endian uint32
states, then uint16 words. Symbol i uses state i % LANES. runtime/kitten/unpack.h
holds the decoder.
"""

import numpy as np

BITS = 12
SLOTS = 1 << BITS
LANES = 16
LOW = 1 << 16  # states stay in [LOW, 2**32)


def frequencies(counts):
    """Integer frequencies summing to SLOTS, at least one per present symbol."""
    present = counts > 0
    f = np.where(present, np.maximum(1, np.rint(counts / counts.sum() * SLOTS)), 0)
    while extra := int(f.sum()) - SLOTS:
        # Move the slots whose change costs the fewest bits.
        step = 1 if extra < 0 else -1
        ok = present & (f + step >= 1)
        cost = np.full(len(f), np.inf)
        cost[ok] = counts[ok] * np.log2(f[ok] / (f[ok] + step))
        best = np.argsort(cost, kind="stable")[: min(abs(extra), max(1, ok.sum() // 4))]
        f[best] += step
    return f.astype(np.int64)


def bits(f):
    """Cost of each symbol. Absent symbols are impossible."""
    with np.errstate(divide="ignore"):
        return np.where(f > 0, BITS - np.log2(np.maximum(f, 1)), 1e9)


class Library:
    def __init__(self, tensors):
        """Choose the tables and their number for a list of integer matrices."""
        rows = np.concatenate([histogram(q) for q in tensors])
        sizes = [len(q) for q in tensors]
        best = None
        for count in (4, 8, 12, 16, 24, 32, 48, 64, 96):
            table, index = cluster(rows, count)
            split = np.split(index, np.cumsum(sizes)[:-1])
            total = (
                (rows * bits(table)[index]).sum() / 8
                + len(serialize(table))
                + sum((len(i) * width(i) + 7) // 8 for i in split)
            )
            if best is None or total < best[0]:
                best = total, table
        self.size, self.table = best
        self.data = serialize(self.table)
        self.start = np.cumsum(self.table, axis=1) - self.table

    def encode(self, q):
        """uint8 stream of a [channels, values] matrix."""
        index = (histogram(q) @ bits(self.table).T).argmin(1)
        first, w = int(index.min()), width(index)
        flags = (index[:, None] - first) >> np.arange(w) & 1
        head = (
            bytes([first, w])
            + np.packbits(flags.astype("u1"), None, "little").tobytes()
        )
        head += bytes(len(head) % 2)
        symbol = q.astype(np.int64) + 128
        f = self.table[index[:, None], symbol].ravel()
        start = self.start[index[:, None], symbol].ravel()
        state = np.full(LANES, LOW, np.int64)
        words = []
        for i in range((len(f) - 1) // LANES * LANES, -1, -LANES):
            freq, low = f[i : i + LANES], start[i : i + LANES]
            x = state[: len(freq)]
            full = x >= freq << (32 - BITS)
            words.append((x[full] & 0xFFFF)[::-1])
            x = np.where(full, x >> 16, x)
            state[: len(freq)] = (x // freq << BITS) + x % freq + low
        body = np.concatenate(words)[::-1].astype("<u2").tobytes()
        return np.frombuffer(head + state.astype("<u4").tobytes() + body, "u1")


def histogram(q):
    offset = np.arange(len(q))[:, None] * 256
    flat = (q.astype(np.int64) + 128 + offset).ravel()
    return np.bincount(flat, minlength=len(q) * 256).reshape(len(q), 256)


def width(index):
    return int(index.max() - index.min()).bit_length()


def cluster(rows, count):
    """k-means under coding cost. Tables are sorted by spread."""
    spread = rows @ (np.arange(256) - 128.0) ** 2 / rows.sum(1)
    index = np.argsort(np.argsort(spread, kind="stable")) * count // len(rows)
    for _ in range(30):
        used = np.unique(index)
        table = np.stack([frequencies(rows[index == k].sum(0)) for k in used])
        new = (rows @ bits(table).T).argmin(1)
        if np.array_equal(used[new], index):
            break
        index = new
    used = np.unique(index)
    table = np.stack([frequencies(rows[index == k].sum(0)) for k in used])
    order = np.argsort(table @ (np.arange(256) - 128.0) ** 2, kind="stable")
    table = table[order]
    return table, (rows @ bits(table).T).argmin(1)


def serialize(table):
    out = bytearray([len(table)])
    for f in table:
        symbols = np.flatnonzero(f)
        a, b = int(symbols[0]), int(symbols[-1])
        out += bytes([(a - 128) & 255, b - a])
        for v in map(int, f[a : b + 1]):
            out += bytes([v]) if v < 255 else bytes([255, v & 255, v >> 8])
    return np.frombuffer(bytes(out), "u1")


def decode(stream, tables, channels, values):
    """Inverse of Library.encode, for verification. Takes the serialized tables."""
    table = np.zeros((tables[0], 256), np.int64)
    at = 1
    for f in table:
        symbol, last = int(tables[at].astype("i1")) + 128, int(tables[at + 1])
        at += 2
        for i in range(symbol, symbol + last + 1):
            f[i], at = int(tables[at]), at + 1
            if f[i] == 255:
                f[i], at = int(tables[at]) | int(tables[at + 1]) << 8, at + 2
    assert at == len(tables) and np.all(table.sum(1) == SLOTS)
    start = np.cumsum(table, axis=1) - table
    symbols = np.stack([np.repeat(np.arange(256), f) for f in table])

    first, w = int(stream[0]), int(stream[1])
    head = 2 + (channels * w + 7) // 8
    flags = np.unpackbits(stream[2:head], count=channels * w, bitorder="little")
    index = first + flags.reshape(channels, w) @ (1 << np.arange(w))
    head += head % 2
    body = stream[head:].tobytes()
    state = np.frombuffer(body, "<u4", LANES).astype(np.int64)
    words = np.frombuffer(body, "<u2", offset=4 * LANES).astype(np.int64)
    row = np.repeat(index, values)
    out = np.empty(len(row), np.int64)
    at = 0
    for i in range(0, len(row), LANES):
        t = row[i : i + LANES]
        x = state[: len(t)]
        slot = x % SLOTS
        out[i : i + LANES] = s = symbols[t, slot]
        x = table[t, s] * (x >> BITS) + slot - start[t, s]
        low = np.flatnonzero(x < LOW)
        x[low] = x[low] << 16 | words[at : at + len(low)]
        at += len(low)
        state[: len(t)] = x
    assert at == len(words) and np.all(state == LOW)
    return (out - 128).astype("i1").reshape(channels, values)
