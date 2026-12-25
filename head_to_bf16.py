#!/usr/bin/env python3
"""A checkpoint whose output head is MXFP8, with that head written back in BF16 so that vLLM can quantize it again at load.

    head_to_bf16.py <source dir> <served dir>

vLLM refuses to quantize a head the checkpoint already quantizes. MXFP8 is e4m3 with one power-of-two scale per 32 inputs, so every value fits BF16
exactly and nothing is lost. The served directory holds two new files (the head, and the shard it came from without it), an index and
two configuration files that no longer list the head as quantized, and relative links to the source for everything else. Standard library only and one
row block at a time.
"""
import hashlib
import json
import os
import struct
import sys

HEAD, SCALE, NEW = "lm_head.weight", "lm_head.weight_scale", "lm_head-bf16.safetensors"
BLOCK = 32


def bf16_bits(byte, scale):
    """The BF16 bit pattern of one e4m3fn byte times 2 ** (scale - 127); None when it has no exact, finite, normal BF16 form."""
    sign, exp, man = byte >> 7, (byte >> 3) & 15, byte & 7
    if exp == 15 and man == 7:
        return None  # NaN
    if exp == 0:
        if man == 0:
            return sign << 15
        shift = 4 - man.bit_length()  # a subnormal, made normal
        exp, man = 1 - shift, (man << shift) & 7
    e = exp - 7 + scale - 127 + 127
    return (sign << 15) | (e << 7) | (man << 4) if 0 < e < 255 else None


def tables(scale):
    bits = [bf16_bits(b, scale) for b in range(256)]
    bad = bytes(b for b in range(256) if bits[b] is None)
    return bytes((v or 0) & 255 for v in bits), bytes((v or 0) >> 8 for v in bits), bad


class Out:
    """A file written once, hashed on the way, given its name only when it is whole."""

    def __init__(self, path):
        self.path, self.f, self.h = path, open(path + ".part", "wb"), hashlib.sha256()

    def write(self, data):
        self.f.write(data)
        self.h.update(data)

    def close(self):
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.close()
        os.replace(self.path + ".part", self.path)
        return self.h.hexdigest()


def header(tensors):
    raw = json.dumps(tensors, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw


def dump(value, path):
    with open(path + ".part", "w") as f:
        json.dump(value, f, indent=1)
    os.replace(path + ".part", path)


def main():
    src, dst = (os.path.abspath(p) for p in sys.argv[1:3])
    done = os.path.join(dst, ".derived")
    if os.path.exists(done):
        print(f"{dst}: already derived")
        return
    os.makedirs(dst, exist_ok=True)
    index = json.load(open(f"{src}/model.safetensors.index.json"))
    names = index["weight_map"]
    shard = names[HEAD]
    assert names[SCALE] == shard, "the head and its scales are in two shards"
    sums = {}
    with open(f"{src}/{shard}", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        tensors, base = json.loads(f.read(n)), 8 + n
        meta = tensors.pop("__metadata__", None)
        head, scale = tensors[HEAD], tensors[SCALE]
        rows, cols = head["shape"]
        assert head["dtype"] == "F8_E4M3" and scale["dtype"] == "U8" and scale["shape"] == [rows, cols // BLOCK], (head, scale)

        out = Out(f"{dst}/{NEW}")
        out.write(header({"__metadata__": {"format": "pt"}, HEAD: {"dtype": "BF16", "shape": [rows, cols], "data_offsets": [0, rows * cols * 2]}}))
        f.seek(base + scale["data_offsets"][0])
        scales = f.read(rows * cols // BLOCK)
        table = {s: tables(s) for s in set(scales)}
        f.seek(base + head["data_offsets"][0])
        per_row = cols // BLOCK
        for r in range(rows):
            row, line = f.read(cols), bytearray(cols * 2)
            low, high = [], []
            for i, s in enumerate(scales[r * per_row:(r + 1) * per_row]):
                lo, hi, bad = table[s]
                part = row[i * BLOCK:(i + 1) * BLOCK]
                assert len(part.translate(None, bad)) == BLOCK, f"row {r}: a value has no exact BF16 form"
                low.append(part.translate(lo))
                high.append(part.translate(hi))
            line[0::2], line[1::2] = b"".join(low), b"".join(high)
            out.write(line)
        sums[NEW] = out.close()

        # The shard again without the head, every other tensor's bytes copied as they are.
        kept = sorted(((k, v) for k, v in tensors.items() if not k.startswith("lm_head.")), key=lambda kv: kv[1]["data_offsets"][0])
        new, at = ({"__metadata__": meta} if meta else {}), 0
        for k, v in kept:
            a, b = v["data_offsets"]
            new[k] = {**v, "data_offsets": [at, at + b - a]}
            at += b - a
        out = Out(f"{dst}/{shard}")
        out.write(header(new))
        for _, v in kept:
            a, b = v["data_offsets"]
            f.seek(base + a)
            left = b - a
            while left:
                chunk = f.read(min(left, 1 << 24))
                assert chunk, f"{shard} ends early"
                out.write(chunk)
                left -= len(chunk)
        sums[shard] = out.close()

    del names[SCALE]
    names[HEAD] = NEW
    dump(index, f"{dst}/model.safetensors.index.json")
    for name in ("config.json", "hf_quant_config.json"):
        c = json.load(open(f"{src}/{name}"))
        q = c.get("quantization_config", c)
        q = q.get("quantization", q)
        assert q["quantized_layers"].pop("lm_head"), f"{name} does not quantize the head"
        dump(c, f"{dst}/{name}")
    for entry in os.listdir(src):
        link = os.path.join(dst, entry)
        if not entry.startswith(".") and not os.path.lexists(link):
            os.symlink(os.path.relpath(os.path.join(src, entry), dst), link)
    with open(done + ".part", "w") as f:
        f.writelines(f"{v}  {k}\n" for k, v in sorted(sums.items()))
    os.replace(done + ".part", done)
    print(f"{dst}: head {rows} x {cols} back in BF16, {len(kept)} tensors kept in {shard}")


if __name__ == "__main__":
    main()
