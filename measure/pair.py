#!/usr/bin/env python3
"""pair.py <base arm dir> <other arm dir>: two runs of long.py compared item by item. facts with an exact McNemar test, depth in nats per token over
blocks of 1,000 tokens (positive: the second is worse). Compare two runs of one arm first: a smaller difference between two arms means nothing."""
import glob, gzip, json, math, os, sys
A, B = sys.argv[1:3]


def items(d, part):
    r = [json.loads(l) for l in open(f"{d}/long.jsonl") if l.startswith('{"part": "' + part + '"')]; return [x for x in r if not x.get("args") and not x.get("error")]   # a failed request is neither right nor wrong


a, b = ({(x["kind"], x["size"], x["doc"], x["depth"]): x["ok"] for x in items(d, "facts")} for d in (A, B))
for kind in ("lookup", "track", "list", ""):
    k = [q for q in a if q in b and q[0].startswith(kind)]; lost = sum(a[q] and not b[q] for q in k); won = sum(b[q] and not a[q] for q in k); n = lost + won
    print(f"{kind or 'all'}: {sum(a[q] for q in k)} -> {sum(b[q] for q in k)} of {len(k)}, lost {lost}, won {won}, p {min(1, 2 * sum(math.comb(n, i) for i in range(min(lost, won) + 1)) / 2 ** n):.3f}")
crc = [{x["text"]: x["crc"] for x in items(d, "depth")} for d in (A, B)]
for f in sorted(glob.glob(f"{A}/depth-*.json.gz")):
    name = os.path.basename(f)[6:-8]
    if not os.path.exists(f"{B}/{os.path.basename(f)}") or crc[0].get(name) != crc[1].get(name):
        print(f"{name}: not the same tokens in both"); continue
    x, y = (json.load(gzip.open(f"{d}/{os.path.basename(f)}", "rt")) for d in (A, B)); g = [p - q for p, q in zip(x[1:], y[1:])]; said = []
    for lo, hi in ((0, 100000), (100000, 200000)):
        m = [sum(g[i:i + 1000]) / len(g[i:i + 1000]) for i in range(lo, min(hi, len(g)), 1000)]; u = sum(m) / len(m)
        said.append(f"{lo // 1000}-{hi // 1000}K {u:+.5f} +- {math.sqrt(sum((v - u) ** 2 for v in m) / (len(m) - 1) / len(m)):.5f}")
    print(f"{name}: " + ", ".join(said))
