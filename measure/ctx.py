#!/usr/bin/env python3
"""Writing speed against the length of the context: ctx.py <base-url> <served> [sizes in thousands of tokens, e.g. 1,5,10,20,50,100]

One request at a time. The context is a slice of a novel (English, then French: long.py's two books), the answer a 600-token summary and comment of it,
thinking off, temperature 1.0, fixed seeds, the first line random so that the prefix cache never helps. For each size, over 4 answers: tokens a second
after the first token, steps a second (the engine's own count, free of the luck of the drafts) and tokens kept per step. JSON lines, then a summary.
"""
import json, os, random, sys, time, urllib.request
BASE, MODEL = sys.argv[1:3]; SIZES = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1,5,10,20,50,100").split(",")]
BOOK = {"english": "https://www.gutenberg.org/cache/epub/2600/pg2600.txt", "french": "https://www.gutenberg.org/cache/epub/17989/pg17989.txt"}
ASK = {"english": "Summarise this passage in detail, then comment on its style and its characters.", "french": "Résume ce passage en détail, puis commente son style et ses personnages."}


def post(path, body):
    return urllib.request.urlopen(urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900)


def drafts():
    t = urllib.request.urlopen(BASE + "/metrics", timeout=20).read().decode(); return sum(float(l.rsplit(" ", 1)[1]) for l in t.splitlines() if l.startswith("vllm:spec_decode_num_drafts_total"))


def book(name):
    path = f"/tmp/measure-data/{name}.txt"
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True); data = urllib.request.urlopen(urllib.request.Request(BOOK[name], headers={"User-Agent": "Mozilla/5.0"}), timeout=120).read()
        with open(path, "wb") as f:
            f.write(data)
    t = open(path, encoding="utf-8", errors="replace").read(); a = t.find("*** START"); return t[t.find("\n", a) + 40000:]   # past the table of contents


def one(size, name, seed):
    text = book(name); n = json.load(post("/tokenize", {"model": MODEL, "prompt": text[:400000], "add_special_tokens": False}))["count"]; cut = int(400000 / n * size * 1000); at = seed * 150000
    body = {"model": MODEL, "messages": [{"role": "user", "content": f"[{random.random()}]\n{text[at:at + cut]}\n\n{ASK[name]}"}], "max_tokens": 600, "ignore_eos": True, "temperature": 1.0, "seed": seed, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    d0 = drafts(); t0 = time.time(); first = last = None; u = {}
    with post("/v1/chat/completions", body) as f:
        for l in f:
            l = l.decode().strip()
            if l.startswith("data: ") and l != "data: [DONE]":
                d = json.loads(l[6:]); u = d.get("usage") or u
                if any((c.get("delta") or {}).get("content") for c in d.get("choices") or []):
                    last = time.time(); first = first or last
    s = drafts() - d0; w = last - first; r = {"size": size, "text": name, "prompt": u["prompt_tokens"], "out": u["completion_tokens"], "first_token": round(first - t0, 2), "writing_s": round(w, 2), "steps": s}
    print(json.dumps(r), flush=True); return r


said = []
for size in SIZES:
    try:
        r = [one(size, name, seed) for name in BOOK for seed in (0, 1)]; w = sum(x["writing_s"] for x in r); out = sum(x["out"] - 1 for x in r); st = sum(x["steps"] for x in r)
        said.append(f"{size}K {out / w:.1f} tok/s ({st / w:.1f} steps/s x {out / st if st else 1:.2f}, first {sum(x['first_token'] for x in r) / len(r):.1f} s)")
    except Exception as e:  # noqa: BLE001
        said.append(f"{size}K ERROR {type(e).__name__} {str(e)[:120]}")
print("context: " + "; ".join(said))
