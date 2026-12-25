#!/usr/bin/env python3
"""Prompts of 100K, 150K and 200K tokens: long.py <base-url> <served> <out dir> [facts,convert,depth,drift,speed] [docs per size]

facts  A ledger of invented payments and order updates, the same documents for every arm (fixed seeds, sizes counted with the server's tokenizer).
       Nine questions a document, thinking off, temperature 0, exact match:
         lookup  the amount of the one payment that matches a supplier, a city and a date, nine others matching two of the three (4 depths)
         track   the last status of an order that changed five to eight times across the document, its last change at four depths
         list    every amount paid to one supplier that appears six times, scattered (right only if the six and nothing else are given)
convert  200 marked lines in the middle of the document written again as JSON, one document a size: about 8,800 tokens copied in one answer.
depth  How likely the model finds real text, token by token, up to 200K tokens: an English novel, a French novel, the engine's own Python. The mean
       of -log p per slice of 25K tokens, and every value kept in depth-<text>.json.gz so that two arms of the same model are compared token by token.
       A fourth text, recall, is 3,000 payments then the same lines in another order: every amount of its second half was written 100K tokens earlier.
drift  Eight long reasoning answers of 12,000 tokens, half of them after a 100K document, then the same tokens read back as a prompt. The running states
       are rounded once per decode step when writing and once per prompt chunk when reading, so the mean of log p written - log p read is the KL between
       the two paths: it must stay flat along the answer. The 32-bit arm gives the floor.
speed  A long answer about a document the prefix cache never saw, the same document and seed for every arm: first token and tokens per second after it,
       the middle of three for each size, then three at once at 150K. Prompt chunks are a multiple of the cache block, which the state type changes.
Two arms are compared item by item with pair.py, and only against the difference between two runs of one arm.
One JSON line per item, a summary line per part. Needs no package.
"""
import difflib, glob, gzip, json, os, random, re, sys, threading, time, urllib.error, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
BASE, MODEL, OUT = sys.argv[1:4]; PARTS = (sys.argv[4] if len(sys.argv) > 4 else "facts,convert,depth,drift,speed").split(","); DOCS = int(sys.argv[5]) if len(sys.argv) > 5 else 12
SIZES = (100, 150, 200); BUCKET = 25000
SUP = [f"{a} {b}" for a in ("Harbour", "Maple", "Northern", "Granite", "Coastal", "Prairie", "Summit", "Birch") for b in ("Supplies", "Logistics", "Printing", "Electric", "Catering", "Glassworks")]
CITY = "Halifax Moncton Gatineau Sudbury Regina Kelowna Saskatoon Rimouski Trois-Rivières Thunder-Bay Lethbridge Charlottetown".split()
MONTH = "January February March April May June July August September October November December".split()
STATUS = "received confirmed packed shipped delayed inspected returned delivered cancelled refunded".split()
RARE = ["Juniper Masonry", "Cobalt Upholstery", "Falcon Drywall", "Lantern Bookbinding", "Osprey Plumbing", "Quartz Landscaping"]
DAY = [f"{d} {m} {y}" for y in range(2021, 2027) for m in MONTH for d in range(1, 29)]


def post(path, body, timeout=900, stream=False):
    r = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        f = urllib.request.urlopen(r, timeout=timeout); return f if stream else json.load(f)
    except urllib.error.HTTPError as e:   # the engine's own words, never "Bad Request" alone
        raise RuntimeError(f"HTTP {e.code} {e.read()[:200].decode(errors='replace')}") from None


def guarded(f, *a):
    """The result, or None with the error printed: one failing request never loses the others."""
    try:
        return f(*a)
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"part": f.__qualname__.split(".")[0], "args": [str(x)[:40] for x in a], "error": f"{type(e).__name__} {str(e)[:250]}"}), flush=True)


def lines_per_size():
    """Lines that make each size. The 40 orders weigh the same at every length, so a line count taken from a short sample gives prompts 8 to 11 % too long."""
    a, b = (tokens("\n".join(ledger(1, n)[0]))["count"] for n in (2000, 6000))
    return {s: int(6000 + (s * 1000 - b) * 4000 / (b - a)) for s in SIZES}


def tokens(text):
    return post("/tokenize", {"model": MODEL, "prompt": text, "add_special_tokens": False, "return_token_strs": False})


def amount(r):
    return f"{r.randint(1000, 98999):,}.{r.randint(0, 99):02d}"


def pay(s, c, d, a):
    return f"On {d}, {s} was paid CAD {a} for work done in {c}."


def ledger(seed, n_lines):
    """The lines of a document and its questions: (kind, depth, question, answer as a list)."""
    r = random.Random(seed); lines = [None] * n_lines; taken = set(); used = set(); qs = []

    def put(i, text):
        while i in taken:
            i = (i + 1) % n_lines
        taken.add(i); lines[i] = text; return i

    def money():
        while (a := amount(r)) in used:
            pass
        used.add(a); return a
    exact = set()
    for depth in (0.12, 0.38, 0.63, 0.9):
        s, c, d = r.choice(SUP), r.choice(CITY), r.choice(DAY); a = money(); exact.add((s, c, d)); put(int(n_lines * depth), pay(s, c, d, a))
        for k in range(9):
            s2, c2, d2 = s, c, d
            if k < 3:
                d2 = r.choice([x for x in DAY if x != d])
            elif k < 6:
                c2 = r.choice([x for x in CITY if x != c])
            else:
                s2 = r.choice([x for x in SUP if x != s])
            put(r.randrange(n_lines), pay(s2, c2, d2, money()))
        qs.append(("lookup", depth, f"How much was {s} paid on {d} for work done in {c}? Answer with the amount alone.", [a]))
    orders = r.sample(range(1000, 9999), 40)
    for k, o in enumerate(orders):
        last = (0.2, 0.45, 0.7, 0.93)[k] if k < 4 else r.uniform(0.1, 0.99); steps = r.randint(5, 8); at = sorted(r.uniform(0.01, last - 0.01) for _ in range(steps - 1)) + [last]
        prev = None; idx = []
        for x in at:   # the positions first, so that the order of the lines is the order of the changes
            i = int(n_lines * x)
            while i in taken or (idx and i <= idx[-1]):
                i += 1
            taken.add(i); idx.append(i)
        for i in idx:
            prev = r.choice([x for x in STATUS if x != prev]); lines[i] = f"Order {o} is now {prev}."
        if k < 4:
            qs.append(("track", last, f"What is the last status given for order {o}? Answer with the status alone.", [prev]))
    rare = r.choice(RARE); got = []
    for k in range(6):
        a = money(); got.append(a); put(int(n_lines * (k + r.random()) / 6), pay(rare, r.choice(CITY), r.choice(DAY), a))
    qs.append(("list", 0, f"List every amount paid to {rare}, one per line, with nothing else.", got))
    for i in range(n_lines):
        while lines[i] is None:
            s, c, d = r.choice(SUP), r.choice(CITY), r.choice(DAY)
            if (s, c, d) not in exact:
                lines[i] = pay(s, c, d, money())
    return lines, qs


def right(kind, want, text):
    if kind == "track":
        said = [w for w in re.findall(r"[a-z]+", text.lower().replace("canceled", "cancelled")) if w in STATUS]; return said == want or (len(set(said)) == 1 and said[0] == want[0])
    said = [x.replace(",", "") for x in re.findall(r"(?<!\d)\d[\d,]*\.\d\d(?!\d)", text)]; want = [x.replace(",", "") for x in want]
    return sorted(said) == sorted(want) if kind == "list" else set(said) == set(want)


def facts():
    N = lines_per_size(); score = {}; lock = threading.Lock(); t0 = time.time(); fails = 0

    def one(job):
        nonlocal fails
        size, i = job; n = N[size]; lines, qs = ledger(size * 100 + i, n); text = "\n".join(lines)
        for kind, depth, q, want in qs:
            try:
                d = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": f"{text}\n\n{q}"}], "max_tokens": 400, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
                a = (d["choices"][0]["message"].get("content") or "").strip(); u = d["usage"]; end = d["choices"][0]["finish_reason"]; ok = end == "stop" and right(kind, want, a); err = None if a else "empty answer"
            except Exception as e:  # noqa: BLE001
                a, u, ok, end, err = "", {}, False, None, str(e)[:200]
            with lock:
                k = score.setdefault((kind, size), [0, 0]); k[0] += ok; k[1] += 1; fails += err is not None
                print(json.dumps({"part": "facts", "kind": kind, "size": size, "doc": i, "depth": depth, "ok": ok, "want": want, "got": a[:200], "end": end, "prompt": u.get("prompt_tokens"),
                                  "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "error": err}), flush=True)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(one, [(s, i) for i in range(DOCS) for s in SIZES]))
    kinds = " ".join(f"{k} " + "/".join(f"{score[(k, s)][0]}" for s in SIZES) + f" of {score[(k, SIZES[0])][1]}" for k in ("lookup", "track", "list"))
    return f"facts at 100K/150K/200K: {kinds}" + (f", {fails} ERRORS" if fails else "") + f" ({time.time() - t0:.0f} s)"


def convert():
    N = lines_per_size(); t0 = time.time()

    def one(size):
        r = random.Random(size); n = N[size] - 200; lines, _ = ledger(size * 100 + 77, n); part = [(r.choice(SUP), r.choice(CITY), r.choice(DAY), amount(r)) for _ in range(200)]
        a = n // 2; text = "\n".join(lines[:a] + ["=== SECTION B ==="] + [pay(*x) for x in part] + ["=== END OF SECTION B ==="] + lines[a:])
        q = 'Write every payment of section B again, in the same order, one JSON object per line: {"date": "...", "supplier": "...", "city": "...", "amount": "..."}. Write all 200 lines and nothing else.'
        d = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": f"{text}\n\n{q}"}], "max_tokens": 16000, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        cents = lambda x: round(float(re.sub(r"[^\d.]", "", str(x))) * 100); part = [(*x[:3], cents(x[3])) for x in part]; got = []
        for l in re.findall(r"\{[^{}]*\}", d["choices"][0]["message"].get("content") or ""):   # bullets, fences, arrays and indented JSON alike
            try:
                x = json.loads(l); got.append((str(x["supplier"]), str(x["city"]), str(x["date"]), cents(x["amount"])))
            except Exception:  # noqa: BLE001
                got.append((l,))
        # the longest runs in common, so that one line skipped or written twice costs one line and never all those after it
        ok = sum(m.size for m in difflib.SequenceMatcher(None, part, got, autojunk=False).get_matching_blocks())
        first = next((i for i, w in enumerate(part) if i >= len(got) or got[i] != w), None)
        print(json.dumps({"part": "convert", "size": size, "right": ok, "lines": len(got), "first_wrong": first, "out": d["usage"]["completion_tokens"], "end": d["choices"][0]["finish_reason"]}), flush=True)
        return f"{ok}{'' if len(got) == 200 else f' ({len(got)} lines)'}"
    with ThreadPoolExecutor(3) as ex:
        oks = list(ex.map(lambda s: guarded(one, s) or "ERROR", SIZES))
    return f"convert at 100K/150K/200K: {'/'.join(oks)} of 200 ({time.time() - t0:.0f} s)"


def book(url, name):
    path = f"/tmp/measure-data/{name}.txt"
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True); req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        data = urllib.request.urlopen(req, timeout=120).read()   # read before the file exists: a failed download must not leave an empty text for the next arms
        with open(path, "wb") as f:
            f.write(data)
    t = open(path, encoding="utf-8", errors="replace").read(); a = t.find("*** START"); a = t.find("\n", a) if a >= 0 else 0; b = t.find("*** END"); return t[a:b if b > 0 else None]


def source():
    import importlib.util
    root = os.path.dirname(importlib.util.find_spec("vllm").origin); out = []
    for f in sorted(glob.glob(f"{root}/v1/**/*.py", recursive=True)):
        out.append(f"# file: {os.path.relpath(f, root)}\n" + open(f, encoding="utf-8", errors="replace").read())
    return "\n".join(out)


def recall():
    """Every amount of the second half is written 100K tokens earlier and nowhere else."""
    a = ledger(9, 3000)[0]; b = a[:]; random.Random(9).shuffle(b); return "\n".join(a + b)


def depth():
    texts = {"english": lambda: book("https://www.gutenberg.org/cache/epub/2600/pg2600.txt", "english"), "french": lambda: book("https://www.gutenberg.org/cache/epub/17989/pg17989.txt", "french"), "code": source, "recall": recall}
    line = []; os.makedirs(OUT, exist_ok=True)

    def one(name):
        ids = tokens(texts[name]()[:1_400_000])["tokens"][:200_000]; t0 = time.time()
        d = post("/v1/completions", {"model": MODEL, "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0}); pl = d["choices"][0]["prompt_logprobs"]
        assert len(pl) == len(ids), (len(pl), len(ids))
        lp = [None if e is None else e[str(t)]["logprob"] for e, t in zip(pl, ids)]
        with gzip.open(f"{OUT}/depth-{name}.json.gz", "wt") as f:
            json.dump([None if x is None else round(x, 4) for x in lp], f)
        nll = [sum(-x for x in lp[a:a + BUCKET] if x is not None) / max(1, sum(x is not None for x in lp[a:a + BUCKET])) for a in range(0, len(lp), BUCKET)]
        print(json.dumps({"part": "depth", "text": name, "tokens": len(ids), "crc": zlib.crc32(str(ids).encode()), "nll": [round(x, 4) for x in nll], "seconds": round(time.time() - t0, 1)}), flush=True)
        return f"{name} {sum(nll) / len(nll):.4f} (last 25K {nll[-1]:.4f})"
    for name in texts:
        line.append(guarded(one, name) or f"{name} ERROR")
    return "depth, mean -log p: " + ", ".join(line)


HARD = ["Find all pairs of positive integers (a, b) with a^2 + b^2 + 1 divisible by ab. Prove the result, then list the pairs below 100000.",
        "Design a lock-free queue for many producers and many consumers in C++20: code, memory orders justified one by one, a proof that nothing is lost or read twice, tests."]


def drift():
    N = lines_per_size(); t0 = time.time(); S = 2000; cut = {}; lock = threading.Lock(); bad = 0

    def one(size, k, seed):
        text = "\n".join(ledger(size * 100 + 55 + seed, N[size])[0]) + "\n\n" if size else ""
        ids = post("/tokenize", {"model": MODEL, "messages": [{"role": "user", "content": text + HARD[k]}], "add_generation_prompt": True, "chat_template_kwargs": {"enable_thinking": True}})["tokens"]
        c = post("/v1/completions", {"model": MODEL, "prompt": ids, "max_tokens": 12000, "ignore_eos": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "seed": seed, "logprobs": 0, "return_token_ids": True})["choices"][0]
        out, wrote = c["token_ids"], c["logprobs"]["token_logprobs"]; assert len(out) == len(wrote), (len(out), len(wrote))
        pl = post("/v1/completions", {"model": MODEL, "prompt": ids + out, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0})["choices"][0]["prompt_logprobs"][len(ids):]
        gap = [w - e[str(t)]["logprob"] for w, e, t in zip(wrote, pl, out)]
        with gzip.open(f"{OUT}/drift-{size}-{k}-{seed}.json.gz", "wt") as f:
            json.dump({"tokens": out, "gap": [round(x, 5) for x in gap]}, f)
        kl = [round(sum(gap[a:a + S]) / len(gap[a:a + S]), 5) for a in range(0, len(gap), S)]
        with lock:
            for a in range(0, len(gap), S):
                cut.setdefault((size, a // S), []).extend(gap[a:a + S])
            print(json.dumps({"part": "drift", "size": size, "q": k, "seed": seed, "out": len(out), "kl": kl}), flush=True)
        return True
    with ThreadPoolExecutor(4) as ex:
        bad = sum(not x for x in ex.map(lambda j: guarded(one, *j), [(size, k, seed) for size in (0, 100) for k in range(len(HARD)) for seed in (1, 2)]))
    return "drift per 2,000 tokens, " + "; ".join(f"{size}K before: " + " ".join(f"{sum(v) / len(v):.4f}" for (s, _), v in sorted(cut.items()) if s == size) for size in (0, 100)) + (f", {bad} ERRORS" if bad else "") + f" ({time.time() - t0:.0f} s)"


def speed():
    N = lines_per_size(); rows = []

    def one(size, tag):
        lines, _ = ledger(size * 100 + 33 + tag, N[size])
        body = {"model": MODEL, "messages": [{"role": "user", "content": f"[{random.random()}]\n" + "\n".join(lines) + "\n\nWrite a detailed report of about 800 words on what these records show: suppliers, cities, dates, orders."}],
                "max_tokens": 900, "temperature": 0.7, "seed": tag, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.time(); first = last = None; u = {}
        with post("/v1/chat/completions", body, stream=True) as f:
            for l in f:
                l = l.decode().strip()
                if l.startswith("data: ") and l != "data: [DONE]":
                    d = json.loads(l[6:]); u = d.get("usage") or u
                    if any((c.get("delta") or {}).get("content") for c in d.get("choices") or []):
                        last = time.time(); first = first or last
        n = u.get("completion_tokens", 0)
        if first is None or last == first or not n:
            raise RuntimeError(f"no stream to time: {n} tokens")
        return {"part": "speed", "size": size, "prompt": u.get("prompt_tokens"), "first_token": round(first - t0, 2), "out": n, "tok_s": round((n - 1) / (last - first), 1), "start": t0, "end": last}
    for s in SIZES:
        for k in range(3):
            x = guarded(one, s, k); rows.append((s, x))
            if x:
                x["at_once"] = 1; print(json.dumps(x), flush=True)
    mid = lambda s, f: (sorted(x[f] for t, x in rows if x and t == s) or [None])[sum(bool(x) for t, x in rows if t == s) // 2]
    with ThreadPoolExecutor(3) as ex:
        three = [x for x in ex.map(lambda k: guarded(one, 150, k), range(3)) if x]
    for x in three:
        x["at_once"] = 3; print(json.dumps(x), flush=True)
    return "speed: " + ", ".join(f"{s}K first {mid(s, 'first_token')} s {mid(s, 'tok_s')} tok/s" for s in SIZES) + "; 3 at 150K: " + (f"first {max(x['first_token'] for x in three)} s at worst, all written after {max(x['end'] for x in three) - min(x['start'] for x in three):.0f} s" if len(three) == 3 else f"{3 - len(three)} ERRORS")


if __name__ == "__main__":
    said = []
    for part in PARTS:
        try:
            said.append({"facts": facts, "convert": convert, "depth": depth, "drift": drift, "speed": speed}[part]())
        except Exception as e:  # noqa: BLE001
            said.append(f"{part}: FAILED {type(e).__name__} {str(e)[:300]}")
        print(said[-1], flush=True)
    print("; ".join(said).replace(" at 100K/150K/200K", "").replace(", mean -log p", "").replace("last 25K ", "").replace(" tok/s", ""))
