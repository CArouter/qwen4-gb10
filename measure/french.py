#!/usr/bin/env python3
"""French beside English, the same questions in both: french.py <base-url> <served> <out dir>

Belebele (900 reading questions, facebook/belebele) and Global-MMLU-Lite (400 knowledge questions, CohereLabs), French and English versions of the same
items, thinking off, temperature 0, one letter; then the mean of -log p per token of Belebele's 488 passages, modern text in both languages. Both
Qwen3.6 and Qwen4 split text into the same tokens, so the last figure compares across the two. JSON lines, then a summary.
"""
import gzip, json, os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
U, M, OUT = sys.argv[1:4]; KEEP = "/tmp/measure-data"; REV = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"


def get(url):
    for k in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()
        except Exception:  # noqa: BLE001
            time.sleep(3 * (k + 1))
    raise RuntimeError(url)


def kept(name, load):
    p = f"{KEEP}/{name}.json"
    if not os.path.exists(p):
        os.makedirs(KEEP, exist_ok=True); d = load()
        with open(p, "w") as f:
            json.dump(d, f)
    return json.load(open(p))


def belebele(lang):
    r = [json.loads(l) for l in get(f"https://huggingface.co/datasets/facebook/belebele/resolve/{REV}/data/{lang}.jsonl").decode().splitlines() if l.strip()]
    return [{"id": f"{x['link']}|{x['question_number']}", "text": x["flores_passage"], "q": x["question"], "o": [x[f"mc_answer{i}"] for i in range(1, 5)], "a": "ABCD"[int(x["correct_answer_num"]) - 1]} for x in r]


def mmlu(lang):
    r = []
    for at in range(0, 400, 100):
        r += [x["row"] for x in json.loads(get(f"https://datasets-server.huggingface.co/rows?dataset=CohereLabs/Global-MMLU-Lite&config={lang}&split=test&offset={at}&length=100"))["rows"]]
    return [{"id": x["sample_id"], "text": "", "q": x["question"], "o": [x[f"option_{k}"] for k in "abcd"], "a": x["answer"]} for x in r]


def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request(U + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))


ASK = {"fr": "Réponds par la lettre seule : A, B, C ou D.", "en": "Answer with the letter alone: A, B, C or D."}


def one(job):
    lang, x = job; body = (x["text"] + "\n\n" if x["text"] else "") + x["q"] + "\n" + "\n".join(f"{k}. {o}" for k, o in zip("ABCD", x["o"])) + "\n\n" + ASK[lang]
    t = post("/v1/chat/completions", {"model": M, "messages": [{"role": "user", "content": body}], "max_tokens": 16, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})["choices"][0]["message"].get("content") or ""
    m = re.search(r"\b([ABCD])\b", t); return x["id"], bool(m) and m.group(1) == x["a"]


def nll(text):
    ids = post("/tokenize", {"model": M, "prompt": text, "add_special_tokens": False})["tokens"]; pl = post("/v1/completions", {"model": M, "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0})["choices"][0]["prompt_logprobs"]
    return [-e[str(t)]["logprob"] for e, t in zip(pl[1:], ids[1:])]


if __name__ == "__main__":
    t0 = time.time(); said = []; keep = {}
    with ThreadPoolExecutor(14) as ex:
        for name, load, codes in (("reading", belebele, {"fr": "fra_Latn", "en": "eng_Latn"}), ("knowledge", mmlu, {"fr": "fr", "en": "en"})):
            ok = {}
            for lang, code in codes.items():
                rows = kept(f"{name}-{lang}", lambda: load(code)); ok[lang] = dict(ex.map(one, [(lang, x) for x in rows]))
            both = [i for i in ok["fr"] if i in ok["en"]]; keep[name] = ok
            print(json.dumps({"part": name, "questions": len(both), "fr": sum(ok["fr"][i] for i in both), "en": sum(ok["en"][i] for i in both)}), flush=True)
            said.append(f"{name} fr {sum(ok['fr'][i] for i in both)} en {sum(ok['en'][i] for i in both)} of {len(both)}")
        for lang in ("fr", "en"):
            texts = sorted({x["text"] for x in json.load(open(f"{KEEP}/reading-{lang}.json"))}); v = [y for r in ex.map(nll, texts) for y in r]; keep[f"nll-{lang}"] = [round(y, 4) for y in v]
            print(json.dumps({"part": "passages", "lang": lang, "texts": len(texts), "tokens": len(v), "nll": round(sum(v) / len(v), 4)}), flush=True); said.append(f"passages {lang} -log p {sum(v) / len(v):.4f}")
    os.makedirs(OUT, exist_ok=True)
    with gzip.open(f"{OUT}/french.json.gz", "wt") as f:
        json.dump(keep, f)
    print("french: " + "; ".join(said) + f" ({time.time() - t0:.0f} s)")
