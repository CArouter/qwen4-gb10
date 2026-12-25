#!/usr/bin/env python3
"""A mixed load, long to read and short to answer: N requests always in flight, for a fixed time.

    loadtest.py <base-url> <served-name> <concurrency> <seconds> [seed]      one JSON line on stdout

Prompt and answer lengths are drawn from the two log-normal shapes below. They are invented, with means close to those of the load behind the
"load" figures of results/summary.json. Every prompt is unique random words, so the prefix cache helps nothing: the worst case. Answers are
forced to their drawn length (min_tokens), reasoning included. Requests that start in the first 30 s are warm-up and not counted. Needs no package.
"""
import json, math, random, sys, threading, time, urllib.request

PROMPT = (3500, 1.374, 250000)   # median, spread (sigma of the logarithm), ceiling: a mean of about 9,000 tokens
ANSWER = (70, 1.98, 10000)       # a mean of about 400 once cut at the ceiling
WARMUP = 30.0
WORDS = ("river stone maple harbor quiet signal ledger copper winter orchard lantern meadow cobalt thunder velvet anchor pepper "
         "willow canyon ember falcon granite harvest island jasper kettle lumber marble nickel oyster pebble quartz raven saddle "
         "timber umber valley walnut yarrow zephyr birch cedar delta engine fjord glacier hollow ivory juniper kayak").split()


def draw(shape, rng):
    median, sigma, ceiling = shape
    return max(1, min(ceiling, int(rng.lognormvariate(math.log(median), sigma))))


def post(url, body, timeout=3600):
    return urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(),
                                                         headers={"Content-Type": "application/json"}), timeout=timeout)


def metrics(base):
    out = {}
    try:
        for line in urllib.request.urlopen(base + "/metrics", timeout=5).read().decode().splitlines():
            for k in ("vllm:kv_cache_usage_perc", "vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:num_preemptions_total"):
                if line.startswith(k + "{") or line.startswith(k + " "):
                    out[k] = float(line.rsplit(" ", 1)[1])
    except Exception:
        pass
    return out


def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(p * len(xs)))], 3) if xs else None


def main():
    base, model, n, seconds = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 7
    probe = " ".join(WORDS * 20)
    per_word = json.load(post(base + "/tokenize", {"model": model, "prompt": probe}))["count"] / (len(WORDS) * 20)
    t0 = time.time(); stop = t0 + seconds; done = []; errors = []; lock = threading.Lock(); samples = []

    def worker(i):
        rng = random.Random(seed * 1000 + i)
        while time.time() < stop:
            L, O = draw(PROMPT, rng), draw(ANSWER, rng)
            words = max(1, int(L / per_word))
            text = " ".join(rng.choice(WORDS) for _ in range(words))
            body = {"model": model, "stream": True, "max_tokens": O, "min_tokens": O, "stream_options": {"include_usage": True},
                    "messages": [{"role": "user", "content": f"[{i}-{rng.random():.12f}] Summarise the following notes.\n\n{text}"}]}
            start = time.time(); first = None; usage = {}
            try:
                with post(base + "/v1/chat/completions", body) as r:
                    for line in r:
                        line = line.decode().strip()
                        if not line.startswith("data: ") or line == "data: [DONE]":
                            continue
                        d = json.loads(line[6:])
                        if d.get("usage"):
                            usage = d["usage"]
                        if first is None and d.get("choices"):
                            delta = d["choices"][0].get("delta", {})
                            if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                                first = time.time()
                end = time.time()
                with lock:
                    done.append({"start": start - t0, "prompt": usage.get("prompt_tokens", 0), "out": usage.get("completion_tokens", 0),
                                 "ttft": (first or end) - start, "total": end - start,
                                 "decode": (usage.get("completion_tokens", 1) - 1) / max(1e-3, end - (first or end))})
            except Exception as e:
                with lock:
                    errors.append(repr(e)[:160])

    def sampler():
        while time.time() < stop + 5:
            samples.append(metrics(base)); time.sleep(2)

    pre = metrics(base)
    ts = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
    sm = threading.Thread(target=sampler, daemon=True); sm.start()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    post_m = metrics(base)
    span = max(r["start"] + r["total"] for r in done) - WARMUP if done else 1
    kept = [r for r in done if r["start"] >= WARMUP]
    kv = [s.get("vllm:kv_cache_usage_perc", 0) for s in samples if s]
    print(json.dumps({
        "concurrency": n, "seconds": seconds, "completed": len(kept), "errors": len(errors), "error_sample": errors[:2],
        "req_per_s": round(len(kept) / span, 3), "out_tps": round(sum(r["out"] for r in kept) / span, 1),
        "prompt_tps": round(sum(r["prompt"] for r in kept) / span, 1),
        "prompt_mean": round(sum(r["prompt"] for r in kept) / max(1, len(kept))), "out_mean": round(sum(r["out"] for r in kept) / max(1, len(kept))),
        "ttft_p50": pct([r["ttft"] for r in kept], .5), "ttft_p90": pct([r["ttft"] for r in kept], .9), "ttft_p99": pct([r["ttft"] for r in kept], .99),
        "latency_p50": pct([r["total"] for r in kept], .5), "latency_p90": pct([r["total"] for r in kept], .9),
        "decode_p50": pct([r["decode"] for r in kept if r["out"] > 20], .5), "decode_p10": pct([r["decode"] for r in kept if r["out"] > 20], .1),
        "kv_max": round(max(kv), 3) if kv else None, "kv_mean": round(sum(kv) / len(kv), 3) if kv else None,
        "waiting_max": max((s.get("vllm:num_requests_waiting", 0) for s in samples if s), default=None),
        "running_max": max((s.get("vllm:num_requests_running", 0) for s in samples if s), default=None),
        "preemptions": (post_m.get("vllm:num_preemptions_total", 0) - pre.get("vllm:num_preemptions_total", 0)) if post_m and pre else None}))


if __name__ == "__main__":
    main()
