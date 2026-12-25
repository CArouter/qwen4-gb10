#!/usr/bin/env python3
"""lossless.py <base-url> <served> [tokens per answer] [at once]: does drafting change what the model writes?
At temperature 1 with no other filter, a token is the model's first choice with exactly the probability the model gave it. Over every token written, the
sum of (it was the first choice - its probability) is a martingale: divided by its standard deviation it must look like a draw of N(0, 1). The same is
done for the tokens where the first choice is under 50 %, where a wrong acceptance rule shows most. The scores come from BF16 logits, a step of 0.125 around 16, so words often tie for first: the tied words are taken together, their
probabilities added. |z| over 3 is a fault."""
import json, math, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
U, M = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 1500; C = int(sys.argv[4]) if len(sys.argv) > 4 else 14
ASK = ["Write a short story about a lighthouse keeper who finds a letter.", "Raconte une journée au marché Jean-Talon, avec des dialogues.", "Write a Python class for an LRU cache with tests.",
       "Explain why the sky is blue, then why sunsets are red.", "Rédige une lettre de motivation pour un poste de comptable à Québec.", "Compare three ways of storing time series in Postgres.",
       "Write a dialogue between two chess players who disagree about an opening.", "Résume les causes de la Révolution française pour un élève de 15 ans.", "Write a Rust function that parses ISO 8601 dates, step by step.",
       "Give a recipe for tourtière, then a vegetarian one.", "Prove that there are infinitely many primes, in three ways.", "Décris un tableau imaginaire dans le style de Riopelle.",
       "Plan a five-day hike in Gaspésie with distances and meals.", "Write a product description for a wool blanket, then criticise it."]


def one(job):
    q, seed = job
    b = {"model": M, "messages": [{"role": "user", "content": q}], "max_tokens": N, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0, "repetition_penalty": 1.0, "presence_penalty": 0, "seed": seed,
         "logprobs": True, "return_tokens_as_token_ids": True, "top_logprobs": 8,   # the engine lists the written token first, then the best ones
         "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    c = json.load(urllib.request.urlopen(r, timeout=600))["choices"][0]["logprobs"]["content"]
    out = []
    for x in c:
        top = {y["token"]: y["logprob"] for y in x["top_logprobs"]}; assert len(top) > 1, x   # tokens as ids, so that two with the same text stay two
        best = max(top.values()); tied = sum(v >= best - 1e-6 for v in top.values()); out.append((x["logprob"] >= best - 1e-6, min(1.0, tied * math.exp(best)), tied > 1))
    return out


t0 = time.time()
with ThreadPoolExecutor(C) as ex:
    rows = [x for r in ex.map(one, [(q, s) for s in (1, 2, 3, 4) for q in ASK]) for x in r]
said = []
for name, keep in (("all", lambda p: True), ("first choice under 50 %", lambda p: p < 0.5)):
    k = [(h, p) for h, p, _ in rows if keep(p)]; d = sum(h - p for h, p in k); v = sum(p * (1 - p) for _, p in k); z = d / math.sqrt(v) if v else 0.0
    said.append(f"{name}: {len(k)} tokens, first choice written {sum(h for h, _ in k) / max(1, len(k)):.4f}, expected {sum(p for _, p in k) / max(1, len(k)):.4f}, z {z:+.2f}")
print("lossless " + "; ".join(said) + f"; ties {sum(t for *_, t in rows) / max(1, len(rows)):.1%}" + f" ({time.time() - t0:.0f} s)")
