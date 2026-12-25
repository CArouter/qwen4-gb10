# Qwen4-35B-A3B on one GB10, 1.6 times faster

How to serve Qwen4-35B-A3B in 4 bits on a single GB10 (NVIDIA DGX Spark and its siblings, 128 GB) with a 262,144-token window, images, tool calls and 14 requests at a time. The model itself goes to 1,048,576 tokens: see Limits. CArouter's own server runs this setup.

## What it gives

Tokens written per second on one GB10, all requests together, writing code at temperature 0.7:

| Setup | 1 request | 4 requests | 14 requests |
|---|---|---|---|
| NVIDIA's NVFP4 build with its own 2-token draft (MTP) | 67 | 173 | 369 |
| FP4-Local weights and the DFlash2 draft, 4 tokens | 105 | 247 | 464 |
| ... and the output head in 4 bits | 113 | 254 | 490 |
| ... and the linear-attention states in 16 bits (this repository) | **111** | **280** | **571** |
| For comparison, Qwen3.6-35B-A3B NVFP4 with a 3-token draft, vLLM 0.32.0 | 123 | 272 | 486 |
| The same with the two flags below | 126 | 293 | 582 |

Prose drafts less well than code: 92 to 96 tokens a second for one request in English, 86 to 91 in French.

A conversation that grows barely slows it: 94 tokens a second at 1,000 tokens of context, 78 at 100,000. At 200,000 tokens the first word comes after 33 seconds.

## Run it

You need a GB10 with Docker, about 70 GB of free disk and some 60 GB of free memory.

```sh
docker run --rm -v "$PWD:/repo" -v "$PWD/models:/models" --entrypoint sh \
  vllm/vllm-openai:nightly-aarch64@sha256:2f03ea8b4f2fa5157fb1dbfeb15a3e9aee3714a425c9718e1c197fd8d7f07536 /repo/prepare.sh /models
./serve.sh models 8000
```

`prepare.sh` downloads the two checkpoints at pinned revisions and writes the output head back in BF16. `serve.sh` starts the server on `127.0.0.1:8000`. The first start compiles for several minutes; the `qwen4-gb10-cache` volume keeps the result for the next ones.

If the server stops while it reserves memory, the page cache is often the cause. Free it with `sync; echo 3 | sudo tee /proc/sys/vm/drop_caches`, then start again.

## Why each part is there

A GB10 reads its memory at 273 GB a second. One step of Qwen4 takes 25 ms with the GPU busy 99.5 % of the time, so a setup is faster when it reads fewer bytes a step or keeps more tokens of each step.

- **`nvidia/Qwen4-35B-A3B-FP4-Local`**: experts in NVFP4, dense layers in MXFP8. Fewer bytes than the NVFP4 build and, before the change to its output head, closer to the original on fixed texts (0.022 nats a token against 0.026).
- **`prexon-ai/Qwen4-35B-A3B-NVFP4-DFlash2`, 4 drafts**: keeps 2.8 to 3.1 tokens a step on code. Quantized to FP8 at load. `--hf-overrides '{"aux_hidden_state":"hc_mix"}'` gives it the hidden state it was trained on.
- **The output head in NVFP4**: vLLM refuses to quantize a layer the checkpoint already quantizes. `head_to_bf16.py` writes the MXFP8 head back in BF16, exactly, so that `--quantization-config.lm_head nvfp4_weight_only` can take it to 4 bits. It costs some closeness to the original: 0.031 nats a token on fixed texts in place of 0.022, and 0.053 on sampled answers against 0.065 for NVIDIA's NVFP4 build.
- **`--mamba-ssm-cache-dtype float16`**: halves the linear-attention states. +10 % at 4 requests, +16 % at 14, nothing at one. On documents of 100,000 to 200,000 tokens it lost 11 answers of 324 and won 12.
- **`--kv-cache-dtype fp8`** with 16 GiB: room for 1.39 million tokens.

## Quality

Same tests, same machine type. IFEval, GPQA Diamond and BFCL ran with reasoning at the default effort; the long documents, Belebele and OCRBench with reasoning off; MMStar as marked.

| Test | Qwen3.6-35B-A3B NVFP4 | This setup |
|---|---|---|
| Facts found in documents of 100,000 to 200,000 tokens (144) | 109 | 128 |
| Complete lists from the same documents (36) | 14 | 36 |
| IFEval, precise instructions (541) | 482 | 448 |
| GPQA Diamond, science (198) | 159 | 167 |
| BFCL, tool calls (500) | 406 | 398 |
| Belebele, reading in French / English (900 each) | 840 / 861 | 846 / 861 |
| MMStar, questions on images (1,500), thinking off | 1,109 | 1,097 |
| The same, 500 of them, thinking on | 376 | 394 |
| OCRBench, text in images (1,000) | 899 | 881 |

The gap on precise instructions is the model's own: NVIDIA's NVFP4 build scores 444 to 462. On MMStar with thinking on, Qwen3.6 was still thinking at 16,384 tokens on 33 questions; on the 467 both answered they are level, 376 and 378.

## If you stay on Qwen3.6

Two flags make Qwen3.6-35B-A3B NVFP4 write more than twice as fast in long conversations on a GB10, and as fast as this setup on code: `--kv-cache-dtype fp8 --mamba-ssm-cache-dtype float16`. With a 16-bit cache vLLM runs its attention on generic code, with an 8-bit cache it uses NVIDIA's own for this chip. At 100,000 tokens of context: 77 tokens a second in place of 33 on vLLM 0.32.0. Its answers stayed within chance of the original: 476 of 541 on IFEval against 482, 153 of 198 on GPQA Diamond against 159. A partial science run on the development build scored lower (67 of 95 against 77, p = 0.02). The first word of a long prompt comes later: 85 seconds in place of 69 at 200,000 tokens.

## Limits

- The window is set to 262,144 tokens, a quarter of the model's 1,048,576. We chose it to serve 14 requests at a time and to match the model it replaced. We tested this setup on documents of up to 200,000 tokens. The cache has room for 1.39 million, so a longer window may fit: we have not tried it here.
- It needs a development build of vLLM, pinned here by digest. No release runs all of it at the time of writing (December 2026).
- The figures come from GB10s with nothing else running. Drivers 580.178.04 and 580.196.07.
- `measure/` holds some of the scripts behind the figures: `loadtest.py` (a mixed load; its lengths are invented, close in average to those we used), `ctx.py` (speed by context length), `long.py` (long documents), `french.py`, `lossless.py` (whether drafting changes what the model says) and `pair.py` (two models compared question by question). IFEval, GPQA Diamond and BFCL are those of [Inspect Evals](https://github.com/UKGovernmentBEIS/inspect_evals). To repeat the long documents, with the server running:

```sh
mkdir -p out && python3 measure/long.py http://127.0.0.1:8000 qwen4-35b-a3b out facts 12 > out/long.jsonl
```

- `results/summary.json` holds every figure we kept, per setup.

## Credits and licences

The model is Qwen's. The 4-bit build is NVIDIA's and the draft model prexon-ai's, both under Apache 2.0 on their cards in December 2026. No weights are included here. Running the linear-attention states in 16 bits on a GB10 was reported before us by [WIVEB](https://github.com/WIVEB/qwen4-35b-a3b-dgx-spark). The code of this repository is under Apache 2.0.
