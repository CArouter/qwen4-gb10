#!/bin/sh
# serve.sh <models dir> [port]: Qwen4-35B-A3B in 4 bits on one GB10, 262,144 tokens of context, images on, 14 requests at a time.
set -eu
M=$(cd "${1:?models dir}" && pwd); PORT=${2:-8000}
IMAGE=vllm/vllm-openai:nightly-aarch64@sha256:2f03ea8b4f2fa5157fb1dbfeb15a3e9aee3714a425c9718e1c197fd8d7f07536   # vLLM main at 82b5942db880, 2026-12-24
exec docker run --rm --gpus all --ipc=host -e VLLM_ENGINE_READY_TIMEOUT_S=1800 -v qwen4-gb10-cache:/root/.cache -p "127.0.0.1:${PORT}:8000" -v "$M:$M:ro" --entrypoint vllm "$IMAGE" serve "$M/qwen4-fp4-local-bfhead" \
  --served-model-name qwen4-35b-a3b --trust-remote-code \
  --max-model-len 262144 --max-num-seqs 14 --max-num-batched-tokens 4096 --enable-chunked-prefill --enable-prefix-caching \
  --gpu-memory-utilization 0.10 --kv-cache-memory-bytes 17179869184 --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --mamba-ssm-cache-dtype float16 \
  --quantization-config.lm_head nvfp4_weight_only \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$M/qwen4-dflash2\",\"num_speculative_tokens\":4,\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\"kv_cache_dtype\":\"bfloat16\",\"quantization\":\"fp8_per_channel\"}" \
  --hf-overrides '{"aux_hidden_state":"hc_mix"}' \
  --engram-config '{"cpu_offload":false}' --limit-mm-per-prompt '{"image":4,"video":0}' \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
