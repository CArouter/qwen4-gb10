#!/bin/sh
# prepare.sh <models dir>: the two checkpoints at their pinned revisions, then the output head written back in BF16 (4.5 GB, the rest is links).
# Runs in the vLLM image, which has every tool it needs. About 35 GB to download.
set -eu
M=${1:?models dir}; mkdir -p "$M"
hf download nvidia/Qwen4-35B-A3B-FP4-Local --revision fffdb878884da620f04712f9f7c787ef8c5cd546 --local-dir "$M/qwen4-fp4-local"
hf download prexon-ai/Qwen4-35B-A3B-NVFP4-DFlash2 --revision 08d6f11888d73745805e8869942b3aa4be5a2c81 --local-dir "$M/qwen4-dflash2"
python3 "$(dirname "$0")/head_to_bf16.py" "$M/qwen4-fp4-local" "$M/qwen4-fp4-local-bfhead"
