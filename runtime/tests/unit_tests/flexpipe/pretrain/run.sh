#!/usr/bin/env bash
# Four-GPU FlexGPT example: stage 0 uses DP=2 with a [1,3] split; stage 1 uses TP=2.
set -euo pipefail

example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
runtime_dir=$(cd -- "$example_dir/../../../.." && pwd -P)
run_dir=${RUN_DIR:-"$PWD/flexgpt-run"}
mkdir -p "$run_dir/logs/csv" "$run_dir/nccl"
cd "$run_dir"

export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTHONPATH="$runtime_dir${PYTHONPATH:+:$PYTHONPATH}"
exec torchrun --nnodes=1 --node-rank=0 --nproc-per-node=4 \
    --master-addr=127.0.0.1 --master-port="${MASTER_PORT:-6000}" \
    "$example_dir/pretrain_gpt.py" \
    --nproc-per-node 4 --nnodes 1 --preset-ranks 0 1 2 3 \
    --flexpipe-config "$example_dir/test_pretrain.json" \
    --num-layers 2 --hidden-size 1024 --num-attention-heads 16 \
    --seq-length 1024 --max-position-embeddings 1024 \
    --micro-batch-size 4 --global-batch-size 16 --train-iters 5 \
    --lr 0.00015 --min-lr 1e-5 --lr-decay-style cosine --weight-decay 0.01 \
    --clip-grad 1.0 --bf16 --use-mcore-models --transformer-impl transformer_engine \
    --no-async-tensor-model-parallel-allreduce --no-scatter-gather-tensors-in-pipeline \
    --no-gradient-accumulation-fusion --distributed-backend nccl \
    --mock-data --tokenizer-type GPT2BPETokenizer \
    --vocab-file "$runtime_dir/vocabs/gpt2-vocab.json" --merge-file "$runtime_dir/vocabs/gpt2-merges.txt" \
    --eval-iters 0 --log-interval 1 --log-path "$PWD/logs/" "$@"
