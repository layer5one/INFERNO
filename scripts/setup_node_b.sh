#!/usr/bin/env bash
# Setup Node B (AM5 Tower, 192.168.1.69) — llama.cpp with CUDA + Qwen2.5-Coder-14B
# Run from Node A: bash scripts/setup_node_b.sh
set -euo pipefail

NODE_B="taylo@192.168.1.69"
MODEL_DIR="$HOME/models"
MODEL_NAME="qwen2.5-coder-14b-instruct-q4_k_m.gguf"

echo "==> Setting up SSH key auth to Node B"
ssh-copy-id "$NODE_B"

echo "==> Installing build deps on Node B"
ssh "$NODE_B" "sudo apt-get update && sudo apt-get install -y build-essential cmake git"

echo "==> Cloning llama.cpp on Node B"
ssh "$NODE_B" "[ -d ~/llama.cpp ] || git clone https://github.com/ggerganov/llama.cpp ~/llama.cpp"

echo "==> Building llama.cpp with CUDA support"
ssh "$NODE_B" "cd ~/llama.cpp && cmake -B build -DGGML_CUDA=ON && cmake --build build --config Release -j\$(nproc)"

echo "==> Creating model directory"
ssh "$NODE_B" "mkdir -p $MODEL_DIR"

echo ""
echo "==> MANUAL STEP: Download the model on Node B"
echo "    ssh $NODE_B"
echo "    cd $MODEL_DIR"
echo "    # Download qwen2.5-coder-14b-instruct-q4_k_m.gguf from HuggingFace"
echo "    # e.g.: huggingface-cli download Qwen/Qwen2.5-Coder-14B-Instruct-GGUF $MODEL_NAME --local-dir ."
echo ""
echo "==> After downloading, start the server on Node B:"
echo "    ssh $NODE_B"
echo "    ~/llama.cpp/build/bin/llama-server \\"
echo "      --model $MODEL_DIR/$MODEL_NAME \\"
echo "      --host 0.0.0.0 --port 8081 \\"
echo "      --n-gpu-layers 999 --ctx-size 8192 --parallel 2"
echo ""
echo "==> Or create a systemd service — see docs/plans/2026-02-19-jaraxxus-phase3-design.md §3.1"
echo "Node B setup complete."
