#!/usr/bin/env bash
# Setup NPU toolchain on Node A (Evo X2) — AMD XDNA2 + onnxruntime
# Run locally on Node A: bash scripts/setup_npu.sh
set -euo pipefail

echo "==> Installing onnxruntime for NPU access"
source .venv/bin/activate
pip install onnxruntime

echo "==> (Optional) Install transformers for ONNX tokenizer"
pip install transformers

echo ""
echo "==> MANUAL STEP: Export all-MiniLM-L6-v2 to ONNX INT8"
echo "    The model will run on CPU by default."
echo "    To use the NPU, install AMD Ryzen AI Software from:"
echo "    https://ryzenai.docs.amd.com/en/latest/inst.html"
echo "    Then export the model:"
echo "    from optimum.onnxruntime import ORTModelForFeatureExtraction"
echo "    model = ORTModelForFeatureExtraction.from_pretrained("
echo "        'sentence-transformers/all-MiniLM-L6-v2', export=True"
echo "    )"
echo "    model.save_pretrained('~/.jaraxxus/models/all-minilm-l6-v2-onnx')"
echo ""
echo "    Then set in config.json:"
echo '    { "onnx_embedder_path": "~/.jaraxxus/models/all-minilm-l6-v2-onnx/model.onnx" }'
echo "NPU setup complete (CPU fallback active until ONNX model is exported)."
