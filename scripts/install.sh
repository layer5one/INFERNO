#!/usr/bin/env bash
# Jaraxxus Node A — Local installation
# Run from the jaraxxus repo root: bash scripts/install.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== JARAXXUS NODE A INSTALLATION ==="
echo "Repo: $REPO_ROOT"
echo ""

# 1. Python venv
if [ ! -d ".venv" ]; then
    echo "[1/5] Creating Python virtual environment..."
    python3 -m venv .venv
else
    echo "[1/5] Virtual environment already exists"
fi

echo "[2/5] Installing Python dependencies..."
source .venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt
echo "  ✓ $(pip list --format=columns | wc -l) packages installed"

# 2. Config files
echo "[3/5] Setting up config files..."
if [ ! -f config.json ]; then
    cp config.example.json config.json
    echo "  ✓ Created config.json from template — EDIT THIS with your real IPs/models"
else
    echo "  ✓ config.json already exists"
fi

if [ ! -f context.json ]; then
    cp context.example.json context.json
    echo "  ✓ Created context.json from template — EDIT THIS with your environment"
else
    echo "  ✓ context.json already exists"
fi

# 3. Create data directories
echo "[4/5] Creating data directories..."
mkdir -p ~/.jaraxxus/logs
mkdir -p ~/.jaraxxus/codex
mkdir -p ~/.jaraxxus/models
mkdir -p /tmp/jaraxxus
echo "  ✓ ~/.jaraxxus/ ready"

# 4. Run tests
echo "[5/5] Running test suite..."
source .venv/bin/activate
if pytest tests/ -q 2>&1 | tail -3; then
    echo "  ✓ All tests pass"
else
    echo "  ⚠ Some tests failed — check output above"
fi

echo ""
echo "=== INSTALLATION COMPLETE ==="
echo ""
echo "Next steps:"
echo "  1. Edit config.json with your real hardware IPs and model names"
echo "  2. Edit context.json with your environment details"
echo "  3. Start a local LLM server (llama-server with your model)"
echo "  4. Set up remote nodes:"
echo "     bash scripts/setup_node_b.sh    # AM5 Tower (coder)"
echo "     bash scripts/setup_node_c.sh    # Pi 500+ (watchdog)"
echo "  5. Deploy all nodes:"
echo "     bash scripts/deploy.sh"
echo "  6. Or start Node A standalone:"
echo "     source .venv/bin/activate && python main.py"
