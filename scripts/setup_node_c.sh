#!/usr/bin/env bash
# Setup Node C (Pi 500+, 192.168.1.27) — RWKV watchdog server
# Run from Node A: bash scripts/setup_node_c.sh
set -euo pipefail

NODE_C="taylo@192.168.1.27"

echo "==> Setting up SSH key auth to Node C"
ssh-copy-id "$NODE_C"

echo "==> Installing deps on Pi"
ssh "$NODE_C" "sudo apt-get update && sudo apt-get install -y build-essential cmake git python3-pip"

echo "==> Installing Python deps for watchdog server on Pi"
ssh "$NODE_C" "pip3 install fastapi uvicorn httpx"

echo "==> Copying pi_server.py to Node C"
scp jaraxxus/watchdog/pi_server.py "$NODE_C:~/pi_server.py"

echo ""
echo "==> MANUAL STEP: Download RWKV model on Node C (optional — Pi uses pattern matching without it)"
echo "    ssh $NODE_C"
echo "    git clone https://github.com/RWKV/rwkv.cpp ~/rwkv.cpp"
echo "    cd ~/rwkv.cpp && mkdir build && cd build && cmake .. && make -j4"
echo "    # Download RWKV-v7-World-1.5B and quantize to Q4_0 (~900MB)"
echo ""
echo "==> Start the watchdog server on Pi:"
echo "    ssh $NODE_C"
echo "    NODE_A_URL=http://nexus:8888 uvicorn pi_server:app --host 0.0.0.0 --port 8082"
echo ""
echo "==> Or install as systemd service:"
echo "    NODE_A_URL=http://nexus:8888 nohup uvicorn pi_server:app --host 0.0.0.0 --port 8082 &"
echo "Node C setup complete."
