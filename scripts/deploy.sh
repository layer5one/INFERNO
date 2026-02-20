#!/usr/bin/env bash
# Deploy Jaraxxus to all three nodes
# Run from Node A: bash scripts/deploy.sh
set -euo pipefail
shopt -s expand_aliases

NODE_B="taylo@192.168.1.69"
NODE_C="taylo@192.168.1.27"

export SSHPASS="lightimer"
alias ssh="sshpass -p lightimer ssh -o StrictHostKeyChecking=accept-new"
alias scp="sshpass -p lightimer scp -o StrictHostKeyChecking=accept-new"

echo "=== JARAXXUS DEPLOYMENT ==="
echo ""

echo "[1/6] Deploying Node A service..."
sudo cp services/jaraxxus.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable jaraxxus.service
echo "  ✓ Node A service installed"

echo "[2/6] Deploying Node B service..."
scp services/jaraxxus-coder.service "$NODE_B:/tmp/"
ssh "$NODE_B" "echo '$SSHPASS' | sudo -S mv /tmp/jaraxxus-coder.service /etc/systemd/system/ && echo '$SSHPASS' | sudo -S systemctl daemon-reload && echo '$SSHPASS' | sudo -S systemctl enable jaraxxus-coder.service"
echo "  ✓ Node B service installed"

echo "[3/6] Deploying Node C service + server..."
scp jaraxxus/watchdog/pi_server.py "$NODE_C:~/pi_server.py"
scp services/jaraxxus-watchdog.service "$NODE_C:/tmp/"
ssh "$NODE_C" "echo '$SSHPASS' | sudo -S mv /tmp/jaraxxus-watchdog.service /etc/systemd/system/ && echo '$SSHPASS' | sudo -S systemctl daemon-reload && echo '$SSHPASS' | sudo -S systemctl enable jaraxxus-watchdog.service"
echo "  ✓ Node C service installed"

echo "[4/6] Starting Node C (Watchdog)..."
ssh "$NODE_C" "echo '$SSHPASS' | sudo -S systemctl restart jaraxxus-watchdog.service"
sleep 2
if curl -sf http://192.168.1.27:8082/health > /dev/null 2>&1; then
    echo "  ✓ Node C ONLINE"
else
    echo "  ⚠ Node C not responding (will retry on Node A boot)"
fi

echo "[5/6] Starting Node B (Coder)..."
ssh "$NODE_B" "echo '$SSHPASS' | sudo -S systemctl restart jaraxxus-coder.service"
sleep 5
if curl -sf http://192.168.1.69:8081/health > /dev/null 2>&1; then
    echo "  ✓ Node B ONLINE"
else
    echo "  ⚠ Node B not responding (model may still be loading)"
fi

echo "[6/6] Starting Node A (Nexus)..."
sudo systemctl restart jaraxxus.service
sleep 3
if curl -sf http://localhost:8888/status > /dev/null 2>&1; then
    echo "  ✓ Node A ONLINE"
else
    echo "  ⚠ Node A not responding yet (check: journalctl -u jaraxxus -f)"
fi

echo ""
echo "=== DEPLOYMENT COMPLETE ==="
echo "Dashboard: http://$(hostname):8888"
echo "Logs:      journalctl -u jaraxxus -f"
