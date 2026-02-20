#!/bin/bash
set -eo pipefail

echo "============================================================"
echo " JARAXXUS DISTRIBUTED STARTUP SEQUENCE "
echo "============================================================"

# Define endpoints and SSH aliases
NODE_B="192.168.1.69" # Reflex / Coder (RTX 4070 Ti SUPER)
NODE_C="192.168.1.27" # Watchdog / Pi

echo "[1/4] Restarting Node C (Watchdog) over SSH..."
if sshpass -p lightimer ssh -o StrictHostKeyChecking=accept-new taylo@$NODE_C "sudo systemctl restart jaraxxus-watchdog.service"; then
    echo "  -> Node C Watchdog started successfully."
else
    echo "  -> Warning: failed to restart Warning on Node C. Check connectivity."
fi

echo "[2/4] Restarting Node B (Reflex/Coder) over SSH..."
if sshpass -p lightimer ssh -o StrictHostKeyChecking=accept-new taylo@$NODE_B "sudo systemctl restart jaraxxus-coder.service"; then
    echo "  -> Node B Coder started successfully."
else
    echo "  -> Warning: failed to restart Coder on Node B. Check connectivity."
fi

echo "[3/4] Restarting Node A (Nexus) Backend API..."
sudo systemctl restart jaraxxus.service
echo "  -> Nexus Backend started."

echo "[4/4] Restarting Node A (Nexus) UI Dashboard..."
sudo systemctl restart nexus-dashboard.service
echo "  -> Nexus Dashboard started."

echo "============================================================"
echo " STARTUP COMPLETE. System is active across 3 nodes."
echo "============================================================"
