#!/usr/bin/env bash
set -euo pipefail

GREEN='\033[0;32m'; CYAN='\033[0;36m'; NC='\033[0m'
log()  { echo -e "${GREEN}[✓]${NC} $*"; }
info() { echo -e "${CYAN}[→]${NC} $*"; }

INSTALL_DIR="$(cd "$(dirname "$0")" && pwd)"

info "Creating venv..."
python3 -m venv "$INSTALL_DIR/.venv"
"$INSTALL_DIR/.venv/bin/pip" install --upgrade pip -q
"$INSTALL_DIR/.venv/bin/pip" install -r "$INSTALL_DIR/requirements.txt" -q
log "Dependencies installed"

info "Creating data directories..."
mkdir -p /home/taylo/.jaraxxus/logs
mkdir -p /tmp/jaraxxus
log "Directories ready"

info "Installing systemd service..."
sudo cp "$INSTALL_DIR/services/jaraxxus.service" /etc/systemd/system/jaraxxus.service
sudo systemctl daemon-reload
log "Service installed"

echo ""
log "Installation complete."
echo ""
echo "  Start now:    sudo systemctl start jaraxxus"
echo "  Enable boot:  sudo systemctl enable jaraxxus"
echo "  Dashboard:    http://$(hostname -I | awk '{print $1}'):8888"
echo "  Logs:         journalctl -u jaraxxus -f"
echo ""
