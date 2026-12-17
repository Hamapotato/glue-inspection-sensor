#!/usr/bin/env bash
set -euo pipefail

SSID="${1:-}"
PASSWORD="${2:-}"
IFACE="${3:-auto}"

if ! command -v nmcli >/dev/null 2>&1; then
  echo "nmcli not found. Use the desktop network menu or install NetworkManager." >&2
  exit 1
fi

if [[ "$IFACE" == "auto" ]]; then
  IFACE="$(nmcli -t -f DEVICE,TYPE device status | awk -F: '$2=="wifi"{print $1; exit}')"
fi

if [[ -z "$IFACE" ]]; then
  echo "No Wi-Fi interface found." >&2
  exit 1
fi

if [[ -z "$SSID" ]]; then
  echo "Wi-Fi interface: $IFACE"
  nmcli -f SSID,SIGNAL,SECURITY device wifi list ifname "$IFACE" || true
  echo
  echo "Usage: $0 <SSID> [password] [interface]"
  echo "The onboard BL-R8188EU2 module usually supports 2.4 GHz only."
  exit 0
fi

if [[ -z "$PASSWORD" && -t 0 ]]; then
  read -r -s -p "Wi-Fi password: " PASSWORD
  echo
fi

nmcli device wifi rescan ifname "$IFACE" || true
if [[ -n "$PASSWORD" ]]; then
  nmcli device wifi connect "$SSID" password "$PASSWORD" ifname "$IFACE"
else
  nmcli device wifi connect "$SSID" ifname "$IFACE"
fi

sleep 2
nmcli -t -f GENERAL.STATE,IP4.ADDRESS device show "$IFACE" || true
ip -4 addr show dev "$IFACE" || true
echo "SSH: ssh root@<board-ip>"
