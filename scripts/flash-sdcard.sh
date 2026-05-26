#!/bin/bash
# Flash the K230 01Studio Linux image to an SD/TF card on macOS.
#
# Usage:
#   sudo ./scripts/flash-sdcard.sh /dev/diskN [image.img.gz]
#
# Notes:
#   - Must run as root (raw disk write). Run with sudo.
#   - Writes to /dev/rdiskN (raw node) for speed.
#   - Pipes `gzip -dc` directly into dd; no need to pre-decompress.
#   - Identify the card first:  diskutil list external
set -euo pipefail

DISK="${1:?Usage: sudo $0 /dev/diskN [image.img.gz]}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
IMG="${2:-$HERE/CanMV-K230_01studio_linux_v0.6.4_nncase_v2.9.0.img.gz}"

[ "$(id -u)" = "0" ] || { echo "ERROR: run with sudo (raw disk write needs root)."; exit 1; }
[ -f "$IMG" ]        || { echo "ERROR: image not found: $IMG"; exit 1; }

RDISK="${DISK/disk/rdisk}"   # /dev/disk4 -> /dev/rdisk4

echo "=== Target device ==="
diskutil info "$DISK" | grep -E 'Device Identifier|Device Node|Media Name|Disk Size|Removable Media|Internal|Protocol' || true
echo "=== Image ==="; ls -la "$IMG"
echo
echo "!!! This will ERASE everything on $DISK !!!"
read -r -p "Type YES to continue: " CONFIRM
[ "$CONFIRM" = "YES" ] || { echo "Aborted."; exit 1; }

echo ">> Unmounting $DISK ..."
diskutil unmountDisk "$DISK"

echo ">> Writing $IMG -> $RDISK (press Ctrl-T for progress) ..."
gzip -dc "$IMG" | dd of="$RDISK" bs=1m

echo ">> Syncing and ejecting ..."
sync
diskutil eject "$DISK"
echo "Done. Re-insert the card into the K230 and power on."
