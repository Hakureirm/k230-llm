#!/bin/sh
# Run this ON the K230 board after first boot (serial console or SSH).
# It reports everything we need to decide the llama.cpp build path:
#   - whether Linux runs on a core with the RVV vector extension ('v' in isa)
#   - core count / frequency  (we want the 1.6 GHz big core)
#   - free RAM (need ~300 MB+ headroom for the 245 MB model)
#   - whether a native toolchain / package manager exists on the rootfs
#
# Copy to the board:  scp scripts/verify-board.sh root@<board-ip>:/tmp/
# Then on the board:  sh /tmp/verify-board.sh 2>&1 | tee /tmp/board-info.txt
# Paste board-info.txt back into the project.

line() { echo "===== $1 ====="; }

line "uname";          uname -a
line "os-release";     cat /etc/os-release 2>/dev/null || echo "(none)"
line "CPU / ISA (look for 'v' = RVV vector)"; cat /proc/cpuinfo
line "RVV present?";   grep -qiE 'rv64[a-z]*v' /proc/cpuinfo && echo "YES — RVV detected" || echo "NO — no vector ext visible to Linux"
line "core count";     nproc 2>/dev/null || grep -c ^processor /proc/cpuinfo
line "core freqs";     cat /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_cur_freq 2>/dev/null || echo "(cpufreq not exposed)"
line "memory (MB)";    free -m 2>/dev/null || head -3 /proc/meminfo
line "storage";        df -h 2>/dev/null
line "toolchain on board?"
for t in gcc cc g++ make cmake git python3 pip3 ldd; do
  printf "  %-8s " "$t"; command -v "$t" 2>/dev/null || echo "MISSING"
done
line "package manager?"
for p in apt apt-get opkg dnf yum; do
  printf "  %-8s " "$p"; command -v "$p" 2>/dev/null || echo "no"
done
line "libc / arch";    (ldd --version 2>&1 | head -1); echo "machine: $(uname -m)"
line "DONE"
