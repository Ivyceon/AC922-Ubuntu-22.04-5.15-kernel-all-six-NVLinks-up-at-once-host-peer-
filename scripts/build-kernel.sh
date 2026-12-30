#!/bin/bash
# build-kernel.sh — build the NPU-ATS32K kernel (5.15, 32 KB kernel stacks) for AC922
#
# Usage:
#   scripts/build-kernel.sh /path/to/linux-source [OUTDIR]
#
# The source tree must be the Ubuntu 5.15.0-204.214 ppc64le kernel source
# (linux_5.15.0.orig.tar.gz + linux_5.15.0-204.214.diff.gz expanded).
# Patches 0001 (restore NPU/NVLink) and 0002 (kernel ATS context) are applied
# in place if not already present.
#
# Output: vmlinux (bare ELF — powernv needs this, NOT zImage) and modules.
set -euo pipefail

SRC="${1:?usage: $0 <linux-source-dir> [outdir]}"
OUT="${2:-$SRC/out-npu-ats32k}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PATCHES="$HERE/patches"
KVER="5.15.224-npu-ats32k"
JOBS="$(nproc)"

[ -f "$SRC/Makefile" ] || { echo "not a kernel source tree: $SRC" >&2; exit 1; }
cd "$SRC"

# --- 1. apply kernel patches (idempotent check) ---
for p in 0001-powerpc-restore-npu-nvlink-5.15.patch 0002-powerpc-npu-ats-context.patch; do
    if grep -q "pnv_npu2_init_context" arch/powerpc/include/asm/powernv.h 2>/dev/null && \
       [ "$p" = "0002-powerpc-npu-ats-context.patch" ]; then
        echo "already patched: $p"
        continue
    fi
    echo "applying $p"
    patch -p1 < "$PATCHES/$p"
done

# --- 2. configure ---
if [ -f /boot/config-$(uname -r) ] && [ ! -f .config ]; then
    cp "/boot/config-$(uname -r)" .config
fi
# Ubuntu headers/config carry LOCALVERSION from the vendor kernel; override.
scripts/config --file .config --set-str LOCALVERSION "-npu-ats32k"
# 32 KB kernel stacks: avoids NVIDIA 550 rm_init_adapter stack overflow on 16 KB stacks
scripts/config --file .config --set-val THREAD_SHIFT 15
make olddefconfig

# --- 3. build ---
echo "building vmlinux + modules (jobs=$JOBS) ..."
make -j"$JOBS" vmlinux
make -j"$JOBS" modules

# --- 4. stage output ---
mkdir -p "$OUT/boot" "$OUT/lib-modules"
cp vmlinux "$OUT/boot/vmlinux-$KVER"
cp System.map "$OUT/boot/System.map-$KVER" 2>/dev/null || true
cp .config "$OUT/boot/config-$KVER"
make INSTALL_MOD_PATH="$OUT/lib-modules" modules_install

cat <<EOF

build done: kernel release = $KVER
  $OUT/boot/vmlinux-$KVER
  $OUT/lib-modules/lib/modules/$KVER/

Install (run as root):
  cp $OUT/boot/vmlinux-$KVER /boot/
  cp $OUT/boot/System.map-$KVER /boot/ 2>/dev/null || true
  cp $OUT/boot/config-$KVER /boot/
  make -C $SRC INSTALL_MOD_PATH=/ modules_install
  update-initramfs -c -k $KVER
  # add grub menuentry (see docs/IMPLEMENTATION.md) and run update-grub

Switch (one-shot, falls back to the production kernel on any crash):
  sudo grub-editenv /boot/grub/grubenv set next_entry='NPU-ATS32K $KVER'
  sudo reboot
EOF

echo "NOTE: on ppc64 powernv the boot file MUST be the bare ELF vmlinux, not zImage."
