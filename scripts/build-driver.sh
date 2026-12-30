#!/bin/bash
# build-driver.sh — build patched NVIDIA 550.54.14 modules for the AC922 NPU kernel
#
# Usage:
#   scripts/build-driver.sh /path/to/x [KERNEL_UNAME]
#
# /path/to/x is the directory produced by
#   bash NVIDIA-Linux-ppc64le-550.54.14.run --extract-only --target /path/to/x
# (contains kernel/, libnvidia-ml.so.550.54.14, nvidia-smi, ...)
#
# KERNEL_UNAME defaults to the running kernel; pass e.g. 5.15.224-npu-ats32k when
# building on the production kernel for the NPU kernel.
#
# Applies:
#   0003 nv.c     : 47-bit NVLink window (required, otherwise RmInitAdapter fails)
#   0004 nv-pci.c : force dma_dev.nvlink = NV_TRUE (root fix for the checkstop)
#   0005 nv-vtophys.c : rcu_read_unlock_strict stub (required to build on 5.15)
#   0006 ibmnpu_linux.{c,h} : per-brick mutex around ibmnpu init/unregister
#                    (stability; concurrent opens can otherwise race on registered)
set -euo pipefail

X="${1:?usage: $0 <nvidia-extract-dir> [kernel-uname]}"
KVER="${2:-$(uname -r)}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PATCHES="$HERE/patches"
JOBS="$(nproc)"

[ -d "$X/kernel/nvidia" ] || { echo "not an extracted driver dir: $X" >&2; exit 1; }
[ -d "/lib/modules/$KVER/build" ] || { echo "no kernel headers for $KVER" >&2; exit 1; }
cd "$X/kernel"

for p in 0003-nvidia-550-nvlink-window-47bit.patch \
         0004-nvidia-550-force-nvlink-addr-compression.patch \
         0005-nvidia-550-rcu-stub-5.15.patch \
         0006-nvidia-550-ibmnpu-init-lock.patch; do
    if patch -p1 --dry-run -s < "$PATCHES/$p" >/dev/null 2>&1; then
        echo "applying $p"; patch -p1 < "$PATCHES/$p"
    else
        echo "already applied or context differs: $p"
    fi
done

echo "building 550.54.14 modules for $KVER ..."
make -j"$JOBS" KERNEL_UNAME="$KVER" modules
ls -la nvidia.ko nvidia-uvm.ko 2>/dev/null || true

cat <<EOF

build done.
  $X/kernel/nvidia.ko   (contains "forced dma_dev.nvlink=TRUE")

Deploy (run as root):
  cp /lib/modules/$KVER/updates/dkms/nvidia.ko        /root/nvidia.ko.orig-$KVER   # backup
  cp $X/kernel/nvidia.ko  /lib/modules/$KVER/updates/dkms/nvidia.ko
  depmod -a $KVER

  /etc/modprobe.d/99-npu-numa.conf:
    options nvidia NVreg_EnableUserNUMAManagement=0
    options nvidia NVreg_DmaRemapPeerMmio=0

  Verify after reboot on the NPU kernel:
    dmesg | grep 'npu-diag'                  # "forced dma_dev.nvlink=TRUE" ×6
    /usr/local/bin/ac922-nvlink-all.sh       # train 6 links, reload =0
    nvidia-smi nvlink -s -i 0                # Link 0..5 = 25 GB/s
    $X/nvidia-smi nvlink -s -i 0             # (if using a different userland)
EOF
