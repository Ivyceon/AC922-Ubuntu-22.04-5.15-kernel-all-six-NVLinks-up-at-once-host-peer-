#!/bin/bash
# ac922-nvlink-all.sh — 让 550 驱动在 NPU 内核上同时训练 host(2)+peer(4) 共 6 条 NVLink，且保持 CUDA 可用
# 原理：EnableUserNUMAManagement=1 时驱动把 GPU 内存 NUMA aperture 交给 RM，RM 训 6 条；
#       训完立刻换回默认(=0)重载：链路保持 trained，CUDA 正常（=1 时 cuInit 会返回 initialization error）。
set -u
LOG=/var/log/ac922-nvlink-all.log
log(){ echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

unload_all(){
    for m in nvidia_uvm nvidia_drm nvidia_modeset nvidia; do
        modprobe -r "$m" 2>/dev/null || true
    done
}

case "$(uname -r)" in *npu*) ;; *) log "skip: not NPU kernel"; exit 0;; esac

# release the persistent device holder (if running) so the driver can be unloaded
systemctl stop ac922-gpu-keepopen.service 2>/dev/null || true
unload_all
if lsmod | grep -q '^nvidia '; then
    # Do not force-kill GPU users here: abrupt death of a CUDA process (esp. with
    # peer/host-mapped buffers) can poison RM/NPU state on this platform.
    log "WARN: nvidia busy; retrying unload after short wait (no force-kill)"
    for i in 1 2 3 4 5; do
        sleep 2
        unload_all
        lsmod | grep -q '^nvidia ' || break
    done
fi
if lsmod | grep -q '^nvidia '; then log "ERROR: nvidia busy, abort"; exit 1; fi

modprobe nvidia NVreg_EnableUserNUMAManagement=1 NVreg_DmaRemapPeerMmio=0 || { log "ERROR: modprobe(=1) failed"; exit 1; }
sleep 5
n1=$(nvidia-smi nvlink -s -i 0 2>/dev/null | grep -c 'GB/s')
log "with =1: GPU0 active links = $n1"
if [ "$n1" -lt 6 ]; then log "WARN: =1 did not train 6 links"; fi

unload_all
[ -n "$(lsmod | grep "^nvidia ")" ] && { log "ERROR: nvidia still loaded"; exit 1; }
modprobe nvidia || { log "ERROR: modprobe(default) failed"; exit 1; }
sleep 1
n2=$(nvidia-smi nvlink -s -i 0 2>/dev/null | grep -c 'GB/s')
log "after reload (default =0): GPU0 active links = $n2"
[ "$n2" -ge 6 ] || exit 1
# NOTE: do NOT enable legacy persistence mode (nvidia-smi -pm 1): it leaves
# MSI-X enabled across close, and a later failed ibmnpu init trips
# BUG_ON(irq_has_action()) in free_msi_irqs -> panic.  Instead the
# ac922-gpu-keepopen.service (started after this unit) holds /dev/nvidia*
# open continuously, so no last-close ever happens and ibmnpu is initialized
# exactly once per boot.
log "done (6 links up; ac922-gpu-keepopen.service will hold /dev/nvidia* open)"
