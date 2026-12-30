#!/bin/bash
# Hold /dev/nvidiactl + /dev/nvidia0..N open forever.
# On this NPU kernel the driver tears the adapter down on the last close and
# re-runs rm_init_adapter / ibmnpu init on every reopen; holding one fd keeps
# NV_FLAG_OPEN and usage_count > 0 so polling nvidia-smi never re-inits.
set -e
exec 3<>/dev/nvidiactl
i=4
for dev in /dev/nvidia[0-9]*; do
    [ -c "$dev" ] || continue
    eval "exec ${i}<>$dev"
    i=$((i + 1))
done
exec sleep infinity
