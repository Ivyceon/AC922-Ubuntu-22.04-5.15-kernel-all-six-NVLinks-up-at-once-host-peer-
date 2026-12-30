# 补丁说明

所有补丁都是普通 unified diff，可用 `patch -p1` 或 `git apply` 应用。

## 基线

| 补丁 | 基线 | 应用位置 |
|---|---|---|
| 0001 / 0002 | Ubuntu 5.15.0‑204.214 内核源码树（`linux_5.15.0.orig.tar.gz` + `linux_5.15.0-204.214.diff.gz` 展开后的根目录） | 源码树根目录（`-p1`） |
| 0003 / 0004 / 0005 / 0006 | NVIDIA 550.54.14 ppc64le 源码（`.run --extract-only` 得到的 `kernel/` 目录） | `kernel/` 目录（`-p1`） |

> 内核构建配置：`CONFIG_LOCALVERSION="-npu-ats32k"`、`CONFIG_THREAD_SHIFT=15`（32 KB 内核栈，修复 NVIDIA 550 `rm_init_adapter` 在 16 KB 栈上的溢出），详见 `docs/IMPLEMENTATION.md` §2。

## 清单

### `0001-powerpc-restore-npu-nvlink-5.15.patch`
在 Ubuntu 5.15 上恢复 powernv 的 NPU/NVLink 支持：上游 commit *"powerpc/powernv: remove the nvlink support"*（5.8）被反打回来，并对 5.15 做 API 适配。
改了 8 个文件：`arch/powerpc/include/asm/{opal.h,pci-bridge.h,pci.h}`、`platforms/powernv/{opal-call.c,pci.c,pci.h,pci-ioda.c}`、`platforms/pseries/pci.c`。
作用：NPU PHB 被初始化、IBMNPU 模拟设备出现、设备树属性齐全，驱动才能绑上 NPU 并看到 NVLink。

### `0002-powerpc-npu-ats-context.patch`
把 RHEL 4.18 的 kernel‑side ATS 上下文移植到 5.15：`mm_context_t.npu_context`、`struct npu` 的 ATSD 寄存器、`struct npu_context`、ATSD 失效、mmu_notifier 三回调、`pnv_npu2_init_context / destroy_context / handle_fault`（EXPORT_SYMBOL）、`pnv_npu2_init` 读 `ibm,mmio-atsd` / `ibm,nmmu-flush`。
改了 3 个文件：`arch/powerpc/include/asm/book3s/64/mmu.h`、`arch/powerpc/include/asm/powernv.h`、`arch/powerpc/platforms/powernv/npu-dma.c`。
**可选**：44 GB/s 的 host NVLink 与它无关（纯 NPU 内核同样 44 GB/s）；需要 kernel ATS 时用。

### `0003-nvidia-550-nvlink-window-47bit.patch`
`nv.c` 的 `nv_set_dma_address_size()`：当 `start_addr >= 1<<59 && phys_addr_bits < 47` 时把 `dma_dev.addressable_range.limit` 放宽到 47 bit（并加 `npu-diag` 诊断打印）。
**必需**：RM 早期只给 36/40 bit 的窗口，不补的话 `RmInitAdapter failed` 全卡失败。

### `0004-nvidia-550-force-nvlink-addr-compression.patch`
`nv-pci.c` 的 `nv_init_ibmnpu_info(nv)` 之后：`if (nvl->npu) nvl->dma_dev.nvlink = NV_TRUE;`。
**必需（根治）**：`=0` 重载后 RM 不调 `nv_dma_enable_nvlink()`，`dma_dev->nvlink` 为 FALSE 会让驱动不压缩 NVLink DMA 地址 → node8 内存被 NPU2 解错 → checkstop。强制 TRUE 后压缩生效，同时解除 `nv.c:3746` 的"只分配 node0"限制。

### `0005-nvidia-550-rcu-stub-5.15.patch`
`nv-vtophys.c` 末尾加 `void rcu_read_unlock_strict(void) {}`。5.15 内核把该符号导出为 GPL‑only，非 GPL 的 `nvidia.ko` 在 modpost 会报错；5.15 ppc64le 上编译必需。

### `0006-nvidia-550-ibmnpu-init-lock.patch`
`ibmnpu_linux.h` / `ibmnpu_linux.c`：`ibmnpu_brick_info_t` 增加 `struct mutex init_lock`（probe 时 `mutex_init`），`ibmnpu_init_device()` 全程持锁（检查 `registered` → register → initialize → 置位，失败时 unregister 也在锁内），`ibmnpu_unregister_device()` 持锁调用 `ibmnpu_lib_unregister_device()`。
**建议（稳定性）**：并发 GPU open/close（面板 nvidia-smi、NVML、CUDA）时避免同一 brick 的 `registered` check-then-act 竞争与误注销。

## 应用示例

```bash
# 内核（在 5.15 源码树根目录）
patch -p1 < patches/0001-powerpc-restore-npu-nvlink-5.15.patch
patch -p1 < patches/0002-powerpc-npu-ats-context.patch

# 驱动（在 550.54.14 的 kernel/ 目录）
patch -p1 < patches/0003-nvidia-550-nvlink-window-47bit.patch
patch -p1 < patches/0004-nvidia-550-force-nvlink-addr-compression.patch
patch -p1 < patches/0005-nvidia-550-rcu-stub-5.15.patch
patch -p1 < patches/0006-nvidia-550-ibmnpu-init-lock.patch
```

> 驱动补丁基于 550.54.14 的上下文；其它版本可能要用 `patch --fuzz` 或手工对齐（逻辑等价）。
