# 实现与部署

本文说明每个补丁改了什么、怎么构建、怎么部署、怎么回退。基线：Ubuntu 5.15.0‑204.214 内核源码、NVIDIA 550.54.14 驱动源码。

---

## 1. 补丁索引

### 内核（arch/powerpc，基线：Ubuntu 5.15.0‑204.214）

| 补丁 | 内容 | 必需 |
|---|---|---|
| `0001-powerpc-restore-npu-nvlink-5.15.patch` | 在 5.15 上恢复 powernv NPU/NVLink 支持（把上游 5.8 移除 nvlink 的改动反打回去 + 5.15 API 适配）。涉及 `opal.h`、`pci-bridge.h`、`pci.h`、`opal-call.c`、`pci.c`、`powernv/pci.h`、`pci-ioda.c`、`pseries/pci.c` 8 个文件 | 是（NPU PHB / IBMNPU 设备 / 设备树属性靠它出现） |
| `0002-powerpc-npu-ats-context.patch` | 从 RHEL 4.18 移植 kernel‑side ATS 上下文链：`mm_context_t.npu_context`、`struct npu` 的 ATSD 寄存器、`struct npu_context`、ATSD 失效、mmu_notifier 三回调、`pnv_npu2_init_context / destroy_context / handle_fault`（EXPORT_SYMBOL）、`pnv_npu2_init` 读 `ibm,mmio-atsd` / `ibm,nmmu-flush` | 可选（见下） |

> 实测 host 44 GB/s 并不依赖 0002（未打 0002 的纯 NPU 内核数字相同）。0002 的作用是让 `nvidia-uvm` 的 `uvm_ats_ibm.c` 能走 kernel ATS 分支（`UVM_ATS_IBM_SUPPORTED()=1`），供需要 GPU 主动发 ATS 翻译请求的场景使用。

5.15 相对 4.18 的 API 适配：`get_user_pages_remote()` 去 `tsk` 参数、`mm->mmap_sem`→`mm->mmap_lock`、`<linux/debugfs.h>` / `<asm/tlbflush.h>` / `<asm/mmu_context.h>` / `<asm/io.h>` / `<asm/reg.h>` / `<asm/tlb.h>` / `<linux/kref.h>` 头文件、`of_parse_phandle` 后补 `of_node_put`。

### 驱动（NVIDIA 550.54.14）

| 补丁 | 内容 | 必需 |
|---|---|---|
| `0003-nvidia-550-nvlink-window-47bit.patch` | `nv.c` 的 `nv_set_dma_address_size()`：`start_addr >= 1<<59 && phys_addr_bits < 47` 时把 `dma_dev.addressable_range.limit` 放宽到 47 bit（并打印 `npu-diag` 诊断行）。RM 早期只给 36/40 bit，不放宽则 `RmInitAdapter` 全失败 | 是 |
| `0004-nvidia-550-force-nvlink-addr-compression.patch` | `nv-pci.c` 的 `nv_init_ibmnpu_info(nv)` 之后：`if (nvl->npu) nvl->dma_dev.nvlink = NV_TRUE;`——让 `nv_dma_nvlink_addr_compress()` 走压缩分支，同时解除 `nv.c:3746` 的"只分配 node0"限制 | 是（根治） |
| `0005-nvidia-550-rcu-stub-5.15.patch` | `nv-vtophys.c` 末尾加 `void rcu_read_unlock_strict(void) {}`——5.15 内核把该符号导出为 GPL‑only，非 GPL 的 nvidia.ko 在 modpost 会失败 | 编译必需 |
| `0006-nvidia-550-ibmnpu-init-lock.patch` | `ibmnpu_linux.{c,h}`：`ibmnpu_brick_info_t` 增 `struct mutex init_lock`，`ibmnpu_init_device()` / `ibmnpu_unregister_device()` 全程持锁（避免并发 open/close 在 `registered` 上竞争与误注销） | 建议（稳定性） |

---

## 2. 构建 NPU‑ATS32K 内核

基线是 Ubuntu 5.15.0‑204.214 源码树（`linux_5.15.0.orig.tar.gz` + `linux_5.15.0-204.214.diff.gz` 展开）。

```bash
# 在源码树根目录
patch -p1 < patches/0001-powerpc-restore-npu-nvlink-5.15.patch
patch -p1 < patches/0002-powerpc-npu-ats-context.patch

# 内核 release 名字由 CONFIG_LOCALVERSION 决定，改成 -npu-ats32k
# （原树是 -generic 或 -npu；改后 uname -r = 5.15.224-npu-ats32k）
scripts/config --file .config --set-str LOCALVERSION "-npu-ats32k"
# 内核栈 16 KB -> 32 KB（修复 rm_init_adapter 栈溢出，见下）
scripts/config --file .config --set-val THREAD_SHIFT 15
make olddefconfig

make -j$(nproc) vmlinux      # 注意：ppc64 powernv 必须用裸 ELF vmlinux，不能用 zImage
make -j$(nproc) modules
make modules_install         # 装到 /lib/modules/5.15.224-npu-ats32k
```

`scripts/build-kernel.sh` 把这些步骤串起来（可传源码目录/输出目录）。

### 为什么需要 32 KB 内核栈

Ubuntu 默认 `CONFIG_THREAD_SHIFT=14`（16 KB 内核栈）。NVIDIA 550 的 `rm_init_adapter` 在 POWER9 上调用链很深（约 50 层 RM 内部函数）；GPU 空闲时每次 `nvidia-smi` 都会重新走一遍这条路径，在 `nv_open_q` 内核线程里栈溢出并 panic（`corrupted stack end detected inside scheduler`，pstore `dmesg-nvram-*` 有完整堆栈）。有实例持有 GPU 时 `nvidia-smi` 不会重新初始化，因此推理时稳定；实例停止后 2 s 轮询这类操作会概率性触发。改为 `CONFIG_THREAD_SHIFT=15`（32 KB）后栈溢出消失，6 链路与带宽不受影响；但空闲轮询还有第二类崩溃（偶发 ibmnpu init 失败 → 内存破坏），需要 §4.1 的 keep-open 持有者才能长期稳定。

**关键坑：用 `vmlinux`（裸 ELF），不要用 `zImage`。** ppc64 上 `make zImage` 产出的是 pseries 包装器，powernv 机器加载会卡在启动早期（无日志、无 panic）——只能物理断电。`file vmlinux` 应显示 `ELF 64-bit LSB executable, ... OpenPOWER`。

### grub 条目（一次性 next_entry）

`/etc/grub.d/40_custom` 追加（注意用 `/boot/vmlinux-…`，不是 `vmlinuz`）：

```
menuentry 'NPU-ATS32K 5.15.224-npu-ats32k' --class ubuntu --class gnu-linux {
    load_video
    insmod gzio
    insmod part_gpt
    insmod ext2
    search --no-floppy --fs-uuid --set=root <ROOT-UUID>
    linux /boot/vmlinux-5.15.224-npu-ats32k root=UUID=<ROOT-UUID> ro oops=panic panic=30 console=tty0 console=hvc0 ignore_loglevel
    initrd /boot/initrd.img-5.15.224-npu-ats32k
}
```

- 把 `/boot/vmlinux-5.15.224-npu-ats32k`、`initrd.img-5.15.224-npu-ats32k`、`System.map`、`config` 复制进 `/boot/`，`update-grub`。
- 切换：`sudo grub-editenv /boot/grub/grubenv set next_entry='NPU-ATS32K 5.15.224-npu-ats32k'` → 重启。
  grub 用这个条目启动一次后自动清空 next_entry；**任何崩溃/重启都会落回默认（生产内核）**。
- 命令行里建议带 `oops=panic panic=30`（panic 后 30 秒自动重启；配合一次性 `next_entry` 即自动回退生产内核）。

### 设为默认主内核（已实测）

验证通过后可以把 NPU-ATS32K 设为 grub 默认（本仓库实测状态：不设 `next_entry` 重启 → 自动进 `5.15.224-npu-ats32k` → 开机自动训 6 条链路）：

1. **条目必须写在 `/etc/grub.d/40_custom`**（不是直接改 `grub.cfg`——`update-grub` 会按 `grub.d` 重新生成，手写在 `grub.cfg` 里的条目会被冲掉）。
2. `/etc/default/grub`（要用 root 改）：
   - `GRUB_DEFAULT="NPU-ATS32K 5.15.224-npu-ats32k"`（菜单标题字符串；`update-grub` 会生成 `set default="NPU-ATS32K 5.15.224-npu-ats32k"`）
   - `GRUB_CMDLINE_LINUX="oops=panic panic=30 console=tty0 console=hvc0 ignore_loglevel"`（让 `update-grub` 生成的 Ubuntu 条目也带 panic 参数）
3. **`update-grub` 会把"版本号最新"的内核作为顶层 `Ubuntu` 条目的默认内核**——如果 `/boot` 里还留着旧的测试内核（例如 `5.15.224-npu-t-v1`，且它没有 `initrd.img`），默认条目会指向它并引导失败（Petitboot 退回菜单）。把不需要的旧测试内核文件从 `/boot` 移走（如 `mkdir /root/boot-old && mv /boot/vmlinux-5.15.224-npu-t* /boot/initrd.img-5.15.224-npu-t /root/boot-old/`），让"最新"变回 `5.15.224-npu-ats32k`（它有 initrd）。
4. `update-grub` 后先核对 `grub.cfg`：`set default="NPU-ATS32K 5.15.224-npu-ats32k"`、`menuentry 'NPU-ATS32K 5.15.224-npu-ats32k'` 存在、顶层 `Ubuntu` 条目的 `linux`/`initrd` 行指向 `5.15.224-npu-ats32k`；`grub-script-check /boot/grub/grub.cfg` 返回 0。
5. 重启验证（不设 `next_entry`）。
6. 回退：`grub-editenv set next_entry='Ubuntu'` + reboot，或把 `GRUB_DEFAULT` 改回 `0` + `update-grub`。

---

## 3. 构建打过补丁的 550 驱动模块

```bash
# 取 NVIDIA 550.54.14 ppc64le .run 并解包：bash NVIDIA-Linux-ppc64le-550.54.14.run --extract-only --target /path/to/x
cd /path/to/x/kernel
patch -p1 < .../0003-nvidia-550-nvlink-window-47bit.patch   # 路径相对 kernel/
patch -p1 < .../0004-nvidia-550-force-nvlink-addr-compression.patch
patch -p1 < .../0005-nvidia-550-rcu-stub-5.15.patch
patch -p1 < .../0006-nvidia-550-ibmnpu-init-lock.patch

make -j$(nproc) KERNEL_UNAME=5.15.224-npu-ats32k modules
# 产出 nvidia.ko / nvidia-uvm.ko / nvidia-drm.ko / nvidia-modeset.ko
```

安装：把 `nvidia.ko` 放到 `/lib/modules/5.15.224-npu-ats32k/updates/dkms/nvidia.ko`（dkms 管理的系统里，先备份原文件）。
`/etc/modprobe.d/99-npu-numa.conf`：

```
options nvidia NVreg_EnableUserNUMAManagement=0
options nvidia NVreg_DmaRemapPeerMmio=0
```

- `EnableUserNUMAManagement=0`：让 CUDA 正常（`=1` 时 cuInit 返回 3）。
- `DmaRemapPeerMmio=0`：实测无影响，沿用现场配置；可去掉。

驱动加载后 dmesg 应出现（每卡一份）：

```
NVRM: npu-diag: forced dma_dev.nvlink=TRUE
NVRM: npu-diag: bits=47 start=0x800000000000000 limit=0x8007fffffffffff tce_bypass=1
```

---

## 4. 6 条链路训练（开机自动）

`scripts/ac922-nvlink-all.sh` 的逻辑：

1. 只在 NPU 内核上执行（`uname -r` 含 `npu`；否则 `exit 0`）。
2. 先 `systemctl stop ac922-gpu-keepopen.service` 释放持有者，再卸载 `nvidia_uvm/nvidia_drm/nvidia_modeset/nvidia`。**不要 `fuser -k`**：强杀持有 CUDA/peer 映射的进程会把 RM 状态弄脏（见 §4.1）；被占用时改为等 5×2 s 重试，仍占用则报错退出。
3. `modprobe nvidia NVreg_EnableUserNUMAManagement=1` → sleep 5 → RM 训练 6 条链路。
4. 卸载，再 `modprobe nvidia`（默认 `=0`）→ 链路保持 trained，CUDA 正常。
5. 校验 `nvidia-smi nvlink -s -i 0` 有 6 条 `GB/s`；结尾 **不**设 `nvidia-smi -pm 1`（原因见 §4.1）。

systemd 服务 `ac922-nvlink-all.service`：oneshot，排在 GPU 相关服务与 `ac922-gpu-keepopen.service` 之前（`Before=...`），`WantedBy=multi-user.target`。
也可以在开机后手动执行 `/usr/local/bin/ac922-nvlink-all.sh`（跑完记得 `systemctl start ac922-gpu-keepopen.service`）。日志在 `/var/log/ac922-nvlink-all.log`。

### 4.1 空闲轮询与 keep-open 持有者（重要）

- **问题**：GPU 空闲时每次 `nvidia-smi` 都会触发 `nv_start_device()` → `rm_init_adapter` + `nv_init_ibmnpu_devices()`（`npu-diag` 日志约 1 行/秒）。16 KB 栈下先表现为 `rm_init_adapter` 栈溢出（`corrupted stack end detected inside scheduler`）；32 KB 栈之后仍会出现偶发 `Failed to initialize NPU device <brick> : -1`，失败后的清理路径造成内核内存破坏——实测过 `kernel BUG at mm/slub.c:384`、`__kmalloc` 野地址、`osq_lock`/rwsem 损坏，均在 `nv_open_q` 内核线程里，随后 panic。
- **`nvidia-smi -pm 1` 不可用**：legacy persistence mode 下 `nv_stop_device()` 跳过 `nv_free_msix_irq()` / `pci_disable_msix()`、保留 `NV_FLAG_USES_MSIX` 与 IRQ handler；下一次 open 的 `nv_init_ibmnpu_devices()` 一旦失败，`failed:` 路径就调 `pci_disable_msix()` → `free_msi_irqs()` 撞 `BUG_ON(irq_has_action(entry->irq + i))`（`drivers/pci/msi.c:369`）直接 panic。且 `nv_start_device()` 里 ibmnpu init 与是否 persistent 无关，`pm=1` 并没有挡住 ibmnpu 重复 init。
- **解法**：`ac922-gpu-keepopen.service` 用 shell 常驻持有 `/dev/nvidiactl` + `/dev/nvidia0..5` 共 7 个 fd（`exec 3<>/dev/nvidiactl`、`exec 4<>/dev/nvidia0` … 最后 `exec sleep infinity`）。`usage_count` 永不归零、`NV_FLAG_OPEN` 一直置位，其它进程（面板轮询、CUDA 作业）的 open/close 不会进入 `nv_start_device()`/`nv_stop_device()` → ibmnpu 每个 boot 只初始化一次。`nvidia-persistenced`（550 自带）只打开 `/sys/bus/pci/drivers/nvidia`，不持有 `/dev/nvidia*`，起不到这个作用。
  - `ac922-gpu-keepopen.service`：`After=ac922-nvlink-all.service`、`Before=` GPU 相关服务、`Restart=always`；`ac922-nvlink-all.service` 的 `Before=` 加 `ac922-gpu-keepopen.service`（保证开机先训 6 条、再由持有者打开设备）。
  - 安装：
    ```bash
    sudo install -m 755 scripts/ac922-gpu-keepopen.sh /usr/local/bin/
    sudo install -m 644 scripts/ac922-gpu-keepopen.service /etc/systemd/system/
    sudo systemctl daemon-reload && sudo systemctl enable ac922-gpu-keepopen.service
    ```
- **验证**：持有者运行时面板 2 s 轮询下 `npu-diag` 增量 0、`Failed to initialize NPU device` 0 次；自 2026-12-27 15:33 开机（15:41 起 keep-open 生效）至 12-31 00:51 连续 3 天 9 小时，0 panic、0 警告、6 条链路保持。

---

## 5. 验证

```bash
nvidia-smi nvlink -s -i 0
# Link 0..5 全部 25 GB/s（修复前只有 1/5 或 1/5+部分）

nvidia-smi nvlink -c -i 0      # 应列出 6 条
nvidia-smi topo -m             # 同组 PIX / 跨组 SYS（RM 拓扑表未更新，正常，不影响实测带宽）

nvcc -arch=sm_70 -o h2d_bench4 tools/h2d_bench4.cu && ./h2d_bench4 0 1
#   canAccessPeer = 1
#   kernel read of peer  ~44.4 GB/s
#   cudaMemcpyPeer       ~40.0 GB/s
#   kernel read of host  ~44.3 GB/s

nvcc -arch=sm_70 -o devtest tools/devtest.cu && ./devtest
#   device count = 6, p2p_peers=2 (每卡), canAccessPeer=1

dmesg | grep -c "unexpected DMA address compression"   # 应为 0
dmesg | grep -c "WARNING: CPU"                          # 应为 0

systemctl is-active ac922-gpu-keepopen                  # active (running)
dmesg | grep -c "npu-diag"                              # 稳定运行后不再增长（只有开机/重载期间那一段）
dmesg | grep -c "Failed to initialize NPU device"       # 应为 0
```

`tools/ats_bench.cu` 用于三档对照（pinned mapped / managed host-resident / HBM）；`tools/p2p_bench.cu` 用于 peer copy。

---

## 6. 回退

| 要回退什么 | 做法 |
|---|---|
| NPU 内核（回到生产内核或旧 NPU-ATS） | 若默认仍是生产内核：重启即可；若默认已是 NPU-ATS32K：`grub-editenv set next_entry='Ubuntu'` + reboot（回生产内核），或 `next_entry='NPU-ATS 5.15.224-npu-ats'`（回旧 NPU-ATS 内核），或 `GRUB_DEFAULT` 改回 `0` + `update-grub` |
| 驱动模块（回到原版 550） | 用备份的 `/lib/modules/5.15.224-npu-ats32k/updates/dkms/nvidia.ko` 覆盖回去；或 `rmmod` + `modprobe`（生产内核下无影响） |
| 开机 6 链路训练 | `systemctl disable ac922-nvlink-all.service` |
| keep-open 持有者 | `systemctl disable --now ac922-gpu-keepopen.service`（退回旧行为：空闲轮询会重新 init，长时间空闲有崩溃风险） |
| modprobe 参数 | 删掉 `/etc/modprobe.d/99-npu-numa.conf` 里对应行 |

注意：NPU 内核上 `rmmod nvidia`（驱动已完整初始化、NPU 窗口已建）曾观察到解映射窗口导致 checkstop 整机复位——所以不要在运行时随意卸载/重载驱动；训练脚本的卸载/重载是在 RM 尚未建立 6 链路（或刚训练完）的状态下进行的，已在多次冷启动验证。那期间如有 `nvidia-smi`/CUDA 占用，脚本会等待 5×2 s 重试，仍占用则报错退出（**不再 `fuser -k`**：强杀持有 CUDA/peer 映射的进程可能把 RM 状态弄脏）。手动重跑脚本后需要 `systemctl start ac922-gpu-keepopen.service`。

---

## 7. 与"纯 NPU 内核"的关系

- `0001` 打完、不打 `0002` 就是社区/早期研究的 "NPU 内核"（`5.15.224-npu`）：host 44 GB/s、peer 1.6 GB/s。
- 打 `0002` 得到 `5.15.224-npu-ats`（多一组 `pnv_npu2_*` 导出符号，`nvidia-uvm` 的 ATS 分支被编入）；再配上 `CONFIG_THREAD_SHIFT=15`（32 KB 栈）与 `LOCALVERSION="-npu-ats32k"` 就是最终使用的 `5.15.224-npu-ats32k`。
- `0003` + `0004` 是本仓库真正带来"全都要"的驱动补丁（与内核是否含 `0002` 无关）。
