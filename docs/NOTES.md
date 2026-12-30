# 注意事项、踩坑与已知限制

## 平台

- 验证平台：IBM Power System AC922（**8335‑GTW 水冷**，2× POWER9 22 核，128 GiB RAM，6× V100‑SXM2‑16GB），
  Ubuntu 22.04 ppc64le，内核 5.15.0‑204.214 基线（最终 release `5.15.224-npu-ats32k`），NVIDIA 550.54.14，CUDA 12.4，固件 OP910.70（skiboot 6.0.24）。
- 内存布局：NUMA node0 = 物理 0–64 GB，node8 = 物理 32 TB 起（`/proc/iomem`）。**node8 在 32 TB 偏移是地址压缩问题的关键**。
- 未验证：其它固件版本、其它 550.x 驱动、其它 AC922 型号（风冷 8335‑GTG/GTH 只有 4 条 peer 链路，本文只针对 6 卡水冷配置）。

## 内核

- **必须用裸 ELF `vmlinux`**（`/boot/vmlinux-<ver>`），不要用 `zImage`：ppc64 的 zImage 是 pseries 包装器，powernv 上会卡在启动早期（无日志无 panic，只能物理断电）。
- 切换 NPU 内核建议用 `grub-editenv set next_entry=...` 一次性进入（启动后自动清空；崩溃重启自动回生产内核）。确认稳定后可以设为默认主内核——步骤与踩坑见 `IMPLEMENTATION.md`「设为默认主内核」（手工条目必须放 `/etc/grub.d/40_custom`；`update-grub` 会把版本号最新的内核当默认，旧测试内核要移出 `/boot`，否则顶层 `Ubuntu` 条目可能指向一个无 initrd 的内核导致引导停菜单）；本仓库实测默认项已是 `NPU-ATS32K 5.15.224-npu-ats32k`。
- **必须 `CONFIG_THREAD_SHIFT=15`（32 KB 内核栈）**：16 KB 栈会让 NVIDIA 550 `rm_init_adapter` 在 `nv_open_q` 线程栈溢出 panic（`corrupted stack end detected inside scheduler`），GPU 空闲时每次 `nvidia-smi` 都会触发（概率性；有实例占用 GPU 时不触发）。pstore `dmesg-nvram-*` 可看到完整堆栈。32 KB 解决了栈溢出，但**不解决**后面的 ibmnpu init 失败/内存破坏——两组修复都要（见下节「空闲轮询与 keep-open 持有者」）。
- 内核命令行带 `oops=panic panic=30`：panic 后 30 秒自动重启（回到生产内核）。
- 建议把生产内核的 `nvidia.ko` 保留不动；NPU 内核的模块单独放在 `/lib/modules/<ver>/updates/dkms/`。
- NPU 内核上 `rmmod nvidia`（已完整初始化、NPU 窗口已建）有风险：曾经观察到解映射窗口时整机 checkstop 复位。
  `ac922-nvlink-all.sh` 的卸载/重载流程（开机后、GPU 空闲时）已多次验证安全；但不要在跑着推理任务时手动 `rmmod`。
  如果 `nvidia-smi` 卡住不退，先 `pkill -9 nvidia-smi` 再操作。
- GPU 空闲时不要让面板类工具高频轮询 `nvidia-smi`（32 KB 栈也一样，只是崩溃形态不同）：每次轮询都会重跑 `nv_start_device`（`rm_init_adapter` + `nv_init_ibmnpu_devices`）。必须配 `ac922-gpu-keepopen` 持有者（见下节）。
- 判断设备树节点要用 `/sys/firmware/devicetree/base`（`/proc/device-tree` 是符号链接，`find` 默认不跟）。

## 驱动 / CUDA

- `NVreg_EnableUserNUMAManagement=1` 时 `cuInit` 返回 3（initialization error），`nvidia-smi` 正常——这是设计如此：
  驱动把显存 NUMA 节点标成 OFFLINE 等用户态 online，libcuda 不做这一步。所以 `=1` 只用于训练链路，之后必须重载回 `=0`。
- 我们的 `0004` 补丁让 `=0` 下也走 NVLink 地址压缩（`dma_dev.nvlink=TRUE`），因此 `=0` 下 node8 内存可用（跨 NUMA）。
- `nvidia-smi topo -m` 在 `=0` 重载后仍显示 PIX（RM 的拓扑表在 =0 时没记 peer 链路）——**只是显示**，
  CUDA P2P（`canAccessPeer=1`、`p2p_peers=2`）和带宽（44 GB/s）都正常，以实测为准。
- 驱动补丁锚定 550.54.14 的源码上下文；其它 550.x 需要手工对齐。
- 低版本驱动对照：470.256.02 在 `=0` 下本来 6 条（没有"只训 sysmem"逻辑），但不支持 CUDA 12.4；525/535 与 550 一样是 2 条。

## 地址压缩（核心）

- GPU 经 NVLink 发的 DMA 地址必须是 47‑bit 压缩格式（`nv_compress_nvlink_addr`，与 skiboot Coral 压缩逐位一致）。
- 只要 dmesg 出现 `unexpected DMA address compression (0x8002…, 0x8000_80…)`，就说明有 node8 地址被映射且驱动没压缩——
  接着任何真正的 GPU 访问都会 checkstop（实测加载阶段出警告、第一个请求挂机）。
  修复后这条警告必须为 0。
- node0 地址（`0x8000_00…`）压缩前后相同，所以只绑 node0 的小测试看不出问题；不要以"绑 node0 的测试通过"判定 OK。
- `nv.c:3746` 的 `if (nv && nvl->npu && !nvl->dma_dev.nvlink) at->node_id = 0;` 是 NVIDIA 故意在"NVLink 未启用时只用 node0"
  的 workaround；`nvlink=TRUE` 后解除，驱动内部分配也能落 node8。

## 空闲轮询与 keep-open 持有者（稳定性）

- **背景（2026-12-26/27 实测）**：32 KB 栈之后，机器在 GPU 空闲、面板每 2 s 跑 `nvidia-smi` 的情况下仍会 panic（一夜 8 次，间隔 3–81 分钟）。pstore 里的不同现场：
  - `nv_open_q` → `rm_init_adapter` → `__kmalloc` 野地址 `0xff3f…`（`Oops: Kernel access of bad area`）；
  - `kernel BUG at mm/slub.c:384`；
  - `nvidia-smi` ioctl 路径的 `osq_lock` rwsem 结构损坏；
  - 每次崩溃前几分钟内都出现过 1–5 条 `nvidia-nvlink: Failed to initialize NPU device <brick> : -1` + `NVRM: failed to initialize ibmnpu devices … minor N`。
- **原因**：`nv_open_device()` 在 `NV_FLAG_OPEN` 未置位（= 上一个使用者已关闭）时会调 `nv_start_device()`，而 `nv_start_device()` **无条件**调 `nv_init_ibmnpu_devices()`（无论是否 persistent），`nv_close_device()` 又调 `nv_unregister_ibmnpu_devices()`。空闲轮询下每秒一次初始化/注销，偶发 `ibmnpu_lib_initialize_device()` 返回 -1，失败后的清理路径破坏内核内存。
- **不要用 `nvidia-smi -pm 1`**：legacy 持久化在 `nv_stop_device()` 里跳过 `nv_free_msix_irq()`/`pci_disable_msix()`，MSI-X 与 IRQ handler 一直保留；下一次 open 的 ibmnpu init 失败时，`failed:` 路径调 `pci_disable_msix()` → `free_msi_irqs()` 撞 `BUG_ON(irq_has_action(entry->irq + i))`（`drivers/pci/msi.c:369`）→ panic（2026-12-27 15:29 实测）。`nv_start_device()` 里的 ibmnpu init 不受 persistent 影响，所以 pm=1 也没减少 ibmnpu 的重复 init。
- **解法：`ac922-gpu-keepopen.service`**（`/usr/local/bin/ac922-gpu-keepopen.sh`）常驻打开 `/dev/nvidiactl` + `/dev/nvidia0..5`（7 个 fd）并 `exec sleep infinity`。这样 `usage_count` 永不归零、`NV_FLAG_OPEN` 一直置位：其它进程的 open/close 不进入 `nv_start_device()`/`nv_stop_device()`，`nv_init_ibmnpu_devices()` 每个 boot 只跑一次。
  - `nvidia-persistenced`（550 自带二进制）在 ppc64le 上只打开 `/sys/bus/pci/drivers/nvidia`，不持有 `/dev/nvidia*`，**起不到作用**。
  - 排序：`ac922-nvlink-all.service` → `ac922-gpu-keepopen.service` → GPU 业务服务；`ac922-nvlink-all.service` 加 `Before=ac922-gpu-keepopen.service`，后者 `After=ac922-nvlink-all.service`。
  - 手动重跑 `ac922-nvlink-all.sh`：脚本开头会 `systemctl stop ac922-gpu-keepopen.service` 释放设备，跑完需手动 `systemctl start ac922-gpu-keepopen.service`。脚本里**不再 `fuser -k`**（见下）。
- **效果**：持有者生效后面板 2 s 轮询下 `npu-diag` 日志增量从约 1 行/秒变为 **0**，`Failed to initialize NPU device` 0 次；2026-12-27 15:33 开机（15:41 keep-open 生效）→ 12-31 00:51 连续 **3 天 9 小时**无 panic、无警告、6 条链路保持（期间有 6 卡 prefill 测试与面板轮询）。
- **不要强杀 GPU 进程**：OOM/超时/`fuser -k` 突然杀掉持有 CUDA 上下文、P2P/peer 映射或 host-mapped 缓冲的进程，可能留下坏掉的 RM/NPU 状态；曾在 OOM 杀掉 6 卡进程 39 分钟后出现一批 `Failed to initialize NPU device` 并 panic。`ac922-nvlink-all.sh` 的占用处理已从 `fuser -k` 改为等待重试 + 报错退出。

## 6 链路训练脚本

- `ac922-nvlink-all.sh` 只在 `uname -r` 含 `npu` 时执行，其它内核直接 `exit 0`。
- 脚本开头先 `systemctl stop ac922-gpu-keepopen.service` 释放持有者，再卸载驱动；若有其他进程占用 `/dev/nvidiactl`（桌面、监控面板、调度服务），**不会 `fuser -k`**，而是等 5×2 s 重试，仍占用则报错退出。
  所以 **systemd 顺序**上把它排在 GPU 相关服务与 keep-open 服务之前（`Before=...`），开机时最先跑。
- 若开机后手动执行，请先停掉占 GPU 的服务（脚本会停 keep-open，业务服务要自己先停）；跑完 `systemctl start ac922-gpu-keepopen.service`。
- 脚本结尾不再设置 `nvidia-smi -pm 1`（理由见上节）。
- 日志：`/var/log/ac922-nvlink-all.log`。

## 已知限制

- 只在 **550.54.14 + Ubuntu 5.15.0‑204.214 基线（最终 `5.15.224-npu-ats32k`）** 上完整验证；已做 3 轮 prefill/decode + 多轮带宽基准（0 崩溃、0 dmesg 警告）；加上 keep-open 持有者后已连续运行 3 天 9 小时（2026-12-27 15:33 → 12-31 00:51）无 panic、无 `Failed to initialize NPU device`、无 dmesg 警告，期间面板 2 s 轮询与 6 卡 prefill 测试照常运行。
- 没有做 SBR 重训、也没有深入验证 RM 内部"为什么只在 =1 时把 6 条放进链路表"；不修改 RM 二进制。
- ATS（`0002`）编译进了 kernel ATS 上下文，但本次验证中未实际启用（`EnableUserNUMAManagement=0` → `UVM ATS` 路径不走）；44 GB/s 与它无关。
- 输入文件里的历史实验（RM 注册表键、535 驱动、SBR 等）都是阴性结果，保留在 `docs/FINDINGS.md` 以便别人少走弯路。
