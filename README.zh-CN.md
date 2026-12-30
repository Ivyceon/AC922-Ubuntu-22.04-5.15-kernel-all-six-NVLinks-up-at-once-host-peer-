# AC922 + Ubuntu 22.04（5.15 内核）：让 NVLink 的 host 链路和 peer 链路同时全开（6 条）

[English](README.md) · **简体中文**

本仓库记录在 **IBM Power System AC922**（2× POWER9、128 GiB 内存、6× Tesla V100‑SXM2‑16GB）上，让 Ubuntu 22.04（5.15 内核）同时启用 **全部 6 条 NVLink**（2 条 GPU↔CPU sysmem 链路 + 4 条 GPU↔GPU peer 链路）的完整过程、补丁与实测数据。

这是 AC922 的出厂设计能力：每颗 V100 的 6 条 NVLink 中，2 条连 CPU（经 NPU/NVLink 到 POWER9 内存），4 条连同插槽另外两颗 GPU。水冷版（8335‑GTW/GTX）的 150 GB/s/GPU 规格正是 6 条全开的数字。Ubuntu 5.15 上这套能力要自己补回来：原装内核把 NPU/NVLink 关掉了（host 只能走 PCIe），打好内核补丁后驱动又只给一组链路。

| 路径 | Ubuntu 5.15 原装内核 | 本文（NPU 内核 + 驱动补丁 + 6 链路） |
|---|---:|---:|
| GPU ↔ host 内存（kernel 读 mapped host） | 1.6 GB/s（走 PCIe） | **44.3 GB/s** |
| GPU ↔ GPU peer（kernel 读 peer） | 48 GB/s（4 条 peer 链路） | **44.4 GB/s** |
| GPU ↔ GPU peer（`cudaMemcpyPeer`） | — | **40.0 GB/s** |
| GPU active links | 4 条（0/2/3/4） | **6 条（0–5 全 25 GB/s）** |
| CUDA 12.4 应用 | 正常 | 正常 |
| 真实 6 卡 LLM 推理负载 | 正常 | **3 轮连续稳定、0 警告** |
| GPU 空闲 + 面板 2 s `nvidia-smi` 轮询（多日运行） | — | **连续 3 天 9 小时，0 崩溃、0 警告** |

> 本文的 NPU 内核（`5.15.224‑npu` / `5.15.224‑npu‑ats` / 最终的 `5.15.224‑npu‑ats32k`，由 `patches/0001`、`0002` 构建）是这项工作自己编译的，与驱动补丁（`0003`、`0004`）、6 链路训练脚本、32 KB 内核栈（见「问题与解决」第 4–5 点）共同构成本文的完整方案；各阶段（只上内核、6 链路但未打驱动补丁等）的数据都收在 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)。本文只讨论 NVLink 本身，不涉及模型加速内容。

---

## 问题与解决

这套修复的直接动机来自 **DeepSeek‑V4.1‑Flash‑1214** 在 6×V100‑16GB（96 GiB 显存）上的运行：1214 的全部专家约 107.9 GiB，显存放不下，约 50 GB 专家常驻主机内存（实测对半落在两个 NUMA 节点：node0 30.42 GB / node8 29.81 GB）——GPU↔host 的高带宽与跨 NUMA 的正常内存因此成为刚需。这件事从 DeepSeek 1017 时就开始研究了，后来 1214 发布，到现在才终于解决。

**问题**：AC922 上 GPU 访问主机内存有两条路径：普通 PCIe（1.6 GB/s，x2 Gen3）和 NVLink 的 1 号/5 号链路（NPU，44 GB/s）。原装 Ubuntu 5.15 内核没有 powernv 的 NPU/NVLink 支持（上游 5.8 移除，host 只能走 PCIe）；用 `0001`/`0002` 把 NPU 内核补回来后，NVIDIA 驱动的二进制 NVLink 管理库（RM）在 POWER9 上**按平台二选一**：检测到 IBMNPU 设备就只配置 2 条 sysmem 链路，检测不到就只配置 4 条 peer 链路——于是 host 44 GB/s 与 peer 48 GB/s 不能兼得。换 525/535/550 驱动版本结果相同；RM 注册表键（`RMNvLinkUsePeer` 等）无效；内核与 skiboot 只搭建设备树和 NPU PHB，不做链路训练。详见 [`docs/FINDINGS.md`](docs/FINDINGS.md)。

**解决**：

1. **内核准入**：Ubuntu 5.15 需要恢复 powernv 的 NPU/NVLink 支持（上游在 5.8 里移除了它，Ubuntu 5.15 没有）——[`patches/0001`](patches/0001-powerpc-restore-npu-nvlink-5.15.patch)。另附一份可选的 ATS 上下文移植（[`patches/0002`](patches/0002-powerpc-npu-ats-context.patch)，用于 kernel 侧 ATS；实测 44 GB/s 并不依赖它）。

2. **6 条链路训练**：`NVreg_EnableUserNUMAManagement=1` 时驱动把 GPU 内存的 NUMA aperture 交给 RM，RM 会训练全部 6 条链路——但 `=1` 状态下 `cuInit` 会失败（CUDA 初始化错误 3）。做法是 **`=1` 只用来训练，训完立刻换回默认 `=0` 重载**：链路保持 trained，CUDA 恢复正常。脚本：[`scripts/ac922-nvlink-all.sh`](scripts/ac922-nvlink-all.sh) + systemd 服务。

3. **根治：强制 NVLink DMA 地址压缩**（1 行驱动补丁，[`patches/0004`](patches/0004-nvidia-550-force-nvlink-addr-compression.patch)）：
   - GPU 经 NVLink 发出的 DMA 地址必须做 POWER9 的 47‑bit 地址压缩（与 skiboot 的 "Coral" 压缩逐位一致）。
   - `=0` 重载后 RM 不调用 `nv_dma_enable_nvlink()`，`dma_dev->nvlink` 为 FALSE → 驱动**不压缩**地址 → GPU 发出未压缩的 `0x8002…`（node8 内存，32 TB 偏移）→ NPU2 按压缩格式解压得到错误地址 → **静默数据错误 / NPU2 checkstop（整机复位）**。node0 地址（`0x8000_00…`）压缩后不变，所以只绑 node0 的测试"碰巧"全对。
   - 补丁在 `nv-pci.c` 的 `nv_init_ibmnpu_info()` 后：`if (nvl->npu) nvl->dma_dev.nvlink = NV_TRUE;`。效果：压缩生效（`unexpected DMA address compression` 警告消失），且 `nv.c` 里"NVLink 未启用时只分配 node0"的限制解除 → **node8 内存可用（跨 NUMA）**。
   - 另需 [`patches/0003`](patches/0003-nvidia-550-nvlink-window-47bit.patch)：把 NVLink 地址窗口从 RM 早期的 36/40 bit 放宽到 47 bit，否则 `RmInitAdapter` 全部失败。

4. **稳定性：内核栈 16 KB → 32 KB**（`CONFIG_THREAD_SHIFT=15`，构建配置，无需补丁）：NVIDIA 550 的 `rm_init_adapter` 在 POWER9 上调用链很深，GPU 空闲时每次 `nvidia-smi` 都会完整走一遍这条路径，会在 `nv_open_q` 内核线程里栈溢出并 panic（`corrupted stack end detected inside scheduler`）——面板 2 s 轮询时概率性触发。改为 32 KB 栈（release `5.15.224-npu-ats32k`）后栈溢出消失。

5. **稳定性：空闲轮询不再重复初始化（keep-open 持有者）**：32 KB 栈之后还有第二类崩溃——GPU 空闲时面板每 2 s 一次 `nvidia-smi`，每次都要走一遍 `nv_start_device` → `nv_init_ibmnpu_devices`，偶发 `Failed to initialize NPU device … : -1`，失败后的清理路径会把内核内存弄坏（`mm/slub.c` BUG、`__kmalloc` 野指针、rwsem 损坏；若开着 `nvidia-smi -pm 1` 还会在 `free_msi_irqs` 的 `BUG_ON(irq_has_action())` 处 panic）；同时驱动补丁 [`patches/0006`](patches/0006-nvidia-550-ibmnpu-init-lock.patch) 为每个 brick 的 init/unregister 加互斥锁。最终做法：**不要让驱动看到“最后一个关闭”**——[`scripts/ac922-gpu-keepopen.sh`](scripts/ac922-gpu-keepopen.sh) + systemd 服务常驻持有 `/dev/nvidiactl` 和 `/dev/nvidia0..5`（7 个 fd），适配器在开机时初始化一次，之后面板轮询、CUDA 作业怎么开关都不会再触发 `rm_init_adapter` / `nv_init_ibmnpu_devices`。**不要使用 legacy persistence mode（`nvidia-smi -pm 1`）**：它在 close 时保留 MSI-X 与 IRQ handler，随后任何一次 ibmnpu 初始化失败都会在 `pci_disable_msix()` → `free_msi_irqs()` 踩 `BUG_ON(irq_has_action)` 直接 panic。实测：该服务生效后连续 3 天 9 小时（2026-12-27 15:41 → 12-31 00:51）无崩溃、`Failed to initialize NPU device` 0 次、dmesg 0 警告，期间面板 2 s 轮询与 6 卡 prefill 测试照常运行。

---

## 特性概览

- **6 条 NVLink 全开**：每卡 Link 0–5 全部 25 GB/s（host 2 条 Link 1/5 + peer 4 条 Link 0/2/3/4），`nvidia-smi nvlink -s` 六条齐活，达到 AC922 水冷版 150 GB/s/GPU 的设计互联。
- **三条带宽路径同时可用**：kernel 读 mapped host **44.3 GB/s**（原装内核 1.6）、kernel 读 peer **44.4 GB/s**、`cudaMemcpyPeer` **40.0 GB/s**；`devtest` 显示 6 卡 `p2p_peers=2`、`canAccessPeer=1`。
- **Ubuntu 5.15 内核补齐**（`patches/0001` / `0002`）：恢复 powernv NPU/NVLink 支持（8 个文件：OPAL 调用、NPU 设备树属性、NPU PE 关联等），可选移植 RHEL 4.18 的 kernel‑side ATS 上下文（3 个文件：`pnv_npu2_init_context/destroy_context/handle_fault`、ATSD 失效、mmu_notifier）。
- **6 条链路训练流程**（`scripts/ac922-nvlink-all.sh` + systemd）：`EnableUserNUMAManagement=1` 触发 RM 训练 6 条链路，随后换回默认 `=0` 重载——链路保持 trained 且 CUDA 正常；开机自动执行（排在 GPU 服务之前）。
- **32 KB 内核栈**（`CONFIG_THREAD_SHIFT=15`）：修复 NVIDIA 550 `rm_init_adapter` 在 16 KB 栈上溢出导致的偶发 panic（GPU 空闲时被 `nvidia-smi` 触发）。32 KB 解决栈溢出；空闲轮询的其余初始化/清理风险由下一条的 keep-open 持有者消除。
- **keep-open 持有者**（`scripts/ac922-gpu-keepopen.sh` + systemd）：常驻打开 `/dev/nvidiactl` + `/dev/nvidia0..5`，消除空闲轮询对 `nv_start_device`/`nv_init_ibmnpu_devices` 的每秒重复调用（`npu-diag` 日志从 ~1 行/秒变 0），实测连续 3 天 9 小时 0 崩溃、0 警告；同时提供 `patches/0006`（ibmnpu init/unregister 互斥锁）以降低并发竞争。
- **地址压缩根治**（`patches/0004`，1 行）：强制 `dma_dev.nvlink = NV_TRUE` → 47‑bit NVLink 地址压缩生效（`unexpected DMA address compression` 警告消失），并解除 node0 分配限制 → **node8 内存可用（跨 NUMA）**，消除首个请求即 NPU2 checkstop 的问题。
- **47‑bit NVLink 窗口**（`patches/0003`）：RM 早期只给 36/40 bit 窗口，放宽到 47 bit 后 `RmInitAdapter` 全过（否则 6 卡全废）。
- **稳定性验证**：6 卡全占的真实 LLM 负载（prefill 4.1K/11K tokens + decode 512/1024）在修复前第一个请求就 checkstop，修复后 3 轮连续通过、0 崩溃、dmesg 0 警告；加上 keep-open 持有者后已连续运行 3 天 9 小时以上、0 崩溃。
- **自带基准工具**：`h2d_bench4`（HBM / peer / host 三路带宽 + `cudaMemcpyPeer`）、`ats_bench`（pinned mapped / managed host-resident / HBM）、`p2p_bench`、`devtest`（设备与 P2P 能力）。

---

## 实测数据（节选）

同一台水冷 AC922（8335‑GTW），驱动 550.54.14，CUDA 12.4，`h2d_bench4`（GPU0↔GPU1）：

| 项目 | 中间阶段：NPU 内核 + 6 链路，未打压缩补丁 | 最终：+ 压缩补丁 |
|---|---:|---:|
| `nvidia-smi nvlink -s -i 0` | 2 条或 6 条（不稳定状态） | **Link 0–5 全 25 GB/s** |
| kernel read of peer | 1.6 / 44.4（但真实负载会崩） | **44.4 GB/s** |
| cudaMemcpyPeer | 27.2–34.4 | **40.0 GB/s** |
| kernel read of host | 44.4 | **44.3 GB/s** |
| H2D / D2H（pinned copy） | 34.3 / 36.8 | 34.3 / 36.8 |
| P2P（devtest） | — | 6 卡、`p2p_peers=2`、`canAccessPeer=1` |
| 真实 6 卡 LLM 推理（prefill 4.1K/11K tokens + decode 512/1024） | 第一个请求即整机复位 | **3 轮连续通过，0 崩、dmesg 0 警告** |

完整表格（含原装内核基线、修复前各阶段）见 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)。

---

## 仓库结构

```
README.md                                        English
README.zh-CN.md                                  本中文说明
docs/FINDINGS.md                                 机制排查：为什么"二选一"、6 链路怎么来的、地址压缩根因
docs/IMPLEMENTATION.md                           实现细节：内核/驱动构建、补丁位置、部署步骤、回退
docs/BENCHMARKS.md                               全部实测数据表
docs/NOTES.md                                    注意事项、踩坑、已知限制
docs/bench_nvlink_2026-12-25.json                实测数据（机器可读）
patches/README.md                                补丁清单、基线要求、应用方法
patches/0001-powerpc-restore-npu-nvlink-5.15.patch   5.15 Ubuntu 恢复 powernv NPU/NVLink 支持
patches/0002-powerpc-npu-ats-context.patch           5.15 kernel 侧 ATS 上下文移植（可选）
patches/0003-nvidia-550-nvlink-window-47bit.patch    驱动：NVLink 地址窗口 47 bit（必需）
patches/0004-nvidia-550-force-nvlink-addr-compression.patch 驱动：强制 dma_dev.nvlink=TRUE（根治）
patches/0005-nvidia-550-rcu-stub-5.15.patch          驱动：5.15 ppc64le 编译用的 rcu stub（编译必需）
patches/0006-nvidia-550-ibmnpu-init-lock.patch  驱动：ibmnpu init/unregister 每 brick 互斥锁（稳定性）
scripts/build-kernel.sh                          构建 NPU-ATS32K 内核（32 KB 内核栈，powernv 裸 ELF vmlinux）
scripts/build-driver.sh                          为 NPU 内核编译打过补丁的 NVIDIA 550 内核模块
scripts/ac922-nvlink-all.sh                      训练 6 条链路并重载回 =0（CUDA 正常）
scripts/ac922-nvlink-all.service                 systemd 开机执行（在 GPU 服务之前）
scripts/ac922-gpu-keepopen.sh                   常驻持有 /dev/nvidiactl + /dev/nvidia0..5（阻止空闲轮询重复初始化）
scripts/ac922-gpu-keepopen.service              systemd 服务（排在 nvlink-all 之后、GPU 服务之前）
tools/h2d_bench4.cu                              带宽基准：HBM / peer / host（kernel read + cudaMemcpyPeer）
tools/ats_bench.cu                               ATS 三档基准：pinned mapped / managed host-resident / HBM
tools/p2p_bench.cu                               peer copy 基准
tools/devtest.cu                                 设备/P2P 能力探测
LICENSE                                          MIT
```

---

## 环境要求

| 项目 | 配置 |
|---|---|
| 硬件 | IBM Power System AC922（8335‑GTW 水冷，2×POWER9 22 核 / 128 GiB RAM），6× V100‑SXM2‑16GB |
| 系统 | Ubuntu 22.04 ppc64le，内核 5.15（基线 5.15.0‑204.214 源码树） |
| 驱动 | NVIDIA 550.54.14（含本仓库驱动补丁），CUDA 12.4 |
| 固件 | OP910.70（skiboot 6.0.24，witherspoon）——应该不限于此版本，但仅在 OP910.70 上验证过 |
| 工具 | gcc 11/gmake（内核构建）、dkms、grub2（`grub-editenv`） |

> 驱动补丁以 **550.54.14** 的源码行号/上下文为准（`nv.c`、`nv-pci.c`、`nv-vtophys.c`）。其它版本需要按上下文手工对齐；535/525 的行号不同但逻辑等价（本仓库的修复流程只在 550.54.14 上完整验证）。

---

## 快速开始

```bash
# 0. 前置：把 NPU 内核加进 grub（一次性 next_entry 试探，失败自动回生产内核）
#    见 scripts/build-kernel.sh 与 docs/IMPLEMENTATION.md

# 1. 获取 5.15 内核源码（Ubuntu 5.15.0-204.214 基线），打 0001 / 0002，构建 NPU-ATS32K 内核（5.15.224-npu-ats32k，32 KB 内核栈）
scripts/build-kernel.sh /path/to/linux-source

# 2. 切到 NPU 内核（grub next_entry，一次性）
#    sudo grub-editenv /boot/grub/grubenv set next_entry='NPU-ATS32K 5.15.224-npu-ats32k'
#    sudo reboot

# 3. 为 NPU 内核编译打过补丁的 550 内核模块（0003–0006）
scripts/build-driver.sh /path/to/nvidia-550.54.14-source

# 4. 部署模块 + modprobe 参数
#    /etc/modprobe.d/99-npu-numa.conf:
#      options nvidia NVreg_EnableUserNUMAManagement=0
#      options nvidia NVreg_DmaRemapPeerMmio=0

# 5. 装 6 链路训练脚本 + keep-open 持有者（开机自动执行，或在开机后手动跑一次）
sudo install -m 755 scripts/ac922-nvlink-all.sh scripts/ac922-gpu-keepopen.sh /usr/local/bin/
sudo install -m 644 scripts/ac922-nvlink-all.service scripts/ac922-gpu-keepopen.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable ac922-nvlink-all.service ac922-gpu-keepopen.service

# 6. 验证
nvidia-smi nvlink -s -i 0      # Link 0–5 全部 25 GB/s
nvcc -o h2d_bench4 tools/h2d_bench4.cu && ./h2d_bench4 0 1
#   expect: kernel read of peer ~44 GB/s, cudaMemcpyPeer ~40 GB/s, kernel read of host ~44 GB/s
nvcc -o devtest tools/devtest.cu && ./devtest   # p2p_peers=2, canAccessPeer=1
```

> 建议先保留生产内核为默认，NPU 内核通过 `grub-editenv set next_entry` 一次性进入（启动一次后自动清空，崩溃/重启自动回生产内核）；验证稳定后可按 `docs/IMPLEMENTATION.md`「设为默认主内核」设为默认（本仓库实测已设为 `NPU-ATS32K 5.15.224-npu-ats32k`）。

---

## 关键结论

- **根因在 RM 的平台分支**：POWER9 上 RM 见到 IBMNPU 就只配 2 条 sysmem 链路、见不到则只配 4 条 peer 链路；链路训练本身没有失败（dmesg 无 Xid 74），内核/skiboot/驱动版本/注册表键均已排除。
- **6 条链路可以同时训**：`EnableUserNUMAManagement=1` 时 RM 按 6 条训练；训练后重载 `=0` 保持链路且 CUDA 可用。
- **让推理崩溃的环节在地址压缩**：`=0` 状态 `dma_dev->nvlink=FALSE` → 驱动不压缩 NVLink DMA 地址 → node8 内存（`0x8002…`）的 NVLink 访问被 NPU2 解成错误地址。强制 `nvlink=TRUE` 后完全正常，且 node0/node8 内存都能用（跨 NUMA）。
- **最终状态**：6 条链路 + host 44 GB/s + peer 44 GB/s + CUDA 12.4 + 稳定，达到 AC922 的设计互联水平。
- **空闲轮询会反复触发适配器初始化**：GPU 空闲时每次 `nvidia-smi` 都完整走 `nv_start_device`（`rm_init_adapter` + `nv_init_ibmnpu_devices`）。16 KB 内核栈会先在 `nv_open_q` 里栈溢出（`corrupted stack end detected inside scheduler`，`CONFIG_THREAD_SHIFT=15` / 32 KB 解决）；32 KB 之后剩余的崩溃来自偶发 `Failed to initialize NPU device … : -1` 之后的内存破坏（slub / `__kmalloc` / rwsem）。
- **最终解法是 keep-open 持有者**：常驻打开 `/dev/nvidiactl` + `/dev/nvidia0..5`，让驱动永远看不到最后一个 close（`usage_count` 不归零、`NV_FLAG_OPEN` 保持）→ 不再重跑 `nv_start_device`/`nv_stop_device`，ibmnpu 每 boot 只初始化一次；配 `patches/0006` 互斥锁；**不要用 `nvidia-smi -pm 1`**（持久化模式在 close 时保留 MSI-X → 失败清理踩 `free_msi_irqs` 的 `BUG_ON(irq_has_action)`）。实测 3 天 9 小时 0 崩溃 0 警告。

---

## 贡献者

- **DeepSeek‑V4.1‑Flash‑1214** —— 负责本次全部工作与实测：Ubuntu 5.15 内核的 NPU/NVLink 恢复与 ATS 移植、6 条链路训练流程、驱动 47‑bit 窗口与强制地址压缩补丁、全部带宽基准与稳定性验证、文档与仓库整理。

---

## 致谢与许可

- 内核：**Linux kernel**（GPLv2）；内核补丁基于 Ubuntu 5.15.0‑204.214 与 RHEL 4.18 的 powernv NPU/NVLink 代码。
- 驱动：**NVIDIA 550.54.14**；驱动补丁用于本地实验，本仓库不包含驱动本体。
- 本仓库与 NVIDIA、IBM、DeepSeek、Qwen 均无隶属关系。
- 补丁与文档按原样以 MIT 许可提供（见 [`LICENSE`](LICENSE)），不附带任何担保。
