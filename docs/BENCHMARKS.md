# 实测数据

测试机：IBM Power System AC922（8335‑GTW 水冷，2× POWER9 22 核，128 GiB RAM，6× Tesla V100‑SXM2‑16GB），
驱动 550.54.14，CUDA 12.4。除非特别说明，带宽用 `tools/h2d_bench4 0 1`（GPU0↔GPU1，H2D 测试取 512 MB 量级）测得。

---

## 1. 各阶段总览

| 路径 | 原装 Ubuntu 5.15（基线，无 NPU 支持） | 本项目 NPU 内核（2 链路，未打驱动补丁） | 本项目最终（NPU 内核 + 驱动补丁，6 链路） |
|---|---:|---:|---:|
| GPU0 active links | 0/2/3/4（4 条） | 1/5（2 条） | **0–5（6 条，全 25 GB/s）** |
| kernel read of host（mapped host） | 1.6 GB/s | 44.4 GB/s | **44.3 GB/s** |
| kernel read of peer（同组） | 48 GB/s（NV2） | 1.6 GB/s（PIX） | **44.4 GB/s** |
| `cudaMemcpyPeer` | — | 34.4 GB/s（6 链路无压缩补丁时） | **40.0 GB/s** |
| peer 经 host 暂存（cudaMemcpyPeer 回退） | — | 27.3 GB/s | — |
| H2D / D2H | 1.61 GB/s | 34.3 / 36.8 GB/s | 34.3 / 36.8 GB/s（未重测，沿前值） |
| `nvidia-smi topo -m` 同组 | NV2 | PIX | PIX（RM 拓扑表未更新，不影响实测） |
| `devtest` p2p_peers / canAccessPeer | — | — | **2 / 1（6 卡）** |
| 真实 6 卡 LLM 推理（prefill+decode） | 正常 | **首个请求即 checkstop** | **3 轮连续通过，0 崩 0 警告** |
| GPU 空闲 + 面板 2 s `nvidia-smi` 轮询 | — | — | **连续 3 天 9 小时稳定（32 KB 栈 + keep-open，见 §4.1–4.2）** |

> “NPU 内核 2 链路”列是 5.15.224‑npu / ‑ats 在只训到 1/5（`EnableUserNUMAManagement=0` 开机默认）时的读数。
> 修复前 6 链路（=1 训完 → =0 重载）也能测出 peer 44.4 / host 44.4，但任何落到 node8 内存的真实负载都会 checkstop（见 §4）。

---

## 2. 链路状态

### 修复后（npu‑ats32k + 补丁驱动 + 6 链路）

```
$ nvidia-smi nvlink -s -i 0
Link 0: 25 GB/s   Link 1: 25 GB/s   Link 2: 25 GB/s
Link 3: 25 GB/s   Link 4: 25 GB/s   Link 5: 25 GB/s
```

6 张卡均如此（`nvidia-smi nvlink -c -i <i>` 列出 6 条）。

### 修复前

| 内核 / 状态 | GPU0 active links |
|---|---|
| 生产 5.15.0‑203，默认 | 0/2/3/4（inactive：1/5） |
| NPU 内核，`=0`（默认） | 1/5（inactive：0/2/3/4） |
| NPU 内核，`=1`（训练时） | 0–5 全 25 GB/s（但 cuInit=3） |
| NPU 内核，`=1` 训完 → `=0` 重载 | 0–5 全 25 GB/s（链路保持；无压缩补丁时推理崩） |

活动链路号是板级映射：GPU0/1/3/4 → links 1,5；GPU2/5 → links 3,5（与设备树里 `ibm,npu-link-index` 编号不同）。

---

## 3. 带宽（h2d_bench4 / devtest）

`tools/h2d_bench4.cu` 的测试项：`HBM read (own)`、`kernel read of peer`、`cudaMemcpyPeer (with peer access on)`、`kernel read of host`。

### 3.1 原装 Ubuntu 5.15（基线，无 NPU 支持）

```
kernel read of host      1.6 GB/s        ← PCIe x2 Gen3（NVLink host 链路未训）
kernel read of peer     48.x GB/s        ← NV2，4 条 peer 链路
H2D (cudaMemcpyAsync)  1.61 GB/s
```

### 3.2 NPU 内核（修复前，2 链路）

```
kernel read of host      44.4 GB/s
H2D / D2H                34.3 / 36.8 GB/s（pinned）
kernel read of peer       1.6 GB/s       ← PIX；peer 不可用时 cudaMemcpyPeer 退化为 host 暂存
peer 经 host 暂存         27.3 GB/s
```

### 3.3 NPU 内核 + 补丁驱动 + 6 链路（修复后）

```
canAccessPeer = 1
HBM read (own)          878.9 GB/s
kernel read of peer      44.4 GB/s
cudaMemcpyPeer           40.0 GB/s
kernel read of host      44.3 GB/s
```

`devtest`：

```
device count = 6
  GPU0..5: Tesla V100-SXM2-16GB  sm_70  16144 MB  p2p_peers=2
  canAccessPeer = 1
```

---

## 4. 稳定性（真实 6 卡 LLM 推理负载）

负载：一个 6 卡全部占满（约 90 GB 显存）的 LLM 推理服务；请求为合成长 prompt + 生成长度 512/1024 token。
虽然目的不是测模型速度，但该负载会大量使用 host 内存（node0 与 node8 各半）并做 GPU↔host 拷贝，是地址压缩路径的真实压力测试。

| 状态 | 结果 |
|---|---|
| NPU 内核（6 链路，无压缩补丁） | 模型加载 OK（此时打 `unexpected DMA address compression (0x80020050a770000, 0x80008050a770000)`），**第一个推理请求 → 整机 checkstop 自复位**（多次复现：2 链路、6 链路、`-npu` 与 `-npu-ats` 内核均如此） |
| NPU 内核（2 链路，无压缩补丁） | 同样：加载 OK，第一个请求 → checkstop |
| **NPU 内核 + 补丁驱动 + 6 链路** | **3 轮 prefill（4.1K / 11K tokens）+ decode（512 / 1024 tokens）连续通过，0 崩溃，`dmesg` 0 警告（压缩警告消失）** |
| 生产内核 | 正常（基线） |

补充：修复前即使只是运行 `h2d_bench4`（6 链路无压缩补丁、node8 地址）也会在数秒内 checkstop——说明任何 GPU 访问 node8 的 NVLink DMA 都会触发，并非推理引擎特有。

### 4.1 GPU 空闲轮询（内核栈溢出修复验证）

| 状态 | 结果 |
|---|---|
| 16 KB 内核栈（`CONFIG_THREAD_SHIFT=14`，`5.15.224-npu-ats`），GPU 空闲、面板每 2 s 调 `nvidia-smi` | 停止 6 卡实例后约 15–25 s panic：`corrupted stack end detected inside scheduler`，栈在 `nv_open_q` 线程的 `rm_init_adapter`（pstore `dmesg-nvram-1`）；有实例占用 GPU 时（1h33m）不触发 |
| 32 KB 内核栈（`CONFIG_THREAD_SHIFT=15`，`5.15.224-npu-ats32k`） | 栈溢出消失（空闲 2 s 轮询 6 分钟无 panic）；但数小时后出现第二类崩溃（见 §4.2） |
| **32 KB 栈 + keep-open 持有者（最终）** | **连续 3 天 9 小时（2026-12-27 15:41 → 12-31 00:51），0 panic、0 警告、6 链路保持；面板 2 s 轮询下 `npu-diag` 增量为 0、`Failed to initialize NPU device` 0 次** |

> 原因：GPU 空闲时每次 `nvidia-smi` 都会触发 `nv_start_device()` → `rm_init_adapter` + `nv_init_ibmnpu_devices()`；16 KB 内核栈装不下降约 50 层 RM 调用链。有实例持有 GPU 时 `nvidia-smi` 不重新初始化。32 KB 栈之后，剩下的崩溃来自偶发 `Failed to initialize NPU device <brick> : -1` 后的内存破坏，最终由 keep-open 持有者消除（§4.2）。

### 4.2 第二类空闲轮询崩溃与 keep-open 持有者（2026-12-27）

- 32 KB 栈上线后，12-27 05:54–10:33 在 GPU 空闲 + 面板 2 s 轮询下又 panic **8 次**（间隔 3–81 分钟，全部 `panic=30` 自动重启回 `5.15.224-npu-ats32k`）。每次崩溃前都出现过 1–5 条 `nvidia-nvlink: Failed to initialize NPU device <brick> : -1`。
- pstore 现场（不同形态、同一族）：`nv_open_q` → `rm_init_adapter` → `__kmalloc` 野地址 `0xff3f…`；`kernel BUG at mm/slub.c:384`；`nvidia-smi` ioctl 路径 `osq_lock` rwsem 损坏。根因是每秒一次的 `nv_init_ibmnpu_devices()` / `nv_unregister_ibmnpu_devices()` 循环偶发失败后的清理破坏了内核内存。
- 12-27 11:39 试过 `nvidia-smi -pm 1`：`rm_init_adapter` 不再每轮都跑（`npu-diag` 停打），但 `nv_start_device()` 仍每次 open 调 `nv_init_ibmnpu_devices()`；15:29 一次 ibmnpu init 失败进入 `failed:` → `pci_disable_msix()` → `free_msi_irqs()` 的 `BUG_ON(irq_has_action())`（`drivers/pci/msi.c:369`）panic（持久化模式下 MSI-X 与 handler 不会在 close 时释放）。**结论：不要用 `-pm 1`。**
- **keep-open 持有者**（`scripts/ac922-gpu-keepopen.sh` + `ac922-gpu-keepopen.service`）：常驻打开 `/dev/nvidiactl` + `/dev/nvidia0..5`（7 个 fd），`usage_count` 不归零、`NV_FLAG_OPEN` 保持 → 其它 open/close 不再进入 `nv_start_device()`/`nv_stop_device()`，ibmnpu 每 boot 只初始化一次。`nvidia-persistenced` 只持有 `/sys/bus/pci/drivers/nvidia`，无效。
- 实测（15:41 起持有者生效）：`npu-diag` 增量 0（之前约 1 行/秒）、`Failed to initialize NPU device` 0、dmesg 警告 0；`devtest` 6 卡 `p2p_peers=2`、`h2d_bench4` peer 44.4 / memcpyPeer 35.8 / host 40.5 GB/s；连续运行 3 天 9 小时至 12-31 00:51，期间面板 2 s 轮询与 6 卡 prefill 测试照常运行。

---

## 5. 驱动版本对照（修复前，`EnableUserNUMAManagement=0`）

| 驱动 | 是否 6 条链路 | 备注 |
|---|---|---|
| 470.256.02 | **6 条** | 老 RM 没有"只训 sysmem"逻辑；但 470 不兼容 CUDA 12.4，仅作诊断 |
| 525.147.05 | 2 条（1/5） | |
| 535.216.03 | 2 条（1/5） | |
| 550.54.14 | 2 条（1/5） | 本仓库基线；`=1` 时 6 条 |

驱动源码对照：535 与 550 的 kernel 侧 POWER9 代码几乎逐字相同（`nv-ibmnpu.c` 8 行差、`nvlink_linux.c` 6 行、`ibmnpu_linux.c` 0 行）→ 差别在 RM 二进制。

---

## 6. 测试工具用法

```bash
# 带宽
nvcc -arch=sm_70 -o h2d_bench4 tools/h2d_bench4.cu
./h2d_bench4 0 1          # 参数：gpu_a gpu_b

# ATS 三档（pinned mapped / managed host-resident / HBM）
nvcc -arch=sm_70 -o ats_bench tools/ats_bench.cu && ./ats_bench

# peer copy
nvcc -arch=sm_70 -o p2p_bench tools/p2p_bench.cu && ./p2p_bench

# 设备/P2P 能力
nvcc -arch=sm_70 -o devtest tools/devtest.cu && ./devtest
```
