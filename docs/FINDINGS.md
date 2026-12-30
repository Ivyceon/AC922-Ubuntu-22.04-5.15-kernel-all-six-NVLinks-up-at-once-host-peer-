# 机制排查：为什么是"二选一"，以及怎么做到"全都要"

本文记录在 AC922 + Ubuntu 5.15 上把 NVLink 的全 6 条链路（2 条 host + 4 条 peer）同时打开过程中查到的机制。
所有结论都经过同机实测与日志/寄存器/源码核对。

---

## 0. 现象

同一台 AC922，两种内核状态（原装内核 vs 本项目的 NPU 内核）：

| | 原装 Ubuntu 5.15（5.15.0‑203‑generic） | 本项目 NPU 内核（5.15.224‑npu / ‑npu‑ats） |
|---|---|---|
| GPU0 active links | 0/2/3/4（4 条 peer） | 1/5（2 条 host） |
| host 读 mapped host | 1.6 GB/s | 44.4 GB/s |
| peer 直连 | 48 GB/s（NV2） | 1.6 GB/s（PIX） |
| peer 经 host 暂存 | — | 27.3 GB/s |

看起来像"host NVLink 与 peer NVLink 只能二选一"。

---

## 1. 链路表选择在 RM 的平台分支（无训练失败）

- **链路表**：NPU 内核下 `nvidia-smi nvlink -c -i 0` 只列出 link 1 和 link 5（该卡仅有的两条 sysmem 链路）；
  `nvidia-smi nvlink -s -i 0 -l 0` 直接返回 `inActive`。
- **生产内核 dmesg**：没有任何 `Xid 74`（"failed to train link"）——peer 链路的另一组（1/5）连训练尝试都没有。
- **确定性**：停掉占用、`rmmod` 全部 nvidia 模块再 `modprobe`，结果与刚开机一模一样（仍是 1/5）。
- **驱动版本对照**：535.216.03、525.147.05 与 550.54.14 结果相同（都是 2 条 + PIX）；470.256.02 在 `=0` 下本来就能训 6 条
  （老 RM 没有"只训 sysmem"的逻辑）——但 470 不兼容 CUDA 12.4。
- **RM 注册表键**：`NVreg_RegistryDwords="RMNvLinkUsePeer=1"` 无变化；`RMNvLinkverboseControlMask=0xffffffff` 无输出。
- **内核 / skiboot 排除**：内核只提供 NPU PHB、设备树、ATSD；skiboot 只建设备树和 PHB，调用 OPAL 只写 XTS 表，
  两者都不训练 NVLink PHY。链路训练与链路表选择都在驱动二进制的 RM 库里。
- **设备树核对**（`/proc/device-tree` 是指向 `/sys/firmware/devicetree/base` 的符号链接，`find` 要跟符号链接）：
  - GPU 节点 `pciex@…/3d-controller@0` 有 `ibm,npu`（2 个 phandle → 2 个 NPU 模拟设备）；
  - 模拟设备有 `ibm,nvlink` → `xscom@…/npu@5011000/link@N`（`ibm,npu-link-index` 0..5）、`ibm,nvlink-speed`、`ibm,memory-region`；
  - GPU 节点的 `memory-region` 是 NPU 内存 aperture；`ibm,device-tgt-addr` 由 skiboot 的 Coral 压缩得到。

**结论**：RM 见到 IBMNPU 设备时把 GPU 的链路表设为 2 条 sysmem 链路，见不到时设为 4 条 peer 链路；从不合并。

---

## 2. 让 6 条链路同时训练：`EnableUserNUMAManagement=1` → 重载 `=0`

- 驱动参数 `NVreg_EnableUserNUMAManagement`（默认 1）在 NPU 孔径存在时，把显存 NUMA 节点标记为
  `NV_IOCTL_NUMA_STATUS_OFFLINE`，等用户态把它 online；libcuda 不做这一步 →
  `cuInit` 返回 3（initialization error），但 `nvidia-smi` 正常。
- 所以生产配置写死 `NVreg_EnableUserNUMAManagement=0`（CUDA 正常）。但 `=0` 下 RM 不把 GPU 内存 NUMA aperture
  交给 RM → 只训 2 条 → 也就是"二选一"的另一半。
- 实验：`=1` 时 RM 看到 aperture，**6 张卡的 6 条 link 全部训练**（`topo -m` 显示 NV2 + SYS）；
  此时 CUDA 不能用（同上 cuInit 问题）。
- **解法**：用 `=1` 只做链路训练（几秒），然后 `rmmod` + `modprobe` 回默认 `=0`。
  链路保持 trained（物理状态），CUDA 恢复正常：
  - 链路：`Link 0–5 全部 25 GB/s`；
  - `devtest`：6 卡，每卡 `p2p_peers=2`，`canAccessPeer=1`；
  - `nvidia-smi topo -m` 仍显示 PIX（RM 在 `=0` 重载后没把 peer 链路记进拓扑表），但 CUDA P2P 实际走 NVLink 速度。
- 源码验证：`nv_ats_supported=false` 不影响 6 条；保留 `numa_info.node_id`（即使 status=disabled）就给 6 条
  → 证实是 RM 通过 `nv_get_device_memory_config` 看到 GPU 内存 NUMA aperture 后按 6 条训练。

---

## 3. 崩溃根因：地址压缩未被启用

### 3.1 驱动里的逻辑

`nv-dma.c`：

```c
static void nv_dma_nvlink_addr_compress(dma_dev, va_array, page_count, contig)
{
    if (dma_dev->nvlink) {                 /* NVLink 链路已训练 → 压缩 */
        for (...) va_array[i] = nv_compress_nvlink_addr(va_array[i]);
        return;
    }
    /* NVLink 未启用 → 只检查 PCIe 与 NVLink DMA 映射等价（Bug 1920398） */
    for (...) {
        addr = nv_compress_nvlink_addr(va_array[i]);
        if (WARN_ONCE(va_array[i] != addr,
            "unexpected DMA address compression (0x%llx, 0x%llx)\n",
            va_array[i], addr)) break;
    }
}
```

`nv_compress_nvlink_addr()`（`nv-linux.h`，PPC64LE）：

```
addr47 =  addr & ((1<<43)-1)
       | (addr & (0x3<<45)) >> 2          // bits 45-46 -> 43-44
       | (addr & (0x3<<49)) >> 4          // bits 49-50 -> 45-46
       |  addr & ~((1<<56)-1);            // bits 56-63 保留
```

与 skiboot `npu2_dn_fixup_gmb()` 的 "Coral" 压缩（NPU2 workbook "P9->GPU RA Compression (Coral)"）逐位一致。

### 3.2 为什么"绑 node0 就全对、node8 就崩"

AC922 的物理内存分两个 NUMA 节点，物理地址天差地别：

```
/proc/iomem:
  0x0000000000000000 - 0x00000007ffffffff : System RAM   ← node0，物理 0–32 GB
  0x0000200000000000 - 0x00002007ffffffff : System RAM   ← node8，物理 32 TB–40 TB
```

GPU 透过 tce_bypass（`1<<59`）看到的是 `0x8000_0000_0000_0000 | 物理地址`：

| 地址 | 高 bits | 压缩结果 |
|---|---|---|
| node0 `0x8000_00xx_xxxx_xxxx` | bits 45–50 = 0 | 压缩后**不变** |
| node8 `0x8002_0050_a770_0000` | bit 45 = 1 | 压缩为 `0x8000_8050_a770_0000`（不同！） |

- `=0` 重载后 RM 不调用 `nv_dma_enable_nvlink()` → `dma_dev->nvlink = FALSE` → 驱动**不压缩**地址。
- node0 地址压缩后不变 → 直接把未压缩地址交给 GPU 也对（所以"绑 node0 的小测试"全部通过：pageable 64/256 MB 正确、8.5 GB/s）。
- node8 地址被 GPU 以**未压缩**形式发出 → NPU2 按 47‑bit 压缩格式解码得到错误地址 → 静默数据错 / NPU2 checkstop。
- 每次加载大模型（host 内存落到 node8）时 dmesg 都会出现：
  `unexpected DMA address compression (0x80020050a770000, 0x80008050a770000)`，
  之后第一个推理请求就把机器打挂（整机复位、journal 无 panic 行）。
  实测 21:50 / 22:08 / 22:20 / 22:35 四次崩溃，全部在"加载 OK、第一个请求"处，换 2 链路 / 6 链路 / 旧 NPU 内核都一样。

### 3.3 修复：强制 `dma_dev.nvlink = TRUE`

`nv-pci.c` 里 `nv_init_ibmnpu_info(nv);` 之后：

```c
/* NPU-DIAG: force NVLink DMA address compression when NPU present */
if (nvl->npu != NULL)
{
    nvl->dma_dev.nvlink = NV_TRUE;
    nv_printf(NV_DBG_ERRORS, "NVRM: npu-diag: forced dma_dev.nvlink=TRUE\n");
}
```

效果：

1. `nv_dma_nvlink_addr_compress` 走压缩分支 → 地址以 47‑bit 格式发给 GPU → NPU2 正确解压 → node8 内存可用了；
2. `nv.c:3746` 的 `if (nv && nvl->npu && !nvl->dma_dev.nvlink) { at->node_id = 0; }`（NVLink 未启用时只从 node0 分配）
   不再触发 → 驱动内部分配也可以用全部 128 GiB（跨 NUMA）；
3. 警告消失、推理稳定（见 `BENCHMARKS.md`）。

### 3.4 47‑bit 窗口补丁（必需）

RM 初始化早期只给 DMA 地址 `bits=36`（64 GiB），偶尔 40（1 TiB），12 秒后才改成 47。
NVLink 窗口基址在 `1<<59`，早期必然越界 → `RmInitAdapter failed`（曾出现 ×57）→ 6 卡全废。
`nv.c` 的 `nv_set_dma_address_size()` 补丁（`patches/0003`）在 `start_addr >= 1<<59 && bits < 47` 时把
`addressable_range.limit` 放宽到 47 bit：

```c
if ((start_addr >= (1ULL << 59)) && (phys_addr_bits < 47))
    nvl->dma_dev.addressable_range.limit = start_addr + ((1ULL << 47) - 1);
```

### 3.5 kernel‑side ATS（可选）

`patches/0002` 把 RHEL 4.18 的 `pnv_npu2_init_context / destroy_context / handle_fault` 与 ATSD 失效链移植回 5.15。
实测 44 GB/s 的 host 读**不依赖**这段代码（未打 0002 的纯 NPU 内核数字完全相同）——host NVLink 来自
"NPU PHB 存在 + 驱动 47‑bit 窗口 + 地址压缩"。保留 0002 是为了给需要 kernel ATS 的场景用。

---

## 4. 结论

| 层次 | 状态 |
|---|---|
| 内核（powernv NPU/NVLink 支持） | 需要 0001（+ 可选 0002） |
| 6 条链路训练 | `EnableUserNUMAManagement=1` 训 → `=0` 重载；脚本自动做 |
| 地址压缩 | `=0` 下必须驱动强制 `dma_dev.nvlink=TRUE`（0004），否则 node8 必崩 |
| 地址窗口 | 必须 47 bit（0003） |
| 结果 | 6 条链路 + host 44 GB/s + peer 44 GB/s + CUDA 12.4 + 稳定 |
