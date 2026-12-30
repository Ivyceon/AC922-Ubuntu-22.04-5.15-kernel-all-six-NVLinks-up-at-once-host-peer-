# AC922 + Ubuntu 22.04 (5.15 kernel): all six NVLinks up at once (host + peer)

**English** · [简体中文](README.zh-CN.md)

This repository documents how to bring up **all six NVLink links** at the same time on an **IBM Power System AC922** (2× POWER9, 128 GiB RAM, 6× Tesla V100‑SXM2‑16GB) running Ubuntu 22.04 with a 5.15 kernel: 2 GPU↔CPU sysmem links **and** 4 GPU↔GPU peer links — the patches, the process and the measurements.

This is the machine's design capability: each V100 has 6 NVLinks — 2 go to the CPU (NPU / NVLink to POWER9 memory), 4 to the two peer GPUs in the same socket. The 150 GB/s per‑GPU figure of the water‑cooled model (8335‑GTW/GTX) assumes all six are trained. On Ubuntu 5.15 this has to be restored by hand: the stock kernel ships without powernv NPU/NVLink support (host memory falls back to PCIe), and once the kernel support is back the driver still enables only one link group.

| Path | Stock Ubuntu 5.15 kernel | This work (NPU kernel + driver patches + 6 links) |
|---|---:|---:|
| GPU ↔ host memory (kernel read of mapped host) | 1.6 GB/s (PCIe) | **44.3 GB/s** |
| GPU ↔ GPU peer (kernel read of peer) | 48 GB/s (4 peer links) | **44.4 GB/s** |
| GPU ↔ GPU peer (`cudaMemcpyPeer`) | — | **40.0 GB/s** |
| Active links on GPU0 | 4 (0/2/3/4) | **6 (0–5, all 25 GB/s)** |
| CUDA 12.4 applications | OK | OK |
| Real 6‑GPU LLM inference workload | OK | **3 consecutive rounds, 0 warnings** |
| Idle GPU + 2 s `nvidia-smi` polling (multi-day run) | — | **3 days 9 h continuous, 0 crashes, 0 warnings** |

> The NPU kernels (`5.15.224-npu` / `5.15.224-npu-ats` / final `5.15.224-npu-ats32k`) are compiled as part of this work (built from `patches/0001` and `0002`, with the final kernel built using 32 KB kernel stacks — see solution items 4–5) and, together with the driver patches (`0003`, `0004`) and the 6-link training script, form the complete solution. Data for every stage (kernel only, 6 links without the driver patch, …) is in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md). Scope: NVLink only; no model-acceleration content.

---

## Problem and solution

The direct motivation came from running **DeepSeek‑V4.1‑Flash‑1214** on 6×V100‑16GB (96 GiB VRAM total): all 1214 experts weigh about 107.9 GiB and do not fit in 96 GiB VRAM, so **~50 GB of experts stay resident in host RAM** (measured split evenly across the two NUMA nodes: node0 30.42 GB / node8 29.81 GB) — high GPU↔host bandwidth and genuinely cross‑NUMA memory are hard requirements. Work on this started with DeepSeek 1017; after 1214 shipped, it took until now to finally solve it.

**Problem**: a GPU on AC922 has two paths to host memory — plain PCIe (1.6 GB/s, x2 Gen3) and NVLink links 1/5 through the NPU (44 GB/s). The stock Ubuntu 5.15 kernel has no powernv NPU/NVLink support (removed upstream in 5.8, so host memory can only go over PCIe). With `0001`/`0002` restoring the NPU kernel, NVIDIA's binary NVLink manager (RM) still **picks one group per platform** on POWER9: with an IBMNPU device present it configures only the 2 sysmem links, without it only the 4 peer links — host 44 GB/s and peer 48 GB/s cannot coexist. Driver versions 525/535/550 behave the same; RM registry keys (`RMNvLinkUsePeer`, …) do nothing; kernel and skiboot only build the device tree / NPU PHBs and never train links. Details: [`docs/FINDINGS.md`](docs/FINDINGS.md).

**Solution**:

1. **Kernel support**: Ubuntu 5.15 needs powernv NPU/NVLink support restored (removed upstream in 5.8) — [`patches/0001`](patches/0001-powerpc-restore-npu-nvlink-5.15.patch). An optional kernel‑side ATS context port is in [`patches/0002`](patches/0002-powerpc-npu-ats-context.patch); the 44 GB/s host path does **not** depend on it.

2. **Train all 6 links**: with `NVreg_EnableUserNUMAManagement=1` the driver hands the GPU memory NUMA aperture to RM, which trains all six links — but under `=1` `cuInit` fails (CUDA initialization error 3). So: **use `=1` only to train, then reload with default `=0`**; the links stay trained and CUDA works. Script: [`scripts/ac922-nvlink-all.sh`](scripts/ac922-nvlink-all.sh) + systemd unit.

3. **Root fix: force NVLink DMA address compression** (a one‑line driver patch, [`patches/0004`](patches/0004-nvidia-550-force-nvlink-addr-compression.patch)):
   - DMA addresses issued over NVLink must use the POWER9 47‑bit address compression (bit‑identical to skiboot's "Coral" compression).
   - After the `=0` reload RM does not call `nv_dma_enable_nvlink()`, so `dma_dev->nvlink` is FALSE → the driver **does not compress** addresses → the GPU sends uncompressed `0x8002…` (node8 memory at the 32 TB offset) → NPU2 decompresses to a wrong address → **silent data corruption / NPU2 checkstop (whole‑machine reset)**. node0 addresses (`0x8000_00…`) compress to themselves, which is why node0‑only tests "happened" to pass.
   - Patch: after `nv_init_ibmnpu_info()` in `nv-pci.c`, `if (nvl->npu) nvl->dma_dev.nvlink = NV_TRUE;`. Effect: compression is applied (the `unexpected DMA address compression` warning disappears), and the `nv.c` "allocate from node0 only while NVLink is not enabled" restriction is lifted → **node8 memory becomes usable (true cross‑NUMA)**.
   - [`patches/0003`](patches/0003-nvidia-550-nvlink-window-47bit.patch) is also required: widen the NVLink addressable window from RM's early 36/40 bit to 47 bit, otherwise `RmInitAdapter` fails on all GPUs.

4. **Stability: kernel stack 16 KB → 32 KB** (`CONFIG_THREAD_SHIFT=15`, a build setting, no patch needed): NVIDIA 550's `rm_init_adapter` has a very deep call chain on POWER9; whenever the GPUs are idle, every `nvidia-smi` runs it again, and the `nv_open_q` kernel thread overflows the 16 KB stack and panics (`corrupted stack end detected inside scheduler`) — probabilistically triggered by a 2 s polling panel. With 32 KB stacks (release `5.15.224-npu-ats32k`) the stack overflow is gone.

5. **Stability: no repeated adapter init while idle (keep-open holder)**: after the 32 KB stack fix a second failure mode remained — an idle GPU makes every 2 s `nvidia-smi` poll run `nv_start_device` → `nv_init_ibmnpu_devices` again; an occasional `Failed to initialize NPU device … : -1` leaves the cleanup path corrupting kernel memory (`mm/slub.c` BUG, `__kmalloc` wild pointer, rwsem corruption; with `nvidia-smi -pm 1` enabled it instead trips `BUG_ON(irq_has_action())` in `free_msi_irqs` and panics). Driver patch [`patches/0006`](patches/0006-nvidia-550-ibmnpu-init-lock.patch) adds a per-brick mutex around ibmnpu init/unregister. The final fix is to **never let the driver see a last close**: [`scripts/ac922-gpu-keepopen.sh`](scripts/ac922-gpu-keepopen.sh) plus a systemd unit hold `/dev/nvidiactl` and `/dev/nvidia0..5` open (7 fds) for the whole uptime, so the adapter is initialised once at boot and no poll or CUDA job open/close ever re-runs `rm_init_adapter` / `nv_init_ibmnpu_devices`. **Do not use legacy persistence mode (`nvidia-smi -pm 1`)**: it keeps MSI-X and its IRQ handlers across close, so the next failed open calls `pci_disable_msix()` → `free_msi_irqs()` → `BUG_ON(irq_has_action())` → panic. Measured: once active, 3 days 9 hours continuous uptime (2026-12-27 15:41 → 12-31 00:51), 0 crashes, 0 `Failed to initialize NPU device`, 0 dmesg warnings, with 2 s polling and 6-GPU prefill tests running.

---

## Highlights

- **All 6 NVLinks up**: Link 0–5 on every GPU at 25 GB/s (host links 1/5 + peer links 0/2/3/4); `nvidia-smi nvlink -s` shows all six, matching the 150 GB/s/GPU design spec of the water‑cooled AC922.
- **Three bandwidth paths usable at once**: kernel read of mapped host **44.3 GB/s** (1.6 on the stock kernel), kernel read of peer **44.4 GB/s**, `cudaMemcpyPeer` **40.0 GB/s**; `devtest` reports 6 GPUs with `p2p_peers=2`, `canAccessPeer=1`.
- **Ubuntu 5.15 kernel support** (`patches/0001`, `0002`): restores powernv NPU/NVLink support (8 files: OPAL calls, NPU device‑tree properties, NPU PE association, …) and optionally ports RHEL 4.18's kernel‑side ATS context (3 files: `pnv_npu2_init_context/destroy_context/handle_fault`, ATSD invalidation, mmu_notifier).
- **6‑link training flow** (`scripts/ac922-nvlink-all.sh` + systemd): `EnableUserNUMAManagement=1` has RM train all six links, then a reload with the default `=0` keeps them trained with CUDA working; runs automatically at boot (before GPU services).
- **32 KB kernel stacks** (`CONFIG_THREAD_SHIFT=15`): fixes occasional panics from NVIDIA 550 `rm_init_adapter` overflowing the 16 KB stack (triggered by `nvidia-smi` on idle GPUs). 32 KB fixes the stack overflow; the remaining per-poll init/cleanup risk is eliminated by the keep-open holder below.
- **Keep-open holder** (`scripts/ac922-gpu-keepopen.sh` + systemd): keeps `/dev/nvidiactl` + `/dev/nvidia0..5` open continuously, eliminating the per-second `nv_start_device`/`nv_init_ibmnpu_devices` cycle on idle polling (`npu-diag` log drops from ~1 line/s to 0); 3 days 9 hours with 0 crashes and 0 warnings. Also includes `patches/0006` (per-brick ibmnpu init/unregister mutex).
- **Address‑compression root fix** (`patches/0004`, one line): forcing `dma_dev.nvlink = NV_TRUE` enables the 47‑bit NVLink address compression (the `unexpected DMA address compression` warning disappears) and lifts the node0‑only allocation restriction → **node8 memory usable (cross‑NUMA)**, eliminating the checkstop on the first request.
- **47‑bit NVLink window** (`patches/0003`): RM's early 36/40‑bit window widened to 47 bit so `RmInitAdapter` succeeds on all GPUs.
- **Stability verified**: a real 6‑GPU LLM workload (prefill 4.1K/11K tokens + decode 512/1024) checkstopped on the first request before the compression patch; after it, 3 consecutive rounds pass with 0 crashes and 0 dmesg warnings; with the keep-open holder added, 3+ days continuous uptime with 0 crashes.
- **Benchmark tools included**: `h2d_bench4` (HBM / peer / host bandwidth + `cudaMemcpyPeer`), `ats_bench` (pinned mapped / managed host‑resident / HBM), `p2p_bench`, `devtest` (device / P2P capability probe).

---

## Measured (excerpt)

Water‑cooled AC922 (8335‑GTW), driver 550.54.14, CUDA 12.4, `h2d_bench4` (GPU0↔GPU1):

| Item | Intermediate: NPU kernel + 6 links, no compression patch | Final: + compression patch |
|---|---:|---:|
| `nvidia-smi nvlink -s -i 0` | 2 or 6 links (unstable) | **Link 0–5 all 25 GB/s** |
| kernel read of peer | 1.6 / 44.4 (crashes under real load) | **44.4 GB/s** |
| cudaMemcpyPeer | 27.2–34.4 | **40.0 GB/s** |
| kernel read of host | 44.4 | **44.3 GB/s** |
| H2D / D2H (pinned copy) | 34.3 / 36.8 | 34.3 / 36.8 |
| P2P (`devtest`) | — | 6 GPUs, `p2p_peers=2`, `canAccessPeer=1` |
| Real 6‑GPU LLM inference (prefill 4.1K/11K tokens + decode 512/1024) | first request → machine reset | **3 rounds passed, 0 crashes, 0 dmesg warnings** |

Full tables (stock kernel baseline, all intermediate stages) are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

---

## Repository layout

```
README.md                                        this file
README.zh-CN.md                                  Chinese version
docs/FINDINGS.md                                 investigation: the "either/or" behaviour, 6‑link training, compression root cause
docs/IMPLEMENTATION.md                           build/deploy steps, patch locations, rollback
docs/BENCHMARKS.md                               full measurement tables
docs/NOTES.md                                    caveats, pitfalls, known limits
docs/bench_nvlink_2026-12-25.json                measurements (machine-readable)
patches/README.md                                patch index, baselines, how to apply
patches/0001-powerpc-restore-npu-nvlink-5.15.patch   restore powernv NPU/NVLink for 5.15
patches/0002-powerpc-npu-ats-context.patch           kernel-side ATS context port (optional)
patches/0003-nvidia-550-nvlink-window-47bit.patch    driver: 47‑bit NVLink window (required)
patches/0004-nvidia-550-force-nvlink-addr-compression.patch driver: force dma_dev.nvlink=TRUE (root fix)
patches/0005-nvidia-550-rcu-stub-5.15.patch          driver: rcu stub for building on 5.15 ppc64le
patches/0006-nvidia-550-ibmnpu-init-lock.patch    driver: per-brick mutex around ibmnpu init/unregister (stability)
scripts/build-kernel.sh                          build the NPU-ATS32K kernel (32 KB kernel stacks, bare ELF vmlinux for powernv)
scripts/build-driver.sh                          build the patched NVIDIA 550 modules for the NPU kernel
scripts/ac922-nvlink-all.sh                      train 6 links then reload =0 (CUDA stays usable)
scripts/ac922-nvlink-all.service                 systemd unit (runs at boot before GPU services)
scripts/ac922-gpu-keepopen.sh                    hold /dev/nvidiactl + /dev/nvidia0..5 open (no per-poll re-init)
scripts/ac922-gpu-keepopen.service               systemd unit (after nvlink-all, before GPU services)
tools/h2d_bench4.cu                              bandwidth bench: HBM / peer / host (kernel read + memcpyPeer)
tools/ats_bench.cu                               ATS bench: pinned mapped / managed host-resident / HBM
tools/p2p_bench.cu                               peer copy bench
tools/devtest.cu                                 device / P2P capability probe
LICENSE                                          MIT
```

---

## Requirements

| Item | Configuration used |
|---|---|
| Hardware | IBM Power System AC922 (8335‑GTW water‑cooled, 2× POWER9 22 cores / 128 GiB RAM), 6× V100‑SXM2‑16GB |
| OS | Ubuntu 22.04 ppc64le, kernel 5.15 (baseline source tree 5.15.0‑204.214) |
| Driver | NVIDIA 550.54.14 (with the patches in this repo), CUDA 12.4 |
| Firmware | OP910.70 (skiboot 6.0.24, witherspoon) — probably not exclusive, verified only on this |
| Tools | gcc 11 / make, dkms, grub2 (`grub-editenv`) |

> The driver patches are anchored to **550.54.14** source (`nv.c`, `nv-pci.c`, `nv-vtophys.c`). Other versions need manual context alignment; 535/525 should be logically equivalent but the whole flow here was verified on 550.54.14 only.

---

## Quick start

```bash
# 0. Add a one-shot grub entry for the NPU kernel (next_entry; falls back to the production kernel on failure)
#    see scripts/build-kernel.sh and docs/IMPLEMENTATION.md

# 1. Get the Ubuntu 5.15.0-204.214 source tree, apply 0001 / 0002, build the NPU-ATS32K kernel (5.15.224-npu-ats32k, 32 KB stack)
scripts/build-kernel.sh /path/to/linux-source

# 2. Boot it once: sudo grub-editenv /boot/grub/grubenv set next_entry='NPU-ATS32K 5.15.224-npu-ats32k' && sudo reboot

# 3. Build the patched 550 modules for the NPU kernel (0003–0006)
scripts/build-driver.sh /path/to/nvidia-550.54.14-source

# 4. Deploy the modules + modprobe params
#    /etc/modprobe.d/99-npu-numa.conf:
#      options nvidia NVreg_EnableUserNUMAManagement=0
#      options nvidia NVreg_DmaRemapPeerMmio=0

# 5. Install the 6-link training script + keep-open holder (runs at boot, or manually after boot)
sudo install -m 755 scripts/ac922-nvlink-all.sh scripts/ac922-gpu-keepopen.sh /usr/local/bin/
sudo install -m 644 scripts/ac922-nvlink-all.service scripts/ac922-gpu-keepopen.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable ac922-nvlink-all.service ac922-gpu-keepopen.service

# 6. Verify
nvidia-smi nvlink -s -i 0      # Link 0–5 all 25 GB/s
nvcc -o h2d_bench4 tools/h2d_bench4.cu && ./h2d_bench4 0 1
#   expect: kernel read of peer ~44 GB/s, cudaMemcpyPeer ~40 GB/s, kernel read of host ~44 GB/s
nvcc -o devtest tools/devtest.cu && ./devtest   # p2p_peers=2, canAccessPeer=1
```

> Keep the production kernel as default first; enter the NPU kernel through a one‑shot `grub-editenv set next_entry` (grub clears it after the first boot, so any crash/reboot falls back to the production kernel). After validation it can be made the default as described in `docs/IMPLEMENTATION.md` (in this project the default is now `NPU-ATS32K 5.15.224-npu-ats32k`).

---

## Key findings

- **The root cause sits in RM's platform branch**: on POWER9 RM configures 2 sysmem links when an IBMNPU device is present and 4 peer links otherwise; link training itself never fails (no Xid 74 in dmesg), and kernel / skiboot / driver version / registry keys have all been ruled out.
- **All 6 links can be trained together**: `EnableUserNUMAManagement=1` makes RM train all six; reloading `=0` keeps the links trained and CUDA usable.
- **The crash came from address compression**: with `dma_dev->nvlink=FALSE` the driver does not compress NVLink DMA addresses, so node8 memory (`0x8002…`) is mis‑decoded by NPU2. Forcing `nvlink=TRUE` fixes it completely and makes both node0 and node8 memory usable (cross‑NUMA).
- **Final state**: 6 links + host 44 GB/s + peer 44 GB/s + CUDA 12.4 + stable — the interconnect level the machine was designed for; multi-day run with 0 crashes.
- **Idle polling re-runs adapter init**: every `nvidia-smi` on an idle GPU runs `nv_start_device` (`rm_init_adapter` + `nv_init_ibmnpu_devices`). On a 16 KB kernel stack the first failure is a stack overflow in `nv_open_q` (`corrupted stack end detected inside scheduler`; fixed by `CONFIG_THREAD_SHIFT=15`, 32 KB). After 32 KB the remaining crashes come from an occasional `Failed to initialize NPU device … : -1` followed by kernel memory corruption (slub / `__kmalloc` / rwsem).
- **Final fix is the keep-open holder**: holding `/dev/nvidiactl` + `/dev/nvidia0..5` open (so `usage_count` never reaches 0 / `NV_FLAG_OPEN` stays set) stops `nv_start_device`/`nv_stop_device` from ever re-running; ibmnpu is initialised once per boot. Plus the `patches/0006` mutex. **Do not use `nvidia-smi -pm 1`**: it keeps MSI-X across close and the next failed open trips `BUG_ON(irq_has_action())` in `free_msi_irqs`. Measured: 3 days 9 hours, 0 crashes, 0 warnings.

---

## Contributor

- **DeepSeek‑V4.1‑Flash‑1214** — all work and measurements in this project: restoring NPU/NVLink support and porting ATS in the Ubuntu 5.15 kernel, the 6‑link training flow, the driver 47‑bit window and forced address‑compression patches, all bandwidth benchmarks and stability validation, documentation and repository preparation.

---

## Acknowledgements & license

- Kernel: **Linux kernel** (GPLv2); the kernel patches build on the powernv NPU/NVLink code of Ubuntu 5.15.0‑204.214 and RHEL 4.18.
- Driver: **NVIDIA 550.54.14**; the driver patches are for local experiments, the driver itself is not included here.
- This repository is not affiliated with or endorsed by NVIDIA, IBM, DeepSeek or Qwen.
- Provided as‑is under MIT (see [`LICENSE`](LICENSE)) for the patches and documentation, without warranty.
