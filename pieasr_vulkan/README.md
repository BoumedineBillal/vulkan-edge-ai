# pieasr_vulkan

Author: Billal Boumedine - https://github.com/BoumedineBillal

The esp32-pie-asr engine (Kroko streaming Zipformer2, 2/4-bit weights, integer math) with its
2/4-bit products on a phone GPU through Vulkan. Same bits as the CPU (checked by `test_golden`).

## What runs where

| Step | Where | File |
|---|---|---|
| features, Hadamard, int8 inputs | CPU | `engine/src/kernels/linear_int.c` (phase 1) |
| integer tiles (the MACs) | **GPU** | `gpu/shaders/cq_tiles.comp`, `gpu/gpu_tiles.c` |
| plain int8 products (front-end convs, joiner), >= 1M MACs | **GPU** | same shader built with `-DDENSE` (`dense_tiles.spv`) |
| outputs, attention, small decoder products, search | CPU | engine (unchanged) |

The engine has two hooks: `pq_tiles_offload` (`engine/src/kernels/linear.h`) and `pq_dense_offload`
(`engine/src/kernels/dense_int8.h`). NULL = original CPU path.

## Build and run

```powershell
.\scripts\build_android.ps1      # -> ../build/pieasr_vulkan/bin
.\scripts\run_phone.ps1          # golden test on tests/data15 (3 clips, 15.8 s): GPU, then CPU
.\scripts\run_phone.ps1 -Data data -NoPush -Frac 0.3 -NoCpu   # full set (8 clips, 55 s), GPU share 0.3
```

Test sets: `tests/data15` (3 clips, 15.8 s, the default) and `tests/data` (8 clips, 55 s).

| Env | Effect |
|---|---|
| `PIEASR_GPU=0` | CPU only |
| `PIEASR_GPU_STATS=1` | print GPU calls / time |
| `PIEASR_GPU_FRAC=x` | share (0..1) of the output rows on the GPU; the CPU does the rest at the same time |
| `PIEASR_SPV=<file>` | other shader file |
| `VKC_SPIN=1` | spin on the GPU fence instead of sleeping (saves ~0.2 ms per call) |
| `PIEASR_DENSE_MIN=n` | dense products under n MACs stay on the CPU (default 1048576; 0 = all on the GPU) |
| `PIEASR_DENSE_SPV=<file>` | other dense shader file |
| `PIEASR_GPU_BENCH=1` | run the 1024x1024 tile bench, then exit (`.\scripts\bench_phone.ps1`) |

## Speed (Samsung A21s, Mali-G52 MP1, tests/data15 = 15.8 s audio)

| Run | Time |
|---|---|
| CPU only | 32.8 s |
| GPU, shader v3 | 23.4 s |
| GPU, shader v6 (no shared memory, 5-6 GMAC/s), `VKC_SPIN=1` | **15.0 - 15.4 s** (faster than real time) |
| same + dense products on the GPU | 15.6 - 16.0 s (dense on the CPU, back to back: 15.6 - 15.8 s) |

All tile MACs are on the GPU (GPU share 1.00). The dense products on the GPU give the same bits but no speed
gain yet: ~1.4 GMAC/s (1188 calls, 2.0 s for 2.8 GMAC), about the CPU's speed. Their matrices are small
(few rows), so only a few workgroups run per call. The attention products are still on the CPU.

Weights: `models/kroko-en-q24-v1.bin` (26.6 MB). Get it with `..\scripts\get_models.ps1`. It is the
2/4-bit Kroko model from my [esp32-pie-asr](https://github.com/BoumedineBillal/esp32-pie-asr) project
(Kroko by Banafo, CC-BY-SA 4.0). Test clips are from LibriSpeech dev-clean (CC-BY 4.0).
