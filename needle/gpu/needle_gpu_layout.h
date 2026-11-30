// needle_gpu_layout.h - where things live in the GPU buffers. Shared by needle_gpu.c and the shaders (GLSL).
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
//
// "act" buffer (float): activations of the current token, the time rings and the KV cache.
// Offsets are in floats. The KV cache goes last because its size depends on max_ctx.
#define A_ST    0        // 4 mHC lanes [4][768]
#define A_U     3072     // block input u = sum hpre[n] * lane[n]   [768]
#define A_X     3840     // block working value x (u + branches)     [768]
#define A_H     4608     // normed x (input of a branch)             [768]
#define A_A     5376     // attention branch output                  [768]
#define A_COEF  6144     // mHC coefficients: hpre[4] hpost[4] hres[16]  (32 reserved)
#define A_Q     6176     // q after conv + norm + rope               [576]
#define A_G     6752     // attention output gate (before sigmoid)   [768]
#define A_O     7520     // attention heads output (gated)           [768]
#define A_E     8288     // engram rows gathered                     [768]
#define A_EK    9056     // engram key                               [768]
#define A_XM    9824     // final normed hidden state                [768]
#define A_QKVR  10592    // raw q|k|v ring [20 layers][3 slots][800], slot = pos % 3
#define A_ENGR  58592    // raw engram value ring [5 sites][10 slots][768], slot = pos % 10
#define A_KC    96992    // k cache [20][max_ctx][96], then v cache [20][max_ctx][128]

// "par" buffer (int32), written by the CPU before each token
#define P_POS   0        // position of this token
#define P_TOK   1        // the token
#define P_EROW  2        // 6 engram table rows (table k * 18432 + slot), -1 = n-gram not complete
#define P_CTX   8        // max_ctx (KV cache size)
#define P_COS   16       // cos(pos * freq[i]) for the 24 RoPE frequencies (float bits)
#define P_SIN   40       // sin(pos * freq[i])
#define P_N     64       // ints in "par"
