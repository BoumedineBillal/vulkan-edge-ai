// common.glsl - buffers seen by every Needle 3 shader (same 6 bindings everywhere, offsets come in push constants).
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
#include "needle_gpu_layout.h"

layout(std430, binding = 0) readonly buffer WQ { uint wq[]; };     // int8 weights, 4 per uint (+ int32 perms)
layout(std430, binding = 1) readonly buffer WF { float wf[]; };    // float weights: scales, norms, taps, ...
layout(std430, binding = 2) buffer ACT { float act[]; };           // activations, rings, KV cache
layout(std430, binding = 3) buffer LOG { float logits[]; };        // next-token logits [8192] (CPU reads them)
layout(std430, binding = 4) readonly buffer ET { uint et[]; };     // engram tables, int8, 4 per uint
layout(std430, binding = 5) readonly buffer PAR { int par[]; };    // per-token values (pos, engram rows, rope)

// byte k (0..3) of a packed word, as a signed int8
int q8(uint w, int k) { return bitfieldExtract(int(w), 8 * k, 8); }

float sigm(float x) { return 1.0 / (1.0 + exp(-x)); }
