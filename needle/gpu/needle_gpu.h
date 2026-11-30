// needle_gpu.h - Needle 3 forward pass on a Vulkan GPU (one token per submit, same math as forward.c).
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
//
//   nd_gpu *g = nd_gpu_new(m, 1024, "dir/with/spv");   // uploads the weights, records the command buffer once
//   const float *logits = nd_gpu_step(g, token);       // feed one token, next-token logits [8192]
//
// The whole step (embed, 20 layers, head) is ONE command buffer recorded at init. What changes per token
// (position, token, engram rows, RoPE cos/sin) goes into a small "par" buffer before each submit.
#pragma once
#include "needle.h"

typedef struct nd_gpu nd_gpu;

nd_gpu *nd_gpu_new(const nd_model *m, int max_ctx, const char *spv_dir);   // NULL on error
void nd_gpu_free(nd_gpu *g);
void nd_gpu_reset(nd_gpu *g);                         // back to position 0 (new prompt)
int nd_gpu_pos(const nd_gpu *g);                      // tokens fed so far
const float *nd_gpu_step(nd_gpu *g, int token);       // NULL when the context is full
const char *nd_gpu_name(const nd_gpu *g);             // GPU name
// prefix cache: same idea as nd_snap_save / nd_snap_load on the CPU (uses the same nd_snap struct)
void nd_gpu_snap_save(nd_gpu *g, nd_snap *sn);
void nd_gpu_snap_load(nd_gpu *g, const nd_snap *sn);
