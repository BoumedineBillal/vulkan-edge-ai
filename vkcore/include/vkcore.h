// vkcore: a tiny Vulkan compute helper, shared by every project of this repo (pieasr_vulkan, needle, ...).
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
//
// What it does (and nothing more):
//   1. open the GPU            vkc_init / vkc_free
//   2. make buffers            vkc_buffer       (host-visible + coherent, mapped forever: CPU and GPU share it)
//   3. load a shader           vkc_pipeline     (SPIR-V file -> compute pipeline)
//   4. bind buffers            vkc_set          (one descriptor set = the list of buffers of one dispatch)
//   5. run it                  vkc_run          (record, submit, wait)
//                              vkc_submit + vkc_wait   (same, split: the CPU works while the GPU runs)
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

// one GPU buffer, also seen by the CPU at `map`
typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    size_t size;
    void *map;            // CPU pointer (persistent mapping)
    int coherent;         // 1: CPU and GPU see each other's writes; 0: use vkc_flush / vkc_invalidate
} vkc_buf_t;

// one compute shader ready to run
typedef struct {
    VkShaderModule module;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout layout;
    VkPipeline pipe;
    int nbind;            // number of storage buffers (bindings 0..nbind-1)
    uint32_t push_size;   // bytes of push constants
} vkc_pipe_t;

// the GPU and what every dispatch needs
typedef struct {
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;              // queue family with compute
    VkCommandPool pool;
    VkCommandBuffer cmd;        // reused for every vkc_run
    VkFence fence;
    VkDescriptorPool dpool;
    VkPhysicalDeviceMemoryProperties memp;
    char name[256];             // GPU name
    VkDeviceSize atom;          // nonCoherentAtomSize (flush / invalidate ranges are multiples of it)
    int spin;                   // 1: vkc_wait spins on the fence instead of sleeping (VKC_SPIN=1)
} vkc_t;

int  vkc_init(vkc_t *v);                                  // 0 = ok
void vkc_free(vkc_t *v);
int  vkc_buffer(vkc_t *v, size_t size, vkc_buf_t *b);     // 0 = ok
int  vkc_buffer_readback(vkc_t *v, size_t size, vkc_buf_t *b);   // same, for buffers the CPU reads (cached)
int  vkc_buffer_kind(vkc_t *v, size_t size, int cpu_reads, vkc_buf_t *b);
void vkc_buffer_free(vkc_t *v, vkc_buf_t *b);
// cached non-coherent memory: flush after CPU writes (before submit), invalidate after the GPU wrote (after wait)
void vkc_flush(vkc_t *v, const vkc_buf_t *b, size_t n);
void vkc_invalidate(vkc_t *v, const vkc_buf_t *b, size_t n);
int  vkc_pipeline(vkc_t *v, const char *spv_path, int nbind, uint32_t push_size, vkc_pipe_t *p);
VkDescriptorSet vkc_set(vkc_t *v, const vkc_pipe_t *p, const vkc_buf_t *const *bufs);   // bufs[nbind]
// run gx * gy * gz workgroups without waiting (CPU free meanwhile) / wait for it. One job in flight.
int  vkc_submit(vkc_t *v, const vkc_pipe_t *p, VkDescriptorSet set, const void *push, uint32_t gx, uint32_t gy,
                uint32_t gz);
int  vkc_wait(vkc_t *v);
// both: run and wait until done
int  vkc_run(vkc_t *v, const vkc_pipe_t *p, VkDescriptorSet set, const void *push, uint32_t gx, uint32_t gy,
             uint32_t gz);

// ---------------------------------------------------------------- 6. many dispatches in one command buffer
// For a whole network step: record once (or every time), submit, wait. Each dispatch is followed by a
// compute -> compute memory barrier, so a dispatch sees what the previous ones wrote.
//   VkCommandBuffer c = vkc_cmd_new(v);
//   vkc_rec_begin(v, c);  vkc_rec(v, c, p, set, &push, gx, 1, 1); ...  vkc_rec_end(v, c);
//   vkc_submit_cmd(v, c); vkc_wait(v);          // as many times as wanted (the buffer is not one-time)
VkCommandBuffer vkc_cmd_new(vkc_t *v);
int  vkc_rec_begin(vkc_t *v, VkCommandBuffer c);
void vkc_rec(vkc_t *v, VkCommandBuffer c, const vkc_pipe_t *p, VkDescriptorSet set, const void *push, uint32_t gx,
             uint32_t gy, uint32_t gz);
int  vkc_rec_end(vkc_t *v, VkCommandBuffer c);       // adds the shader -> host barrier
int  vkc_submit_cmd(vkc_t *v, VkCommandBuffer c);    // then vkc_wait(v)
