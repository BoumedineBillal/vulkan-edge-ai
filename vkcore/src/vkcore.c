// vkcore: a tiny Vulkan compute helper (see vkcore.h).
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
#include "vkcore.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x)                                                              \
    do {                                                                      \
        VkResult r_ = (x);                                                    \
        if (r_ != VK_SUCCESS) {                                               \
            fprintf(stderr, "vkcore: %s failed (%d) at line %d\n", #x, r_, __LINE__); \
            return -1;                                                        \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------- 1. open the GPU
int vkc_init(vkc_t *v)
{
    memset(v, 0, sizeof *v);
    const char *sp = getenv("VKC_SPIN");          // 1 = spin in vkc_wait (lower latency per job)
    v->spin = sp && sp[0] == '1';

    // instance: the connection to the Vulkan driver (1.1 = what the Mali-G52 has)
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_1 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    CHECK(vkCreateInstance(&ici, NULL, &v->inst));

    // physical device: take the first GPU
    uint32_t n = 1;
    VkResult r = vkEnumeratePhysicalDevices(v->inst, &n, &v->phys);
    if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || n == 0) {
        fprintf(stderr, "vkcore: no GPU\n");
        return -1;
    }
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(v->phys, &pr);
    snprintf(v->name, sizeof v->name, "%s", pr.deviceName);
    vkGetPhysicalDeviceMemoryProperties(v->phys, &v->memp);
    v->atom = pr.limits.nonCoherentAtomSize;      // flush / invalidate granularity
    if (getenv("VKC_VERBOSE")) {   // what the driver offers (to pick shader features)
        fprintf(stderr, "vkcore: %s, API %u.%u, driver %08x, subgroup?, max shared %u B, max wg %u\n", pr.deviceName,
                VK_VERSION_MAJOR(pr.apiVersion), VK_VERSION_MINOR(pr.apiVersion), pr.driverVersion,
                pr.limits.maxComputeSharedMemorySize, pr.limits.maxComputeWorkGroupInvocations);
        VkExtensionProperties ex[256];
        uint32_t ne = 256;
        vkEnumerateDeviceExtensionProperties(v->phys, NULL, &ne, ex);
        for (uint32_t i = 0; i < ne; i++) {
            fprintf(stderr, "vkcore: ext %s\n", ex[i].extensionName);
        }
        for (uint32_t i = 0; i < v->memp.memoryTypeCount; i++) {
            fprintf(stderr, "vkcore: memory type %u flags %x\n", i, v->memp.memoryTypes[i].propertyFlags);
        }
    }

    // queue family: the first one that can run compute
    VkQueueFamilyProperties qf[16];
    uint32_t nq = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(v->phys, &nq, qf);
    v->qfam = UINT32_MAX;
    for (uint32_t i = 0; i < nq; i++) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            v->qfam = i;
            break;
        }
    }
    if (v->qfam == UINT32_MAX) {
        fprintf(stderr, "vkcore: no compute queue\n");
        return -1;
    }

    // logical device + its queue
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                    .queueFamilyIndex = v->qfam, .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1,
                               .pQueueCreateInfos = &qci };
    CHECK(vkCreateDevice(v->phys, &dci, NULL, &v->dev));
    vkGetDeviceQueue(v->dev, v->qfam, 0, &v->queue);

    // one command buffer (re-recorded per run) and one fence (to wait for the GPU)
    VkCommandPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                    .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                    .queueFamilyIndex = v->qfam };
    CHECK(vkCreateCommandPool(v->dev, &pci, NULL, &v->pool));
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                        .commandPool = v->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                        .commandBufferCount = 1 };
    CHECK(vkAllocateCommandBuffers(v->dev, &cai, &v->cmd));
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    CHECK(vkCreateFence(v->dev, &fci, NULL, &v->fence));

    // descriptor pool: room for many sets (one per weight matrix)
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8192 };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1024,
                                       .poolSizeCount = 1, .pPoolSizes = &ps };
    CHECK(vkCreateDescriptorPool(v->dev, &dpi, NULL, &v->dpool));
    return 0;
}

void vkc_free(vkc_t *v)
{
    if (!v->dev) {
        return;
    }
    vkDeviceWaitIdle(v->dev);
    vkDestroyDescriptorPool(v->dev, v->dpool, NULL);
    vkDestroyFence(v->dev, v->fence, NULL);
    vkDestroyCommandPool(v->dev, v->pool, NULL);
    vkDestroyDevice(v->dev, NULL);
    vkDestroyInstance(v->inst, NULL);
    memset(v, 0, sizeof *v);
}

// ---------------------------------------------------------------- 2. buffers
// the first memory type with all the wanted flags
static int find_mem(const vkc_t *v, uint32_t bits, VkMemoryPropertyFlags want)
{
    for (uint32_t i = 0; i < v->memp.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && (v->memp.memoryTypes[i].propertyFlags & want) == want) {
            return (int)i;
        }
    }
    return -1;
}

// a buffer the CPU only writes (inputs, weights): uncached first (write-combined, the GPU reads it fast)
int vkc_buffer(vkc_t *v, size_t size, vkc_buf_t *b)
{
    return vkc_buffer_kind(v, size, 0, b);
}

// a buffer the CPU reads back (GPU results): cached first (uncached CPU reads are ~10x slower)
int vkc_buffer_readback(vkc_t *v, size_t size, vkc_buf_t *b)
{
    return vkc_buffer_kind(v, size, 1, b);
}

int vkc_buffer_kind(vkc_t *v, size_t size, int cpu_reads, vkc_buf_t *b)
{
    memset(b, 0, sizeof *b);
    b->size = size ? size : 4;
    VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = b->size,
                               .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    CHECK(vkCreateBuffer(v->dev, &bci, NULL, &b->buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(v->dev, b->buf, &req);
    // phone GPU: RAM is shared, so host-visible memory costs nothing extra and needs no copies.
    // CPU reads it back: CACHED matters a lot (uncached CPU reads are ~10x slower; the output stage reads y32).
    //   order: cached + coherent, cached (vkc_flush / vkc_invalidate do the cache work), coherent (uncached).
    // CPU only writes it: uncached + coherent first (no cache work, and the GPU does not go through CPU caches).
    const VkMemoryPropertyFlags VIS = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, COH = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                CAC = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    int mt = -1;
    if (cpu_reads) {
        mt = find_mem(v, req.memoryTypeBits, VIS | COH | CAC);
        if (mt < 0) {
            mt = find_mem(v, req.memoryTypeBits, VIS | CAC);
        }
    } else {
        for (uint32_t i = 0; i < v->memp.memoryTypeCount && mt < 0; i++) {   // visible + coherent, NOT cached
            const VkMemoryPropertyFlags f = v->memp.memoryTypes[i].propertyFlags;
            if ((req.memoryTypeBits & (1u << i)) && (f & (VIS | COH)) == (VIS | COH) && !(f & CAC)) {
                mt = (int)i;
            }
        }
    }
    if (mt < 0) {
        mt = find_mem(v, req.memoryTypeBits, VIS | COH);
    }
    if (mt < 0) {
        mt = find_mem(v, req.memoryTypeBits, VIS | CAC);
    }
    if (mt < 0) {
        fprintf(stderr, "vkcore: no host-visible memory\n");
        return -1;
    }
    const VkMemoryPropertyFlags fl = v->memp.memoryTypes[mt].propertyFlags;
    b->coherent = (fl & COH) != 0;                 // 0: the CPU cache must be flushed / invalidated by hand
    if (getenv("VKC_VERBOSE")) {
        fprintf(stderr, "vkcore: buffer %zu B, memory type %d (%s%s)\n", b->size, mt, fl & CAC ? "cached " : "",
                b->coherent ? "coherent" : "non-coherent");
    }
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size,
                                 .memoryTypeIndex = (uint32_t)mt };
    CHECK(vkAllocateMemory(v->dev, &mai, NULL, &b->mem));
    CHECK(vkBindBufferMemory(v->dev, b->buf, b->mem, 0));
    CHECK(vkMapMemory(v->dev, b->mem, 0, VK_WHOLE_SIZE, 0, &b->map));
    return 0;
}

// CPU wrote [0, n) -> push it out of the CPU cache before the GPU reads it (no-op on coherent memory)
// bytes [0, n) rounded up to the non-coherent atom (the driver's rule); the whole buffer if that goes past it
static VkDeviceSize range_size(const vkc_t *v, const vkc_buf_t *b, size_t n)
{
    const VkDeviceSize a = v->atom ? v->atom : 64, r = (n + a - 1) / a * a;
    return r >= b->size ? VK_WHOLE_SIZE : r;
}

void vkc_flush(vkc_t *v, const vkc_buf_t *b, size_t n)
{
    if (b->coherent || !n) {
        return;
    }
    // only the bytes used (rounded up to nonCoherentAtomSize): cache maintenance costs time per cache line,
    // VK_WHOLE_SIZE on a 2 MB buffer for every call was ~ms each
    const VkMappedMemoryRange r = { .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = b->mem, .offset = 0,
                                    .size = range_size(v, b, n) };
    vkFlushMappedMemoryRanges(v->dev, 1, &r);
}

// GPU wrote it -> drop stale CPU cache lines before the CPU reads (no-op on coherent memory)
void vkc_invalidate(vkc_t *v, const vkc_buf_t *b, size_t n)
{
    if (b->coherent || !n) {
        return;
    }
    const VkMappedMemoryRange r = { .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = b->mem, .offset = 0,
                                    .size = range_size(v, b, n) };   // only the bytes the GPU wrote
    vkInvalidateMappedMemoryRanges(v->dev, 1, &r);
}

void vkc_buffer_free(vkc_t *v, vkc_buf_t *b)
{
    if (b->buf) {
        vkDestroyBuffer(v->dev, b->buf, NULL);
        vkFreeMemory(v->dev, b->mem, NULL);
    }
    memset(b, 0, sizeof *b);
}

// ---------------------------------------------------------------- 3. shader -> pipeline
int vkc_pipeline(vkc_t *v, const char *spv_path, int nbind, uint32_t push_size, vkc_pipe_t *p)
{
    memset(p, 0, sizeof *p);
    p->nbind = nbind;
    p->push_size = push_size;

    // read the SPIR-V file (made by glslc from the .comp source)
    FILE *f = fopen(spv_path, "rb");
    if (!f) {
        fprintf(stderr, "vkcore: cannot open %s\n", spv_path);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc((size_t)sz);
    const size_t got = fread(code, 1, (size_t)sz, f);
    fclose(f);
    VkShaderModuleCreateInfo smi = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = got,
                                     .pCode = code };
    VkResult r = vkCreateShaderModule(v->dev, &smi, NULL, &p->module);
    free(code);
    CHECK(r);

    // layout: bindings 0..nbind-1 are storage buffers
    VkDescriptorSetLayoutBinding bind[16];
    for (int i = 0; i < nbind; i++) {
        bind[i] = (VkDescriptorSetLayoutBinding){ .binding = (uint32_t)i,
                                                  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                  .descriptorCount = 1,
                                                  .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
    }
    VkDescriptorSetLayoutCreateInfo dli = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                            .bindingCount = (uint32_t)nbind, .pBindings = bind };
    CHECK(vkCreateDescriptorSetLayout(v->dev, &dli, NULL, &p->set_layout));

    // + push constants (small per-dispatch values: sizes, offsets)
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size };
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                       .pSetLayouts = &p->set_layout, .pushConstantRangeCount = push_size ? 1 : 0,
                                       .pPushConstantRanges = &pcr };
    CHECK(vkCreatePipelineLayout(v->dev, &pli, NULL, &p->layout));

    // the compute pipeline (entry point "main")
    VkComputePipelineCreateInfo cpi = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                   .module = p->module, .pName = "main" },
        .layout = p->layout };
    CHECK(vkCreateComputePipelines(v->dev, VK_NULL_HANDLE, 1, &cpi, NULL, &p->pipe));
    return 0;
}

// ---------------------------------------------------------------- 4. bind buffers
VkDescriptorSet vkc_set(vkc_t *v, const vkc_pipe_t *p, const vkc_buf_t *const *bufs)
{
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                       .descriptorPool = v->dpool, .descriptorSetCount = 1,
                                       .pSetLayouts = &p->set_layout };
    if (vkAllocateDescriptorSets(v->dev, &ai, &set) != VK_SUCCESS) {
        fprintf(stderr, "vkcore: descriptor pool full\n");
        return VK_NULL_HANDLE;
    }
    VkDescriptorBufferInfo bi[16];
    VkWriteDescriptorSet wr[16];
    for (int i = 0; i < p->nbind; i++) {
        bi[i] = (VkDescriptorBufferInfo){ bufs[i]->buf, 0, VK_WHOLE_SIZE };
        wr[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
                                        .dstBinding = (uint32_t)i, .descriptorCount = 1,
                                        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i] };
    }
    vkUpdateDescriptorSets(v->dev, (uint32_t)p->nbind, wr, 0, NULL);
    return set;
}

// ---------------------------------------------------------------- 5. run
// start the work and return at once (the CPU can work meanwhile); vkc_wait() before reading results
int vkc_submit(vkc_t *v, const vkc_pipe_t *p, VkDescriptorSet set, const void *push, uint32_t gx, uint32_t gy,
               uint32_t gz)
{
    // record: bind pipeline + buffers, push the constants, dispatch
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    CHECK(vkBeginCommandBuffer(v->cmd, &bi));
    vkCmdBindPipeline(v->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    vkCmdBindDescriptorSets(v->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &set, 0, NULL);
    if (p->push_size) {
        vkCmdPushConstants(v->cmd, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p->push_size, push);
    }
    vkCmdDispatch(v->cmd, gx, gy, gz);
    // make the shader's writes visible to the CPU (we read the mapped memory after the fence)
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
    vkCmdPipelineBarrier(v->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                         NULL, 0, NULL);
    CHECK(vkEndCommandBuffer(v->cmd));

    // submit only: the fence is signalled when the GPU is done
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &v->cmd };
    CHECK(vkQueueSubmit(v->queue, 1, &si, v->fence));
    return 0;
}

// block until the last vkc_submit is done, then re-arm the fence (one job in flight at a time)
int vkc_wait(vkc_t *v)
{
    if (v->spin) {
        // spin on the fence status: no sleep / wake-up of the thread (costs a CPU core while waiting)
        VkResult r;
        while ((r = vkGetFenceStatus(v->dev, v->fence)) == VK_NOT_READY) {
        }
        CHECK(r);
    } else {
        CHECK(vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, UINT64_MAX));   // the thread sleeps until done
    }
    CHECK(vkResetFences(v->dev, 1, &v->fence));
    return 0;
}

// submit + wait (when the CPU needs the result right away)
int vkc_run(vkc_t *v, const vkc_pipe_t *p, VkDescriptorSet set, const void *push, uint32_t gx, uint32_t gy,
            uint32_t gz)
{
    if (vkc_submit(v, p, set, push, gx, gy, gz)) {
        return -1;
    }
    return vkc_wait(v);
}

// ---------------------------------------------------------------- 6. many dispatches in one command buffer
// a second command buffer from the same pool (v->cmd stays for vkc_run)
VkCommandBuffer vkc_cmd_new(vkc_t *v)
{
    VkCommandBuffer c = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                        .commandPool = v->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                        .commandBufferCount = 1 };
    if (vkAllocateCommandBuffers(v->dev, &cai, &c) != VK_SUCCESS) {
        fprintf(stderr, "vkcore: cannot allocate a command buffer\n");
        return VK_NULL_HANDLE;
    }
    return c;
}

// start recording (no ONE_TIME flag: the same recording can be submitted many times)
int vkc_rec_begin(vkc_t *v, VkCommandBuffer c)
{
    (void)v;
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CHECK(vkBeginCommandBuffer(c, &bi));
    return 0;
}

// one dispatch, then a barrier: later dispatches read what this one wrote
void vkc_rec(vkc_t *v, VkCommandBuffer c, const vkc_pipe_t *p, VkDescriptorSet set, const void *push, uint32_t gx,
             uint32_t gy, uint32_t gz)
{
    (void)v;
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &set, 0, NULL);
    if (p->push_size) {
        vkCmdPushConstants(c, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p->push_size, push);
    }
    vkCmdDispatch(c, gx, gy, gz);
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         NULL, 0, NULL);
}

// end recording: the CPU reads the results after the fence
int vkc_rec_end(vkc_t *v, VkCommandBuffer c)
{
    (void)v;
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
    vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0,
                         NULL);
    CHECK(vkEndCommandBuffer(c));
    return 0;
}

// submit a recorded command buffer (the fence is signalled when done: vkc_wait)
int vkc_submit_cmd(vkc_t *v, VkCommandBuffer c)
{
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c };
    CHECK(vkQueueSubmit(v->queue, 1, &si, v->fence));
    return 0;
}
