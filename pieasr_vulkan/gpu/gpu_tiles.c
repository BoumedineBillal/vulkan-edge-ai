// gpu_tiles.c - runs the integer tiles of the ASR engine on the GPU (Vulkan), through the engine's one hook
// pq_tiles_offload (engine/src/kernels/linear.h).
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
//
// Flow of one product (pq_linear_int_io):
//   CPU: inputs -> Hadamard -> int8 xq + shifts sar          (phase 1, unchanged)
//   GPU: xq, sar, weights -> y32                             (phase 2, cq_tiles.comp)   <- this file
//   CPU: y32 -> int8 / int16 / float outputs                 (output stage, unchanged)
//
// Environment:
//   PIEASR_GPU=0        CPU only (the hook is not installed)
//   PIEASR_GPU_STATS=1  print calls and time at exit
//   PIEASR_GPU_FRAC=x   share (0..1) of the output rows done on the GPU; the CPU does the rest AT THE SAME TIME
//   PIEASR_SPV=<file>   the shader (default: cq_tiles.spv next to the program)
//   PIEASR_DENSE_SPV=<file>  the dense shader (default: dense_tiles.spv next to the program)
//   PIEASR_DENSE_MIN=n  dense products with fewer MACs than n stay on the CPU (default 1M: the GPU's fixed cost
//                       per call, ~0.3 ms, is more than the CPU needs for them). 0 = all dense on the GPU.
//
// Second hook, pq_dense_offload (engine/src/kernels/dense_int8.h): the plain int8 products (front-end convs,
// decoder, joiner) on the GPU too, with the same shader built with -DDENSE (dense_tiles.spv).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "kernels/dense_int8.h"
#include "kernels/linear.h"
#include "vkcore.h"

// biggest product we size the shared buffers for (the engine: T <= 64, in/out <= 8192)
#define MAX_T   64
#define MAX_IN  8192
#define MAX_OUT 8192
#define MAX_MAT 512   // weight matrices kept on the GPU
#define MAX_G   128   // biggest group size (cq_tiles.comp: G % 16 == 0, G <= 128)
#define GPU_FRAC_DEFAULT 1.0   // share of the rows on the GPU: all (PIEASR_GPU_FRAC < 1 gives rows to the CPU)
#define MAX_DMAT 128           // dense matrices kept on the GPU
#define MAX_KP   512           // longest dense input (dense_int8.c DENSE_KMAX; fp32 exact: 512 * 127 * 127 < 2^24)
#define DENSE_MIN_DEFAULT (1 << 20)   // MACs under which a dense product stays on the CPU

// one dense matrix on the GPU (int8 weights, uploaded the first time it is used)
typedef struct {
    const int8_t *key;    // d->w on the CPU
    vkc_buf_t w8;         // [out/4][Kp][4], rows padded to 64
    VkDescriptorSet set;
} dmat_t;

// one weight matrix on the GPU (uploaded once, the first time it is used)
typedef struct {
    const void *codes_key, *n16_key;   // the CPU pointers it came from
    vkc_buf_t codes, n16;
    VkDescriptorSet set;
} gmat_t;

// push constants (must match cq_tiles.comp)
typedef struct {
    uint32_t T, IN, G, NG, OUTG;   // OUTG = rows done on the GPU (multiple of 16)
} push_t;

// the int8 weights of a matrix in the layout of cq_tiles.comp v5: [out/4][in][4] (pad rows to a multiple of 64)
//   one uint = the 4 rows 4q..4q+3 at input k -> one load gives a vec4 of 4 rows.
// Decoded ONCE at upload from the engine's 2/4-bit codes (same reading as pq_tile16_n / cq_tiles v3-v4):
//   tile (rb, g) starts at uint (rb*NG + g)*G*wpk, wpk = bits/2 uints per input,
//   row i of input kin sits in uint kin*wpk + (i*bits >> 5) at bit (i*bits & 31).
static size_t w8_rows(int out) { return (size_t)(out + 63) / 64 * 64; }   // 64 = rows per workgroup

static void decode_w8(const pq_cqmat_t *w, int8_t *dst)
{
    const int in = w->in, Gs = w->G, ng = in / Gs, bits = w->bits, wpk = bits / 2;
    const uint32_t mask = (1u << bits) - 1;
    const int8_t *lq = bits == 2 ? pq_lq2 : pq_lq4;       // code -> int8 level
    const uint8_t *cb = w->codes;
    memset(dst, 0, w8_rows(w->out) * in);                 // pad rows = 0 (never written out)
    for (int o = 0; o < w->out; o++) {
        const int rb = o / 16, i = o % 16;
        for (int k = 0; k < in; k++) {
            const int g = k / Gs, kin = k % Gs;
            const size_t word = ((size_t)(rb * ng + g) * Gs + kin) * wpk + ((i * bits) >> 5);
            uint32_t u;
            memcpy(&u, cb + word * 4, 4);                 // little-endian uint, as the shader read it
            dst[((size_t)(o / 4) * in + k) * 4 + o % 4] = lq[(u >> ((i * bits) & 31)) & mask];
        }
    }
}

static struct {
    int ready;            // 1 = GPU up, -1 = failed (CPU from then on)
    vkc_t vk;
    vkc_pipe_t pipe;
    vkc_buf_t xq, sar, y0, y32;   // per-call buffers, shared by all matrices
    gmat_t mat[MAX_MAT];
    int nmat;
    long calls;
    double sec;           // time to start the GPU work (copies + submit)
    double wait;          // time the CPU waited for the GPU
    double frac;          // share of the row blocks given to the GPU (PIEASR_GPU_FRAC)
    size_t y32_n;         // bytes of y32 written by the job in flight
    double macs;          // multiply-adds sent to the GPU (to see its speed: macs / time)
    long tsum;            // sum of T over the calls (mean frames per call)
    long thist[MAX_T + 1];   // calls per T
    long ghist[8];        // calls per G / 16 (G 16..128)
    int cur_t;            // T of the job in flight
    double cur_macs;      // MACs of the job in flight
    double wait_t[MAX_T + 1], macs_t[MAX_T + 1];   // GPU wait and MACs per T (speed per frame count)
    int busy;             // 1 = a tiles job is in flight (submitted, not waited): no dense job then
    // ---- dense products (second pipeline, same buffers xq / y32)
    int dense_ok;         // 1 = dense pipeline loaded
    vkc_pipe_t dpipe;
    dmat_t dmat[MAX_DMAT];
    int ndmat;
    double dense_min;     // PIEASR_DENSE_MIN
    long dcalls, dcpu;    // dense calls on the GPU / left to the CPU (too small or not possible)
    double dsec, dmacs;   // time of the dense GPU calls (copy + run + wait), their MACs
} G;

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// a shader path: $env, else <file> in the folder of the program
static void spv_path(char *out, size_t n, const char *env, const char *file)
{
    const char *e = getenv(env);
    if (e) {
        snprintf(out, n, "%s", e);
        return;
    }
    char exe[512];
    ssize_t k = readlink("/proc/self/exe", exe, sizeof exe - 1);
    exe[k > 0 ? k : 0] = 0;
    char *slash = strrchr(exe, '/');
    if (slash) {
        slash[1] = 0;
    } else {
        exe[0] = 0;
    }
    snprintf(out, n, "%s%s", exe, file);
}

static void gpu_bench(void);

// open the GPU, load the shader, make the per-call buffers
static int gpu_up(void)
{
    char spv[600], dspv[600];
    spv_path(spv, sizeof spv, "PIEASR_SPV", "cq_tiles.spv");
    spv_path(dspv, sizeof dspv, "PIEASR_DENSE_SPV", "dense_tiles.spv");
    if (vkc_init(&G.vk) || vkc_pipeline(&G.vk, spv, 6, sizeof(push_t), &G.pipe) ||
        vkc_buffer(&G.vk, MAX_T * MAX_IN, &G.xq) || vkc_buffer(&G.vk, MAX_T * MAX_IN / 16, &G.sar) ||
        vkc_buffer(&G.vk, MAX_OUT * 4, &G.y0) || vkc_buffer_readback(&G.vk, (size_t)MAX_T * MAX_OUT * 4, &G.y32)) {
        fprintf(stderr, "gpu_tiles: GPU not available, CPU only\n");
        return -1;
    }
    fprintf(stderr, "gpu_tiles: %s, shader %s\n", G.vk.name, spv);
    // the dense shader (optional: missing file -> dense stays on the CPU, the tiles still run on the GPU)
    G.dense_ok = vkc_pipeline(&G.vk, dspv, 6, sizeof(push_t), &G.dpipe) == 0;
    fprintf(stderr, "gpu_tiles: dense shader %s%s\n", dspv, G.dense_ok ? "" : " not loaded, dense on the CPU");
    if (getenv("PIEASR_GPU_BENCH")) {
        gpu_bench();                              // timing only, then exit
        exit(0);
    }
    return 1;
}

// PIEASR_GPU_BENCH=1: time the shader alone (no engine), then exit.
//   1) fixed cost of one job (1 workgroup, no work): sleeping wait vs spinning wait
//   2) one synthetic product: 1024 x 1024, 4-bit, G = 128, at T = 1, 16, 64 -> GMAC/s of the shader
static void gpu_bench(void)
{
    enum { IN = 1024, OUT = 1024, GS = 128, NGB = IN / GS };
    gmat_t m = { 0 };
    vkc_buffer(&G.vk, (size_t)OUT * IN, &m.codes);          // int8 weights (content does not matter for timing)
    vkc_buffer(&G.vk, (size_t)OUT * NGB * 2, &m.n16);
    memset(m.codes.map, 0x5a, (size_t)OUT * IN);
    memset(m.n16.map, 1, (size_t)OUT * NGB * 2);
    memset(G.xq.map, 3, (size_t)MAX_T * IN);
    memset(G.sar.map, 4, (size_t)MAX_T * NGB);
    memset(G.y0.map, 0, OUT * 4);
    const vkc_buf_t *b[6] = { &m.codes, &m.n16, &G.xq, &G.sar, &G.y0, &G.y32 };
    VkDescriptorSet set = vkc_set(&G.vk, &G.pipe, b);
    const int spin0 = G.vk.spin;

    // 1) empty job
    const push_t pe = { 1, 16, 16, 0, 16 };
    for (int spin = 0; spin < 2; spin++) {
        G.vk.spin = spin;
        for (int k = 0; k < 20; k++) vkc_run(&G.vk, &G.pipe, set, &pe, 1, 1, 1);   // warm up
        const double t0 = now();
        for (int k = 0; k < 200; k++) vkc_run(&G.vk, &G.pipe, set, &pe, 1, 1, 1);
        fprintf(stderr, "bench: empty job, %s wait: %.3f ms/job\n", spin ? "spin" : "sleep", (now() - t0) * 1e3 / 200);
    }
    G.vk.spin = 1;

    // 2) synthetic product
    const int ts[3] = { 1, 16, 64 };
    for (int q = 0; q < 3; q++) {
        const int T = ts[q], reps = 30;
        const push_t pc = { (uint32_t)T, IN, GS, NGB, OUT };
        for (int k = 0; k < 5; k++) vkc_run(&G.vk, &G.pipe, set, &pc, OUT / 64, (T + 15) / 16, 1);   // warm up
        const double t0 = now();
        for (int k = 0; k < reps; k++) vkc_run(&G.vk, &G.pipe, set, &pc, OUT / 64, (T + 15) / 16, 1);
        const double dt = (now() - t0) / reps;
        fprintf(stderr, "bench: %dx%d int8 G%d T %2d: %.3f ms, %.2f GMAC/s\n", OUT, IN, GS, T, dt * 1e3,
                (double)OUT * IN * T / dt * 1e-9);
    }
    G.vk.spin = spin0;
}

// the GPU copy of a matrix (made on first use)
static gmat_t *gpu_mat(const pq_cqmat_t *w, const int16_t *n16)
{
    for (int i = 0; i < G.nmat; i++) {
        if (G.mat[i].codes_key == w->codes && G.mat[i].n16_key == n16) {
            return &G.mat[i];
        }
    }
    if (G.nmat == MAX_MAT) {
        return NULL;
    }
    gmat_t *m = &G.mat[G.nmat];
    const int ng = w->in / w->G;
    const size_t ncode = w8_rows(w->out) * w->in, nn16 = (size_t)w->out * ng * 2;   // int8 weights: 1 B each
    if (vkc_buffer(&G.vk, ncode, &m->codes) || vkc_buffer(&G.vk, nn16, &m->n16)) {
        return NULL;
    }
    decode_w8(w, m->codes.map);              // 2/4-bit codes -> int8 levels, GPU layout (once per matrix)
    memcpy(m->n16.map, n16, nn16);
    vkc_flush(&G.vk, &m->codes, ncode);           // cached non-coherent memory: push the CPU writes out
    vkc_flush(&G.vk, &m->n16, nn16);
    const vkc_buf_t *b[6] = { &m->codes, &m->n16, &G.xq, &G.sar, &G.y0, &G.y32 };
    m->set = vkc_set(&G.vk, &G.pipe, b);
    if (!m->set) {
        return NULL;
    }
    m->codes_key = w->codes;
    m->n16_key = n16;
    G.nmat++;
    return m;
}

// the hook: 1 = done on the GPU (job->y32 points at the result), 0 = let the CPU do it
static int gpu_tiles_run(pq_tiles_job_t *job)
{
    const pq_cqmat_t *w = job->w;
    const int T = job->T, ng = w->in / w->G;
    if (G.ready == 0) {
        G.ready = gpu_up();
    }
    // shapes the shader can do (else: CPU). G <= MAX_G = shared memory size in cq_tiles.comp
    if (G.ready < 0 || T > MAX_T || w->in > MAX_IN || w->out > MAX_OUT || (w->bits != 2 && w->bits != 4) ||
        w->G % 16 || w->G > MAX_G || w->out % 16) {
        return 0;
    }
    gmat_t *m = gpu_mat(w, job->n16);
    if (!m) {
        return 0;
    }
    // how many row blocks the GPU takes (from the top); the CPU does the rest at the same time
    const int nrb = w->out / 16;
    const int rbg = (int)(G.frac * nrb + 0.5);
    if (rbg <= 0) {
        return 0;                                 // too small to split: all on the CPU
    }
    const double t0 = now();

    // the per-call inputs (shared memory: plain copies, no transfer)
    memcpy(G.xq.map, job->xq, (size_t)T * w->in);
    memcpy(G.sar.map, job->sar, (size_t)T * ng);
    memcpy(G.y0.map, job->y0, sizeof(int32_t) * w->out);
    vkc_flush(&G.vk, &G.xq, (size_t)T * w->in);  // (no-op on coherent memory)
    vkc_flush(&G.vk, &G.sar, (size_t)T * ng);
    vkc_flush(&G.vk, &G.y0, sizeof(int32_t) * w->out);
    G.y32_n = (size_t)rbg * T * 16 * 4;           // bytes the GPU writes (invalidated after the wait)

    // one dispatch: workgroups = (64-row blocks) x (16-frame blocks), shader v5. No wait here.
    const push_t pc = { (uint32_t)T, (uint32_t)w->in, (uint32_t)w->G, (uint32_t)ng, (uint32_t)(rbg * 16) };
    if (vkc_submit(&G.vk, &G.pipe, m->set, &pc, (uint32_t)((rbg * 16 + 63) / 64), (uint32_t)((T + 15) / 16), 1)) {
        return 0;
    }
    job->y32 = G.y32.map;                         // valid after gpu_tiles_wait()
    job->rb_gpu = rbg;
    G.busy = 1;                                   // until gpu_tiles_wait
    G.calls++;
    G.macs += (double)rbg * 16 * w->in * T;
    G.tsum += T;
    G.thist[T]++;
    G.cur_t = T;                                  // for the per-T timing in gpu_tiles_wait
    G.cur_macs = (double)rbg * 16 * w->in * T;
    G.ghist[w->G / 16 - 1 < 8 ? w->G / 16 - 1 : 7]++;
    G.sec += now() - t0;
    return 1;
}

// the engine calls this after its own rows: block until the GPU rows are done
static void gpu_tiles_wait(void)
{
    const double t0 = now();
    vkc_wait(&G.vk);
    vkc_invalidate(&G.vk, &G.y32, G.y32_n);       // drop stale CPU cache lines of y32 before the CPU reads it
    const double dt = now() - t0;
    G.wait += dt;                                 // time the CPU sat idle (0 = GPU was faster)
    G.wait_t[G.cur_t] += dt;                      // per frame count
    G.macs_t[G.cur_t] += G.cur_macs;
    G.busy = 0;
}

// ---------------- dense products (pq_dense_offload) ----------------

// the GPU copy of a dense matrix (made on first use): [out/16][Kp][16] -> [out/4][Kp][4], rows padded to 64
static dmat_t *gpu_dmat(const pq_dense_t *d)
{
    for (int i = 0; i < G.ndmat; i++) {
        if (G.dmat[i].key == d->w) {
            return &G.dmat[i];
        }
    }
    if (G.ndmat == MAX_DMAT) {
        return NULL;
    }
    dmat_t *m = &G.dmat[G.ndmat];
    const int Kp = d->Kp, o16 = (d->out + 15) / 16 * 16;   // rows stored on the CPU (pad rows are 0)
    const size_t n = w8_rows(d->out) * Kp;
    if (vkc_buffer(&G.vk, n, &m->w8)) {
        return NULL;
    }
    int8_t *dst = m->w8.map;
    memset(dst, 0, n);                            // rows past o16: 0 (not written out anyway)
    for (int o = 0; o < o16; o++) {
        const int8_t *src = d->w + (size_t)(o / 16) * Kp * 16 + (o & 15);   // row o, input 0 (stride 16)
        int8_t *q = dst + (size_t)(o / 4) * Kp * 4 + (o & 3);              // row o, input 0 (stride 4)
        for (int k = 0; k < Kp; k++) {
            q[k * 4] = src[k * 16];
        }
    }
    vkc_flush(&G.vk, &m->w8, n);
    // n16 / sar / y0 are not read by the dense shader: any buffer fills their slots
    const vkc_buf_t *b[6] = { &m->w8, &G.y0, &G.xq, &G.sar, &G.y0, &G.y32 };
    m->set = vkc_set(&G.vk, &G.dpipe, b);
    if (!m->set) {
        return NULL;
    }
    m->key = d->w;
    G.ndmat++;
    return m;
}

// the hook: the int32 sums of all tiles [out/16][T][16] (G.y32, valid until the next GPU call), or NULL = CPU
static const int32_t *gpu_dense_run(const pq_dense_t *d, const int8_t *xq, int T)
{
    if (G.ready == 0) {
        G.ready = gpu_up();
    }
    const int o16 = (d->out + 15) / 16 * 16;
    const double macs = (double)o16 * d->Kp * T;
    // shapes the shader can do, big enough to pay the fixed cost, and the GPU free (else: CPU)
    if (G.ready < 0 || !G.dense_ok || G.busy || T < 1 || T > MAX_T || d->Kp > MAX_KP || d->Kp % 16 ||
        o16 > MAX_OUT || macs < G.dense_min) {
        G.dcpu++;
        return NULL;
    }
    dmat_t *m = gpu_dmat(d);
    if (!m) {
        G.dcpu++;
        return NULL;
    }
    const double t0 = now();
    memcpy(G.xq.map, xq, (size_t)T * d->Kp);      // rows of Kp bytes, zero padded (dense_int8.c)
    vkc_flush(&G.vk, &G.xq, (size_t)T * d->Kp);
    // one group = all inputs (G = IN = Kp), OUTG = all rows (pad rows give 0: their weights are 0)
    const push_t pc = { (uint32_t)T, (uint32_t)d->Kp, (uint32_t)d->Kp, 1, (uint32_t)o16 };
    if (vkc_run(&G.vk, &G.dpipe, m->set, &pc, (uint32_t)((o16 + 63) / 64), (uint32_t)((T + 15) / 16), 1)) {
        G.dcpu++;
        return NULL;
    }
    vkc_invalidate(&G.vk, &G.y32, (size_t)o16 * T * 4);   // drop stale CPU cache lines before the CPU reads it
    G.dcalls++;
    G.dmacs += macs;
    G.dsec += now() - t0;
    return G.y32.map;
}

static void gpu_stats(void)
{
    fprintf(stderr, "gpu_tiles: %ld calls, GPU share %.2f, start %.3f s, CPU waited %.3f s, %d matrices\n",
            G.calls, G.frac, G.sec, G.wait, G.nmat);
    fprintf(stderr, "gpu_tiles: %.2f GMAC, mean T %.1f, %.2f GMAC/s while waited\n", G.macs * 1e-9,
            G.calls ? (double)G.tsum / G.calls : 0.0, G.wait > 0 ? G.macs * 1e-9 / G.wait : 0.0);
    for (int t = 0; t <= MAX_T; t++) {          // which frame counts the engine sends
        if (G.thist[t]) {
            // per frame count: calls, GPU wait, ms per call, speed (fixed cost per call shows as low GMAC/s at small T)
            fprintf(stderr, "gpu_tiles: T %d: %ld calls, waited %.3f s, %.3f ms/call, %.2f GMAC/s\n", t, G.thist[t],
                    G.wait_t[t], 1e3 * G.wait_t[t] / G.thist[t],
                    G.wait_t[t] > 0 ? G.macs_t[t] * 1e-9 / G.wait_t[t] : 0.0);
        }
    }
    for (int g = 0; g < 8; g++) {               // which group sizes
        if (G.ghist[g]) {
            fprintf(stderr, "gpu_tiles: G %d: %ld calls\n", (g + 1) * 16, G.ghist[g]);
        }
    }
    fprintf(stderr, "gpu_dense: %ld calls on the GPU (%.3f s, %.2f GMAC, %d matrices), %ld left to the CPU\n",
            G.dcalls, G.dsec, G.dmacs * 1e-9, G.ndmat, G.dcpu);
}

// installed before main(): the apps (transcribe, test_golden) stay unchanged
__attribute__((constructor)) static void gpu_install(void)
{
    const char *e = getenv("PIEASR_GPU");
    if (e && e[0] == '0') {
        return;
    }
    const char *f = getenv("PIEASR_GPU_FRAC");    // 0..1, share of the rows on the GPU
    G.frac = f ? atof(f) : GPU_FRAC_DEFAULT;
    G.frac = G.frac < 0 ? 0 : G.frac > 1 ? 1 : G.frac;
    pq_tiles_offload = gpu_tiles_run;
    pq_tiles_wait = gpu_tiles_wait;
    const char *dm = getenv("PIEASR_DENSE_MIN");  // MACs under which dense stays on the CPU
    G.dense_min = dm ? atof(dm) : DENSE_MIN_DEFAULT;
    pq_dense_offload = gpu_dense_run;
    if (getenv("PIEASR_GPU_STATS")) {
        atexit(gpu_stats);
    }
}
