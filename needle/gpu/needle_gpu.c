// needle_gpu.c - Needle 3 on Vulkan (vkcore): weight upload, command buffer recording, per-token submit.
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
//
// Buffers (bindings shared by every shader, see shaders/common.glsl):
//   0 wq   int8 matrices (4 per uint) + the two Hadamard permutations (int32)   ~50 MB
//   1 wf   every float weight: row scales, norms, taps, Hadamard factors, ...
//   2 act  activations + time rings + KV cache (layout in needle_gpu_layout.h)
//   3 logits [8192], read by the CPU
//   4 et   engram tables (int8)                                                  ~71 MB
//   5 par  per-token values written by the CPU
// Every offset given to a shader is in elements of its buffer (uint for wq / et, float for wf / act).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "needle_gpu.h"
#include "needle_gpu_layout.h"
#include "vkcore.h"

// the shaders, in the order of the pipelines array
enum { S_EMBED, S_MHC, S_GATHER, S_MATVEC, S_EMIX, S_NORM, S_PREP, S_ATTN, S_POST, S_HADA, S_COUNT };
static const char *SHADER[S_COUNT] = {"embed", "mhc", "eng_gather", "matvec", "eng_mix",
                                      "norm", "attn_prep", "attn", "post_attn", "hada"};
#define PUSH_BYTES 64     // every pipeline gets a 64-byte push range (16 ints)

struct nd_gpu {
    const nd_model *m;
    vkc_t v;
    vkc_buf_t wq, wf, act, logits, et, par;
    vkc_pipe_t pipe[S_COUNT];
    VkDescriptorSet set[S_COUNT];
    VkCommandBuffer cmd;
    int max_ctx, pos;
    int32_t *toks;            // tokens fed (the engram hashes need the last 3)
    float rope_f[ND_QKD / 2]; // RoPE frequencies, computed like forward.c
    size_t act_n;             // floats in act
};

// ---------------------------------------------------------------- packing (pass 1 counts, pass 2 writes)
typedef struct {
    uint8_t *q;   // wq bytes (NULL in the counting pass)
    float *f;     // wf floats
    size_t nq, nf;  // used so far: bytes in wq, floats in wf
} packer;

// append n int8 bytes to wq (4-byte aligned), return the offset in uints
static int put_q(packer *p, const void *src, size_t n) {
    p->nq = (p->nq + 3) & ~(size_t)3;
    int off = (int)(p->nq / 4);
    if (p->q) memcpy(p->q + p->nq, src, n);
    p->nq += n;
    return off;
}

// append n floats to wf, return the offset in floats
static int put_f(packer *p, const float *src, size_t n) {
    int off = (int)p->nf;
    if (p->f) memcpy(p->f + p->nf, src, n * 4);
    p->nf += n;
    return off;
}

// offsets of every weight, found by the packing
typedef struct {
    int qkv_w, qkv_s;           // q|k|v stacked: 800 rows (one matvec writes the whole raw q|k|v)
    int gate_w, gate_s, out_w, out_s;
    int qt, kt, vt, qn, kn;
    int an, pn, hn, gate;       // attn_norm, post_attn_norm, pre_hada_norm, attn_gate (1 float)
    int d1, d2, b2, d3, d4, w, cv, cu;
    int phi_w, phi_s, ma, mb;
} lay_off;

typedef struct {
    int tq, ts, key_w, key_s, val_w, val_s, taps;
} eng_off;

typedef struct {
    lay_off L[ND_L];
    eng_off E[ND_SITES];
    int emb_w, emb_s, fnorm, p1, p2;
} offsets;

static void pack(const nd_model *m, packer *p, offsets *o) {
    o->emb_w = put_q(p, m->emb.q, (size_t)ND_VOCAB * ND_D);
    o->emb_s = put_f(p, m->emb.s, ND_VOCAB);
    o->fnorm = put_f(p, m->final_norm, ND_D);
    o->p1 = put_q(p, m->perm1, ND_HN * 4);        // int32 permutations: 1 uint each
    o->p2 = put_q(p, m->perm2, ND_HN * 4);
    for (int l = 0; l < ND_L; l++) {
        const nd_layer *L = &m->layer[l];
        lay_off *a = &o->L[l];
        // q, k, v back to back: rows 0..575 q, 576..671 k, 672..799 v (same for the scales)
        a->qkv_w = put_q(p, L->q.q, (size_t)ND_QD * ND_D);
        put_q(p, L->k.q, (size_t)ND_KD * ND_D);
        put_q(p, L->v.q, (size_t)ND_VDIM * ND_D);
        a->qkv_s = put_f(p, L->q.s, ND_QD);
        put_f(p, L->k.s, ND_KD);
        put_f(p, L->v.s, ND_VDIM);
        a->gate_w = put_q(p, L->gate.q, (size_t)ND_D * ND_D);
        a->gate_s = put_f(p, L->gate.s, ND_D);
        a->out_w = put_q(p, L->out.q, (size_t)ND_D * ND_D);
        a->out_s = put_f(p, L->out.s, ND_D);
        a->qt = put_f(p, L->q_taps, ND_TAPS * ND_QD);
        a->kt = put_f(p, L->k_taps, ND_TAPS * ND_KD);
        a->vt = put_f(p, L->v_taps, ND_TAPS * ND_VDIM);
        a->qn = put_f(p, L->q_norm, ND_QKD);
        a->kn = put_f(p, L->k_norm, ND_QKD);
        a->an = put_f(p, L->attn_norm, ND_D);
        a->pn = put_f(p, L->post_attn_norm, ND_D);
        a->hn = put_f(p, L->pre_hada_norm, ND_D);
        a->gate = put_f(p, &L->attn_gate, 1);
        a->d1 = put_f(p, L->d1, ND_HN);
        a->d2 = put_f(p, L->d2, ND_HN);
        a->b2 = put_f(p, L->b2, ND_HN);
        a->d3 = put_f(p, L->d3, ND_HN);
        a->d4 = put_f(p, L->d4, ND_HN);
        a->w = put_f(p, L->w[0], ND_HB * ND_HB);      // the 6 Kronecker factors back to back
        for (int k = 1; k < 6; k++) put_f(p, L->w[k], ND_HB * ND_HB);
        a->cv = put_f(p, L->cond_v, ND_COND * ND_D);
        a->cu = put_f(p, L->cond_u, ND_COND * ND_HN);
        a->phi_w = put_q(p, L->mhc_phi.q, (size_t)24 * ND_LANES * ND_D);
        a->phi_s = put_f(p, L->mhc_phi.s, 24);
        a->ma = put_f(p, L->mhc_a, 3);
        a->mb = put_f(p, L->mhc_b, 24);
    }
    for (int s = 0; s < ND_SITES; s++) {
        const nd_engram *E = &m->eng[s];
        eng_off *e = &o->E[s];
        e->ts = put_f(p, E->table.s, (size_t)ND_ETAB * ND_ESLOTS);
        e->key_w = put_q(p, E->key.q, (size_t)ND_D * ND_D);
        e->key_s = put_f(p, E->key.s, ND_D);
        e->val_w = put_q(p, E->value.q, (size_t)ND_D * ND_D);
        e->val_s = put_f(p, E->value.s, ND_D);
        e->taps = put_f(p, E->taps, ND_ETAPS * ND_D);
    }
}

// ---------------------------------------------------------------- recording helpers
static void rec(nd_gpu *g, int s, const int *push, int gx) {
    int pc[16] = {0};
    memcpy(pc, push, sizeof pc);
    vkc_rec(&g->v, g->cmd, &g->pipe[s], g->set[s], pc, gx, 1, 1);
}

// matvec: y = W x (768 columns), optional time ring on the output
static void rec_matvec(nd_gpu *g, int w, int s, int x, int y, int rows, int dst, int ring_n, int ring_stride) {
    int pc[16] = {w, s, x, y, rows, ND_D, dst, ring_n, ring_stride};
    rec(g, S_MATVEC, pc, (rows + 15) / 16);
}

static void record(nd_gpu *g, const offsets *o) {
    vkc_rec_begin(&g->v, g->cmd);
    int e[16] = {o->emb_w, o->emb_s};
    rec(g, S_EMBED, e, 1);
    for (int l = 0; l < ND_L; l++) {
        const nd_layer *L = &g->m->layer[l];
        const lay_off *a = &o->L[l];
        int mh[16] = {a->phi_w, a->phi_s, a->ma, a->mb, l % ND_LANES};
        rec(g, S_MHC, mh, 1);                                  // coefficients, u -> A_U and A_X
        if (L->site >= 0) {                                    // engram memory
            const eng_off *E = &o->E[L->site];
            int ga[16] = {E->tq, E->ts};
            rec(g, S_GATHER, ga, 1);
            rec_matvec(g, E->key_w, E->key_s, A_E, A_EK, ND_D, 0, 0, 0);
            rec_matvec(g, E->val_w, E->val_s, A_E, A_ENGR + L->site * ND_ERING * ND_D, ND_D, 0, ND_ERING, ND_D);
            int mx[16] = {E->taps, A_ENGR + L->site * ND_ERING * ND_D};
            rec(g, S_EMIX, mx, 1);
        }
        int nm[16] = {A_X, a->an, A_H, 0};
        rec(g, S_NORM, nm, 1);                                 // h = attn_norm(x)
        rec_matvec(g, a->qkv_w, a->qkv_s, A_H, A_QKVR + l * ND_TAPS * ND_QKV, ND_QKV, 0, ND_TAPS, ND_QKV);
        rec_matvec(g, a->gate_w, a->gate_s, A_H, A_G, ND_D, 0, 0, 0);
        int pr[16] = {a->qt, a->kt, a->vt, a->qn, a->kn, l};
        rec(g, S_PREP, pr, 1);                                 // conv, norm, rope, KV append
        int at[16] = {l};
        rec(g, S_ATTN, at, ND_H);                              // one workgroup per query head
        rec_matvec(g, a->out_w, a->out_s, A_O, A_A, ND_D, 0, 0, 0);
        int po[16] = {a->pn, a->hn, a->gate};
        rec(g, S_POST, po, 1);                                 // x += g * norm(a); h = norm(x)
        int hd[16] = {a->d1, a->d2, a->b2, a->d3, a->d4, a->w, a->cv, a->cu, o->p1, o->p2};
        rec(g, S_HADA, hd, 1);                                 // x += mlp(h), lanes update
    }
    int fn[16] = {0, o->fnorm, A_XM, 1};
    rec(g, S_NORM, fn, 1);                                     // mean of lanes, final norm
    rec_matvec(g, o->emb_w, o->emb_s, A_XM, 0, ND_VOCAB, 1, 0, 0);   // tied head -> logits
    vkc_rec_end(&g->v, g->cmd);
}

// ---------------------------------------------------------------- public API
nd_gpu *nd_gpu_new(const nd_model *m, int max_ctx, const char *spv_dir) {
    if (max_ctx > 1024) max_ctx = 1024;                        // attn.comp keeps scores in shared [1024]
    nd_gpu *g = calloc(1, sizeof *g);
    g->m = m;
    g->max_ctx = max_ctx;
    g->toks = calloc(max_ctx, sizeof(int32_t));
    for (int i = 0; i < ND_QKD / 2; i++) g->rope_f[i] = 1.0f / powf(ND_ROPE_THETA, (float)(2 * i) / (float)ND_QKD);
    if (vkc_init(&g->v)) {
        fprintf(stderr, "nd_gpu: no Vulkan device\n");
        free(g->toks);
        free(g);
        return NULL;
    }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(g->v.phys, &props);
    uint64_t maxr = props.limits.maxStorageBufferRange;

    // 1) sizes (counting pass), then buffers, then the real pass into the mapped memory
    offsets o;
    packer p = {0};
    pack(m, &p, &o);
    size_t et_bytes = (size_t)ND_SITES * ND_ETAB * ND_ESLOTS * ND_ESUB;
    g->act_n = A_KC + (size_t)ND_L * max_ctx * (ND_KD + ND_VDIM);
    size_t sz[4] = {p.nq, p.nf * 4, g->act_n * 4, et_bytes};
    for (int i = 0; i < 4; i++)
        if (sz[i] > maxr) {
            fprintf(stderr, "nd_gpu: buffer of %zu bytes > maxStorageBufferRange %llu\n", sz[i],
                    (unsigned long long)maxr);
            nd_gpu_free(g);
            return NULL;
        }
    if (vkc_buffer(&g->v, (p.nq + 3) & ~(size_t)3, &g->wq) || vkc_buffer(&g->v, p.nf * 4, &g->wf) ||
        vkc_buffer(&g->v, g->act_n * 4, &g->act) || vkc_buffer_readback(&g->v, ND_VOCAB * 4, &g->logits) ||
        vkc_buffer(&g->v, et_bytes, &g->et) || vkc_buffer(&g->v, P_N * 4, &g->par)) {
        fprintf(stderr, "nd_gpu: out of GPU memory\n");
        nd_gpu_free(g);
        return NULL;
    }
    packer w = {(uint8_t *)g->wq.map, (float *)g->wf.map, 0, 0};
    pack(m, &w, &o);
    // engram tables: one site after the other in "et"
    for (int s = 0; s < ND_SITES; s++) {
        size_t n = (size_t)ND_ETAB * ND_ESLOTS * ND_ESUB;
        memcpy((uint8_t *)g->et.map + s * n, m->eng[s].table.q, n);
        o.E[s].tq = (int)(s * n / 4);
    }
    memset(g->act.map, 0, g->act_n * 4);
    vkc_flush(&g->v, &g->wq, g->wq.size);
    vkc_flush(&g->v, &g->wf, g->wf.size);
    vkc_flush(&g->v, &g->et, g->et.size);
    vkc_flush(&g->v, &g->act, g->act.size);

    // 2) pipelines, one descriptor set each (same 6 buffers)
    const vkc_buf_t *bufs[6] = {&g->wq, &g->wf, &g->act, &g->logits, &g->et, &g->par};
    for (int s = 0; s < S_COUNT; s++) {
        char path[1024];
        snprintf(path, sizeof path, "%s/%s.spv", spv_dir, SHADER[s]);
        if (vkc_pipeline(&g->v, path, 6, PUSH_BYTES, &g->pipe[s])) {
            fprintf(stderr, "nd_gpu: cannot load %s\n", path);
            nd_gpu_free(g);
            return NULL;
        }
        g->set[s] = vkc_set(&g->v, &g->pipe[s], bufs);
    }

    // 3) the whole step, recorded once
    g->cmd = vkc_cmd_new(&g->v);
    record(g, &o);
    return g;
}

void nd_gpu_free(nd_gpu *g) {
    if (!g) return;
    if (g->v.dev) {
        vkDeviceWaitIdle(g->v.dev);
        for (int s = 0; s < S_COUNT; s++)
            if (g->pipe[s].pipe) {
                vkDestroyPipeline(g->v.dev, g->pipe[s].pipe, NULL);
                vkDestroyPipelineLayout(g->v.dev, g->pipe[s].layout, NULL);
                vkDestroyDescriptorSetLayout(g->v.dev, g->pipe[s].set_layout, NULL);
                vkDestroyShaderModule(g->v.dev, g->pipe[s].module, NULL);
            }
        vkc_buf_t *b[6] = {&g->wq, &g->wf, &g->act, &g->logits, &g->et, &g->par};
        for (int i = 0; i < 6; i++)
            if (b[i]->buf) vkc_buffer_free(&g->v, b[i]);
        vkc_free(&g->v);
    }
    free(g->toks);
    free(g);
}

void nd_gpu_reset(nd_gpu *g) { g->pos = 0; }

int nd_gpu_pos(const nd_gpu *g) { return g->pos; }

const char *nd_gpu_name(const nd_gpu *g) { return g->v.name; }

const float *nd_gpu_step(nd_gpu *g, int token) {
    const int t = g->pos;
    if (t >= g->max_ctx) return NULL;
    g->toks[t] = token;
    // per-token values: everything the recorded command buffer cannot know in advance
    int32_t *par = (int32_t *)g->par.map;
    par[P_POS] = t;
    par[P_TOK] = token;
    par[P_CTX] = g->max_ctx;
    int idx[ND_ETAB], ok[ND_ETAB];
    nd_engram_index(g->toks, t, idx, ok);                      // same hash code as the CPU
    for (int k = 0; k < ND_ETAB; k++) par[P_EROW + k] = ok[k] ? k * ND_ESLOTS + idx[k] : -1;
    for (int i = 0; i < ND_QKD / 2; i++) {                     // RoPE, bit-exact with forward.c rope()
        float a = (float)t * g->rope_f[i];
        float c = cosf(a), s = sinf(a);
        memcpy(&par[P_COS + i], &c, 4);
        memcpy(&par[P_SIN + i], &s, 4);
    }
    vkc_flush(&g->v, &g->par, P_N * 4);
    if (vkc_submit_cmd(&g->v, g->cmd) || vkc_wait(&g->v)) return NULL;
    vkc_invalidate(&g->v, &g->logits, ND_VOCAB * 4);
    g->pos++;
    return (const float *)g->logits.map;
}

// the rings (raw q|k|v of 3 positions, raw engram values of 10) are contiguous in act: A_QKVR .. A_KC
#define RING_Q ((size_t)ND_L * ND_TAPS * ND_QKV)
#define RING_E ((size_t)ND_SITES * ND_ERING * ND_D)

void nd_gpu_snap_save(nd_gpu *g, nd_snap *sn) {
    vkc_invalidate(&g->v, &g->act, g->act.size);
    const float *act = (const float *)g->act.map;
    sn->pos = g->pos;
    sn->toks = malloc(g->max_ctx * sizeof(int32_t));
    sn->qkv_ring = malloc(RING_Q * 4);
    sn->eng_ring = malloc(RING_E * 4);
    memcpy(sn->toks, g->toks, g->max_ctx * sizeof(int32_t));
    memcpy(sn->qkv_ring, act + A_QKVR, RING_Q * 4);
    memcpy(sn->eng_ring, act + A_ENGR, RING_E * 4);
}

void nd_gpu_snap_load(nd_gpu *g, const nd_snap *sn) {
    float *act = (float *)g->act.map;
    g->pos = sn->pos;
    memcpy(g->toks, sn->toks, g->max_ctx * sizeof(int32_t));
    memcpy(act + A_QKVR, sn->qkv_ring, RING_Q * 4);
    memcpy(act + A_ENGR, sn->eng_ring, RING_E * 4);
    vkc_flush(&g->v, &g->act, g->act.size);
}
