// forward.c - Needle 3 forward pass, one token at a time (CPU reference, float32 math, int8 weights).
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
//
// Follows cactus/model/architecture.py (SimpleAttentionNetwork) exactly, but incremental:
//   x = emb[tok] * sqrt(768), copied to 4 mHC lanes ("stream")
//   per layer: mHC mixes the 4 lanes into one input u, runs Block(u), spreads the result back
//   Block = [engram memory] + gated attention + Hadamard MLP
//   end: mean of lanes, ZCRMSNorm, logits = emb @ x (tied head)
// What a position needs from the past is kept in nd_state: KV cache, last 3 raw q|k|v (causal conv),
// last 10 raw engram values (conv with dilation 3), and the tokens (engram n-gram hashes).
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "needle.h"

// ---------------------------------------------------------------- small helpers
static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

// y[r] = s[r] * sum_c q[r][c] * x[c]   (int8 weights, float input); rows [r0, r1)
static void matvec(const nd_mat *w, const float *x, float *y, int r0, int r1) {
    const int n = w->cols;
    for (int r = r0; r < r1; r++) {
        const int8_t *q = w->q + (long)r * n;
        float a[8] = {0};                    // 8 partial sums: lets the compiler use SIMD
        int c = 0;
        for (; c + 8 <= n; c += 8)
            for (int k = 0; k < 8; k++) a[k] += (float)q[c + k] * x[c + k];
        for (; c < n; c++) a[0] += (float)q[c] * x[c];
        y[r] = w->s[r] * (((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])));
    }
}

// ZCRMSNorm: y = (1 + scale) * x / sqrt(mean(x^2) + 1e-6)
static void zcrms(const float *x, const float *scale, float *y, int n) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / n + 1e-6f);
    for (int i = 0; i < n; i++) y[i] = (1.0f + scale[i]) * x[i] * r;
}

// rms_unit: y = x / sqrt(mean(x^2) + 1e-6)   (no scale)
static void rms_unit(const float *x, float *y, int n) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / n + 1e-6f);
    for (int i = 0; i < n; i++) y[i] = x[i] * r;
}

// ---------------------------------------------------------------- shared small math (also used by the GPU code)
// Engram rows of position pos: table k = order_index * 3 + head, order = 2 + order_index.
// FNV-like hash of the last `order` tokens (0 before the start). ok = 0 when the n-gram starts before t=0.
void nd_engram_index(const int32_t *toks, int pos, int idx[ND_ETAB], int ok[ND_ETAB]) {
    for (int k = 0; k < ND_ETAB; k++) {
        int order = 2 + k / 3;
        uint32_t acc = 0x9E3779B9u * (uint32_t)(k + 1);       // seed (& 0xFFFFFFFF by uint32 wrap)
        for (int j = 0; j < order; j++) {
            uint32_t tk = pos - j >= 0 ? (uint32_t)toks[pos - j] : 0u;
            acc = (acc ^ tk) * 0x01000193u;
        }
        acc ^= acc >> 15;
        idx[k] = (int)(acc % ND_ESLOTS);
        ok[k] = pos >= order - 1;
    }
}

// Sinkhorn on a 4x4 matrix of logits: 20 x (rows logsumexp-normalize, then columns), then exp
void nd_sinkhorn4(const float in[16], float out[16]) {
    float k[16];
    memcpy(k, in, sizeof k);
    for (int it = 0; it < 20; it++) {
        for (int i = 0; i < 4; i++) {        // rows
            float m = k[i * 4];
            for (int j = 1; j < 4; j++) m = fmaxf(m, k[i * 4 + j]);
            float s = 0;
            for (int j = 0; j < 4; j++) s += expf(k[i * 4 + j] - m);
            float lse = m + logf(s);
            for (int j = 0; j < 4; j++) k[i * 4 + j] -= lse;
        }
        for (int j = 0; j < 4; j++) {        // columns
            float m = k[j];
            for (int i = 1; i < 4; i++) m = fmaxf(m, k[i * 4 + j]);
            float s = 0;
            for (int i = 0; i < 4; i++) s += expf(k[i * 4 + j] - m);
            float lse = m + logf(s);
            for (int i = 0; i < 4; i++) k[i * 4 + j] -= lse;
        }
    }
    for (int i = 0; i < 16; i++) out[i] = expf(k[i]);
}

// ---------------------------------------------------------------- state
nd_state *nd_state_new(const nd_model *m, int max_ctx) {
    (void)m;
    nd_state *s = calloc(1, sizeof(nd_state));
    s->max_ctx = max_ctx;
    s->toks = calloc(max_ctx, sizeof(int32_t));
    s->kc = calloc((size_t)ND_L * max_ctx * ND_KD, sizeof(float));
    s->vc = calloc((size_t)ND_L * max_ctx * ND_VDIM, sizeof(float));
    s->qkv_ring = calloc((size_t)ND_L * ND_TAPS * ND_QKV, sizeof(float));
    s->eng_ring = calloc((size_t)ND_SITES * ND_ERING * ND_D, sizeof(float));
    return s;
}

void nd_state_free(nd_state *s) {
    if (!s) return;
    free(s->toks);
    free(s->kc);
    free(s->vc);
    free(s->qkv_ring);
    free(s->eng_ring);
    free(s);
}

void nd_snap_save(const nd_state *s, nd_snap *sn) {
    sn->pos = s->pos;
    size_t nq = (size_t)ND_L * ND_TAPS * ND_QKV, ne = (size_t)ND_SITES * ND_ERING * ND_D;
    sn->toks = malloc(s->max_ctx * sizeof(int32_t));
    sn->qkv_ring = malloc(nq * sizeof(float));
    sn->eng_ring = malloc(ne * sizeof(float));
    memcpy(sn->toks, s->toks, s->max_ctx * sizeof(int32_t));
    memcpy(sn->qkv_ring, s->qkv_ring, nq * sizeof(float));
    memcpy(sn->eng_ring, s->eng_ring, ne * sizeof(float));
}

void nd_snap_load(nd_state *s, const nd_snap *sn) {
    s->pos = sn->pos;
    memcpy(s->toks, sn->toks, s->max_ctx * sizeof(int32_t));
    memcpy(s->qkv_ring, sn->qkv_ring, (size_t)ND_L * ND_TAPS * ND_QKV * sizeof(float));
    memcpy(s->eng_ring, sn->eng_ring, (size_t)ND_SITES * ND_ERING * ND_D * sizeof(float));
}

void nd_snap_free(nd_snap *sn) {
    free(sn->toks);
    free(sn->qkv_ring);
    free(sn->eng_ring);
    memset(sn, 0, sizeof *sn);
}

// ---------------------------------------------------------------- engram memory (adds to x in place)
static void engram(const nd_model *m, nd_state *s, int site, float *x) {
    const nd_engram *E = &m->eng[site];
    const int t = s->pos;
    int idx[ND_ETAB], ok[ND_ETAB];
    nd_engram_index(s->toks, t, idx, ok);
    // e = 6 table rows of 128 (int8 rows with a scale each), zero when the n-gram is not complete
    float e[ND_D], ek[ND_D], ev[ND_D];
    for (int k = 0; k < ND_ETAB; k++) {
        long row = (long)k * ND_ESLOTS + idx[k];
        const int8_t *q = E->table.q + row * ND_ESUB;
        float sc = ok[k] ? E->table.s[row] : 0.0f;
        for (int i = 0; i < ND_ESUB; i++) e[k * ND_ESUB + i] = (float)q[i] * sc;
    }
    matvec(&E->key, e, ek, 0, ND_D);
    float *ring = s->eng_ring + (size_t)site * ND_ERING * ND_D;
    matvec(&E->value, e, ring + (t % ND_ERING) * ND_D, 0, ND_D);   // raw value of this position
    // causal conv over time, 4 taps, dilation 3: ev = sum_j taps[j] * v_raw[t - 3j]
    for (int i = 0; i < ND_D; i++) ev[i] = 0;
    for (int j = 0; j < ND_ETAPS; j++) {
        int p = t - 3 * j;
        if (p < 0) break;
        const float *vr = ring + (p % ND_ERING) * ND_D;
        const float *tp = E->taps + j * ND_D;
        for (int i = 0; i < ND_D; i++) ev[i] += tp[i] * vr[i];
    }
    // gate: alpha = sigmoid(<rms_unit(x), rms_unit(ek)> / sqrt(768))
    float ux[ND_D], uk[ND_D];
    rms_unit(x, ux, ND_D);
    rms_unit(ek, uk, ND_D);
    float d = 0;
    for (int i = 0; i < ND_D; i++) d += ux[i] * uk[i];
    float alpha = sigmoidf(d / sqrtf((float)ND_D));
    for (int i = 0; i < ND_D; i++) x[i] += alpha * ev[i];
}

// ---------------------------------------------------------------- attention (h = normed input, out = branch output)
static void rope(float *x, int pos) {
    // split-half rotation, freqs = theta^(-2i/48), angle = pos * freq (float32 like JAX)
    for (int i = 0; i < ND_QKD / 2; i++) {
        float f = 1.0f / powf(ND_ROPE_THETA, (float)(2 * i) / (float)ND_QKD);
        float a = (float)pos * f;
        float c = cosf(a), sn = sinf(a);
        float x1 = x[i], x2 = x[i + ND_QKD / 2];
        x[i] = x1 * c - x2 * sn;
        x[i + ND_QKD / 2] = x2 * c + x1 * sn;
    }
}

static void attention(const nd_model *m, nd_state *s, int l, const float *h, float *out) {
    const nd_layer *L = &m->layer[l];
    const int t = s->pos;
    float *ring = s->qkv_ring + (size_t)l * ND_TAPS * ND_QKV;
    float *raw = ring + (t % ND_TAPS) * ND_QKV;               // raw q|k|v of this position
    matvec(&L->q, h, raw, 0, ND_QD);
    matvec(&L->k, h, raw + ND_QD, 0, ND_KD);
    matvec(&L->v, h, raw + ND_QD + ND_KD, 0, ND_VDIM);

    // causal conv over time (3 taps) on q, k, v: z[t] = sum_j taps[j] * raw[t - j]
    float q[ND_QD], k[ND_KD], v[ND_VDIM];
    memset(q, 0, sizeof q);
    memset(k, 0, sizeof k);
    memset(v, 0, sizeof v);
    for (int j = 0; j < ND_TAPS && t - j >= 0; j++) {
        const float *r = ring + ((t - j) % ND_TAPS) * ND_QKV;
        for (int i = 0; i < ND_QD; i++) q[i] += L->q_taps[j * ND_QD + i] * r[i];
        for (int i = 0; i < ND_KD; i++) k[i] += L->k_taps[j * ND_KD + i] * r[ND_QD + i];
        for (int i = 0; i < ND_VDIM; i++) v[i] += L->v_taps[j * ND_VDIM + i] * r[ND_QD + ND_KD + i];
    }
    // per head: ZCRMSNorm (dim 48), then RoPE
    for (int hh = 0; hh < ND_H; hh++) {
        zcrms(q + hh * ND_QKD, L->q_norm, q + hh * ND_QKD, ND_QKD);
        rope(q + hh * ND_QKD, t);
    }
    for (int hh = 0; hh < ND_KVH; hh++) {
        zcrms(k + hh * ND_QKD, L->k_norm, k + hh * ND_QKD, ND_QKD);
        rope(k + hh * ND_QKD, t);
    }
    // append to the KV cache
    float *kc = s->kc + (size_t)l * s->max_ctx * ND_KD;
    float *vc = s->vc + (size_t)l * s->max_ctx * ND_VDIM;
    memcpy(kc + (size_t)t * ND_KD, k, sizeof k);
    memcpy(vc + (size_t)t * ND_VDIM, v, sizeof v);

    // GQA attention over positions 0..t (contexts stay under the 1024 sliding window, so all layers are causal)
    float o[ND_H * ND_VD];
    float *sc = malloc((t + 1) * sizeof(float));
    const float scale = 1.0f / sqrtf((float)ND_QKD);
    for (int hh = 0; hh < ND_H; hh++) {
        int g = hh / (ND_H / ND_KVH);                         // kv head of this query head
        const float *qh = q + hh * ND_QKD;
        float mx = -1e30f;
        for (int p = 0; p <= t; p++) {
            const float *kp = kc + (size_t)p * ND_KD + g * ND_QKD;
            float d = 0;
            for (int i = 0; i < ND_QKD; i++) d += qh[i] * kp[i];
            sc[p] = d * scale;
            mx = fmaxf(mx, sc[p]);
        }
        float sum = 0;
        for (int p = 0; p <= t; p++) {
            sc[p] = expf(sc[p] - mx);
            sum += sc[p];
        }
        float *oh = o + hh * ND_VD;
        for (int i = 0; i < ND_VD; i++) oh[i] = 0;
        for (int p = 0; p <= t; p++) {
            const float *vp = vc + (size_t)p * ND_VDIM + g * ND_VD;
            float w = sc[p] / sum;
            for (int i = 0; i < ND_VD; i++) oh[i] += w * vp[i];
        }
    }
    free(sc);
    // output gate: o *= sigmoid(gate_proj(h)), then out_proj
    float gt[ND_H * ND_VD];
    matvec(&L->gate, h, gt, 0, ND_H * ND_VD);
    for (int i = 0; i < ND_H * ND_VD; i++) o[i] *= sigmoidf(gt[i]);
    matvec(&L->out, o, out, 0, ND_D);
}

// ---------------------------------------------------------------- Hadamard MLP
// kron(z, a, b): z as 32x32 matrix Z, result = A^T Z B   (einsum "ij,ik,jl->kl")
static void kron32(const float *z, const float *a, const float *b, float *out) {
    float t[ND_HB * ND_HB];                  // t = A^T Z : t[k][j] = sum_i a[i][k] z[i][j]
    for (int kk = 0; kk < ND_HB; kk++)
        for (int j = 0; j < ND_HB; j++) {
            float acc = 0;
            for (int i = 0; i < ND_HB; i++) acc += a[i * ND_HB + kk] * z[i * ND_HB + j];
            t[kk * ND_HB + j] = acc;
        }
    for (int kk = 0; kk < ND_HB; kk++)       // out = t B : out[k][l] = sum_j t[k][j] b[j][l]
        for (int ll = 0; ll < ND_HB; ll++) {
            float acc = 0;
            for (int j = 0; j < ND_HB; j++) acc += t[kk * ND_HB + j] * b[j * ND_HB + ll];
            out[kk * ND_HB + ll] = acc;
        }
}

static void hadamard_mlp(const nd_model *m, const nd_layer *L, const float *x, float *out) {
    // condition: cond = 1 + softmax(x @ cond_v) @ cond_u
    float c[ND_COND], mx = -1e30f, sum = 0;
    for (int r = 0; r < ND_COND; r++) {
        float acc = 0;
        for (int i = 0; i < ND_D; i++) acc += L->cond_v[r * ND_D + i] * x[i];
        c[r] = acc;
        mx = fmaxf(mx, acc);
    }
    for (int r = 0; r < ND_COND; r++) {
        c[r] = expf(c[r] - mx);
        sum += c[r];
    }
    for (int r = 0; r < ND_COND; r++) c[r] /= sum;

    float z[ND_HN], y[ND_HN];
    for (int i = 0; i < ND_HN; i++) z[i] = i < ND_D ? L->d1[i] * x[i] : 0.0f;   // pad to 1024, * d1
    kron32(z, L->w[0], L->w[1], y);
    for (int i = 0; i < ND_HN; i++) z[i] = y[m->perm1[i]];                    // permute p1
    for (int i = 0; i < ND_HN; i++) {
        float cond = 1.0f;
        for (int r = 0; r < ND_COND; r++) cond += c[r] * L->cond_u[r * ND_HN + i];
        float a = L->d2[i] * cond * z[i] + L->b2[i];
        z[i] = a * sigmoidf(a);                                                // silu
    }
    kron32(z, L->w[2], L->w[3], y);
    for (int i = 0; i < ND_HN; i++) z[i] = L->d3[i] * y[m->perm2[i]];         // permute p2, * d3
    kron32(z, L->w[4], L->w[5], y);
    for (int i = 0; i < ND_D; i++) out[i] = L->d4[i] * y[i];                  // * d4, first 768
}

// ---------------------------------------------------------------- one block: u -> Block(u)
static void block(const nd_model *m, nd_state *s, int l, float *x) {
    const nd_layer *L = &m->layer[l];
    float h[ND_D], a[ND_D];
    if (L->site >= 0) engram(m, s, L->site, x);
    // attention branch: x += sigmoid(gate) * post_norm(attn(norm(x)))
    zcrms(x, L->attn_norm, h, ND_D);
    attention(m, s, l, h, a);
    zcrms(a, L->post_attn_norm, a, ND_D);
    float g = sigmoidf(L->attn_gate);
    for (int i = 0; i < ND_D; i++) x[i] += g * a[i];
    // MLP branch: x += hadamard(norm(x))
    zcrms(x, L->pre_hada_norm, h, ND_D);
    hadamard_mlp(m, L, h, a);
    for (int i = 0; i < ND_D; i++) x[i] += a[i];
}

// ---------------------------------------------------------------- one token
const float *nd_step(const nd_model *m, nd_state *s, int token) {
    const int t = s->pos;
    if (t >= s->max_ctx) return NULL;
    s->toks[t] = token;

    // embedding * sqrt(768), copied to the 4 lanes
    float st[ND_LANES][ND_D];
    const int8_t *er = m->emb.q + (long)token * ND_D;
    float es = m->emb.s[token] * sqrtf((float)ND_D);
    for (int i = 0; i < ND_D; i++) st[0][i] = (float)er[i] * es;
    for (int n = 1; n < ND_LANES; n++) memcpy(st[n], st[0], sizeof st[0]);

    for (int l = 0; l < ND_L; l++) {
        const nd_layer *L = &m->layer[l];
        const int lane = l % ND_LANES;
        // mHC coefficients from the normed lanes (3072 values): 24 = 4 pre + 4 post + 16 res
        float nx[ND_LANES * ND_D], pr[24];
        rms_unit(&st[0][0], nx, ND_LANES * ND_D);
        matvec(&L->mhc_phi, nx, pr, 0, 24);
        const float *A = L->mhc_a, *B = L->mhc_b;
        float hpre[ND_LANES], hpost[ND_LANES], res[16], hres[16];
        for (int n = 0; n < ND_LANES; n++) {
            hpre[n] = sigmoidf(A[0] * pr[n] + B[n] + (n == lane ? 4.0f : -4.0f));
            hpost[n] = 2.0f * sigmoidf(A[1] * pr[4 + n] + B[4 + n] + (n == lane ? 0.0f : -4.0f));
        }
        for (int i = 0; i < 16; i++) res[i] = A[2] * pr[8 + i] + B[8 + i];
        nd_sinkhorn4(res, hres);

        // block input u = sum_n hpre[n] * lane[n];  y = Block(u) - u
        float u[ND_D], y[ND_D];
        for (int i = 0; i < ND_D; i++) {
            float acc = 0;
            for (int n = 0; n < ND_LANES; n++) acc += hpre[n] * st[n][i];
            u[i] = acc;
        }
        memcpy(y, u, sizeof u);
        block(m, s, l, y);
        for (int i = 0; i < ND_D; i++) y[i] -= u[i];

        // new lanes: lane[i] = sum_j hres[i][j] * lane[j] + hpost[i] * y
        float nw[ND_LANES][ND_D];
        for (int ii = 0; ii < ND_LANES; ii++)
            for (int i = 0; i < ND_D; i++) {
                float acc = 0;
                for (int j = 0; j < ND_LANES; j++) acc += hres[ii * 4 + j] * st[j][i];
                nw[ii][i] = acc + hpost[ii] * y[i];
            }
        memcpy(st, nw, sizeof st);
    }

    // mean of lanes, final norm, tied head
    float xm[ND_D];
    for (int i = 0; i < ND_D; i++) xm[i] = (st[0][i] + st[1][i] + st[2][i] + st[3][i]) * 0.25f;
    zcrms(xm, m->final_norm, xm, ND_D);
    matvec(&m->emb, xm, s->logits, 0, ND_VOCAB);
    s->pos++;
    return s->logits;
}
