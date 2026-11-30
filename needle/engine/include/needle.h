// needle.h - Needle 3 (Cactus-Compute, 121M decoder-only tool-calling model) in plain C.
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
//
// One token at a time (incremental decode with a KV cache). The same step also runs on the GPU
// (../gpu/needle_gpu.h); this CPU version is the reference the GPU is checked against.
//
//   nd_model *m = nd_load("needle3-q8.bin");          // weights + tokenizer (made by tools/export.py)
//   nd_state *s = nd_state_new(m, 1024);              // caches for up to 1024 tokens
//   const float *logits = nd_step(m, s, token);       // feed one token, get the next-token logits [8192]
#pragma once
#include <stdint.h>

// ---------------------------------------------------------------- model sizes (Needle 3)
#define ND_D        768     // d_model
#define ND_L        20      // layers
#define ND_H        12      // query heads
#define ND_KVH      2       // key/value heads (GQA: 6 query heads per kv head)
#define ND_QKD      48      // q/k head dim
#define ND_VD       64      // v head dim
#define ND_QD       (ND_H * ND_QKD)      // 576
#define ND_KD       (ND_KVH * ND_QKD)    // 96
#define ND_VDIM     (ND_KVH * ND_VD)     // 128
#define ND_QKV      (ND_QD + ND_KD + ND_VDIM)   // 800 = raw q|k|v of one position
#define ND_VOCAB    8192
#define ND_LANES    4       // mHC streams
#define ND_TAPS     3       // causal conv taps on q, k, v
#define ND_HN       1024    // Hadamard MLP width (d_model padded to a power of 2)
#define ND_HB       32      // Hadamard Kronecker block (1024 = 32 x 32)
#define ND_COND     8       // Hadamard condition rank
#define ND_SITES    5       // engram sites
#define ND_ETAB     6       // engram tables per site (orders 2,3 x 3 heads)
#define ND_ESLOTS   18432   // rows per engram table
#define ND_ESUB     128     // engram row size (6 x 128 = 768)
#define ND_ETAPS    4       // engram value conv taps (dilation 3)
#define ND_ERING    10      // positions of engram value kept (t, t-3, t-6, t-9)
#define ND_SW       1024    // sliding window of the local layers (contexts here stay <= 1024: all causal)
#define ND_ROPE_THETA 100000.0f

#define ND_PAD 0
#define ND_EOS 1
#define ND_BOS 2

// ---------------------------------------------------------------- weights
// int8 matrix [rows][cols] with one float scale per row: w[r][c] ~ q[r][c] * s[r]
typedef struct {
    const int8_t *q;
    const float *s;
    int rows, cols;
} nd_mat;

typedef struct {
    nd_mat q, k, v, gate, out;            // attention projections [out][in]
    const float *q_taps, *k_taps, *v_taps;   // [3][dim] causal conv taps
    const float *q_norm, *k_norm;         // [48] per-head ZCRMSNorm scales
    const float *attn_norm, *post_attn_norm, *pre_hada_norm;   // [768]
    float attn_gate;                      // raw value: sigmoid(attn_gate) scales the attention branch
    const float *d1, *d2, *b2, *d3, *d4;  // Hadamard MLP diagonals / bias [1024]
    const float *w[6];                    // w1a w1b w2a w2b w3a w3b [32][32]
    const float *cond_v;                  // [8][768]
    const float *cond_u;                  // [8][1024]
    nd_mat mhc_phi;                       // [24][3072]: rows 0-3 pre, 4-7 post, 8-23 res
    const float *mhc_a;                   // [3] a_pre a_post a_res
    const float *mhc_b;                   // [24] b_pre[4] b_post[4] b_res[16]
    int site;                             // engram site index of this layer, -1 = none
} nd_layer;

typedef struct {
    nd_mat table;                         // [6*18432][128]
    nd_mat key, value;                    // [768][768]
    const float *taps;                    // [4][768]
} nd_engram;

typedef struct {
    int n;                                // pieces
    char **piece;                         // utf-8 text of each piece
    int *len;
    float *score;
    int *type;                            // 1 normal, 2 unk, 3 control, 4 user-defined, 6 byte
    int *hash;                            // open-addressing table piece -> id (size hmask+1), -1 = empty
    int hmask;
    int byte_id[256];                     // <0xXX> pieces (byte fallback)
} nd_tok;

typedef struct nd_model {
    void *file;                           // the whole weight file in memory
    long file_size;
    nd_mat emb;                           // [8192][768] embedding = output head (tied)
    const float *final_norm;
    nd_layer layer[ND_L];
    nd_engram eng[ND_SITES];
    const int32_t *perm1, *perm2;         // Hadamard permutations [1024]
    nd_tok tok;
} nd_model;

nd_model *nd_load(const char *path);      // NULL on error
void nd_free(nd_model *m);
// find a tensor of the weight file by name (kind/rows/cols out, may be NULL); NULL if missing
const void *nd_tensor(const nd_model *m, const char *name, int *kind, int *rows, int *cols);

// ---------------------------------------------------------------- state (caches)
typedef struct {
    int pos;                              // tokens fed so far
    int max_ctx;
    int32_t *toks;                        // [max_ctx] tokens fed (engram hashes look back 2)
    float *kc, *vc;                       // [L][max_ctx][96], [L][max_ctx][128]: k after norm+rope, v
    float *qkv_ring;                      // [L][3][800] raw q|k|v of the last 3 positions (slot = pos % 3)
    float *eng_ring;                      // [S][10][768] raw engram value of the last 10 positions (slot = pos % 10)
    float logits[ND_VOCAB];
} nd_state;

nd_state *nd_state_new(const nd_model *m, int max_ctx);
void nd_state_free(nd_state *s);
// snapshot of a state's small parts (rings, tokens, pos): to restart many queries after one shared prefix.
// The KV cache rows < pos are never written again by later positions, so they need no copy.
typedef struct {
    int pos;
    int32_t *toks;
    float *qkv_ring, *eng_ring;
} nd_snap;
void nd_snap_save(const nd_state *s, nd_snap *sn);
void nd_snap_load(nd_state *s, const nd_snap *sn);
void nd_snap_free(nd_snap *sn);

// feed one token at position s->pos (then pos++), return the logits of the next token (s->logits)
const float *nd_step(const nd_model *m, nd_state *s, int token);

// ---------------------------------------------------------------- tokenizer (SentencePiece BPE, byte fallback)
int nd_encode(const nd_tok *t, const char *text, int32_t *out, int max_out);   // number of ids
// append the text of one id to buf (bytes), return new length
int nd_decode_piece(const nd_tok *t, int id, char *buf, int len, int cap);
int nd_argmax(const float *x, int n);

// ---------------------------------------------------------------- small math shared with the GPU code
void nd_engram_index(const int32_t *toks, int pos, int idx[ND_ETAB], int ok[ND_ETAB]);   // rows to fetch
void nd_sinkhorn4(const float in[16], float out[16]);                                  // 20 iterations
