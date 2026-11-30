// model.c - loads needle3-q8.bin (made by tools/export.py): tensor table, weights, tokenizer.
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
//
// The file is mapped read-only (mmap): weights are used in place, nothing is copied.
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "needle.h"

// one entry of the tensor table: struct "<48siiiqq" in export.py (76 bytes, packed)
#define ENTRY_SIZE 76

static int entry_count(const nd_model *m) {
    int n;
    memcpy(&n, (const char *)m->file + 8, 4);
    return n;
}

const void *nd_tensor(const nd_model *m, const char *name, int *kind, int *rows, int *cols) {
    const char *base = (const char *)m->file;
    int n = entry_count(m);
    for (int i = 0; i < n; i++) {
        const char *e = base + 12 + (long)i * ENTRY_SIZE;
        if (strncmp(e, name, 48) != 0) continue;           // names are zero padded to 48 bytes
        int k, r, c;
        long long off;
        memcpy(&k, e + 48, 4);
        memcpy(&r, e + 52, 4);
        memcpy(&c, e + 56, 4);
        memcpy(&off, e + 60, 8);
        if (kind) *kind = k;
        if (rows) *rows = r;
        if (cols) *cols = c;
        return base + off;
    }
    return NULL;
}

// ---------------------------------------------------------------- typed getters (print what is missing)
static int g_missing;   // count of missing tensors (load fails if > 0)

static const float *get_f32(const nd_model *m, const char *name) {
    int kind;
    const void *p = nd_tensor(m, name, &kind, NULL, NULL);
    if (!p || kind != 0) {
        fprintf(stderr, "needle: missing f32 tensor %s\n", name);
        g_missing++;
        return NULL;
    }
    return (const float *)p;
}

static nd_mat get_i8(const nd_model *m, const char *name) {
    nd_mat w = {0};
    int kind, r, c;
    const void *p = nd_tensor(m, name, &kind, &r, &c);
    if (!p || kind != 1) {
        fprintf(stderr, "needle: missing int8 tensor %s\n", name);
        g_missing++;
        return w;
    }
    w.q = (const int8_t *)p;
    w.s = (const float *)((const char *)p + (long)r * c);   // scales follow the int8 rows
    w.rows = r;
    w.cols = c;
    return w;
}

static const void *get_raw(const nd_model *m, const char *name) {
    int kind;
    const void *p = nd_tensor(m, name, &kind, NULL, NULL);
    if (!p || kind != 2) {
        fprintf(stderr, "needle: missing raw tensor %s\n", name);
        g_missing++;
        return NULL;
    }
    return p;
}

// ---------------------------------------------------------------- tokenizer table
static unsigned hash_bytes(const char *s, int n) {
    unsigned h = 2166136261u;                // FNV-1a
    for (int i = 0; i < n; i++) h = (h ^ (unsigned char)s[i]) * 16777619u;
    return h;
}

static int tok_load(nd_tok *t, const unsigned char *blob) {
    memcpy(&t->n, blob, 4);
    const unsigned char *p = blob + 4;
    t->piece = calloc(t->n, sizeof(char *));
    t->len = calloc(t->n, sizeof(int));
    t->score = calloc(t->n, sizeof(float));
    t->type = calloc(t->n, sizeof(int));
    int hsize = 1;
    while (hsize < t->n * 2) hsize <<= 1;    // load factor <= 0.5
    t->hmask = hsize - 1;
    t->hash = malloc(hsize * sizeof(int));
    if (!t->piece || !t->len || !t->score || !t->type || !t->hash) return -1;
    memset(t->hash, 0xff, hsize * sizeof(int));          // -1 = empty slot
    for (int i = 0; i < 256; i++) t->byte_id[i] = -1;
    for (int i = 0; i < t->n; i++) {
        memcpy(&t->score[i], p, 4);
        memcpy(&t->type[i], p + 4, 4);
        memcpy(&t->len[i], p + 8, 4);
        p += 12;
        t->piece[i] = malloc(t->len[i] + 1);
        memcpy(t->piece[i], p, t->len[i]);
        t->piece[i][t->len[i]] = 0;
        p += t->len[i];
        // byte pieces "<0xAB>": remember them for the byte fallback
        if (t->type[i] == 6 && t->len[i] == 6) t->byte_id[strtol(t->piece[i] + 3, NULL, 16) & 255] = i;
        // insert into the hash table (first id wins on duplicates)
        unsigned h = hash_bytes(t->piece[i], t->len[i]) & t->hmask;
        while (t->hash[h] >= 0) {
            int j = t->hash[h];
            if (t->len[j] == t->len[i] && !memcmp(t->piece[j], t->piece[i], t->len[i])) break;
            h = (h + 1) & t->hmask;
        }
        if (t->hash[h] < 0) t->hash[h] = i;
    }
    return 0;
}

static void tok_free(nd_tok *t) {
    if (t->piece)
        for (int i = 0; i < t->n; i++) free(t->piece[i]);
    free(t->piece);
    free(t->len);
    free(t->score);
    free(t->type);
    free(t->hash);
}

// ---------------------------------------------------------------- load
nd_model *nd_load(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "needle: cannot open %s\n", path);
        return NULL;
    }
    struct stat st;
    fstat(fd, &st);
    void *map = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED || st.st_size < 12 || memcmp(map, "NDL3", 4) != 0) {
        fprintf(stderr, "needle: %s is not a NDL3 file\n", path);
        if (map != MAP_FAILED) munmap(map, st.st_size);
        return NULL;
    }
    nd_model *m = calloc(1, sizeof(nd_model));
    m->file = map;
    m->file_size = st.st_size;
    g_missing = 0;

    char nm[64];
    m->emb = get_i8(m, "emb");
    m->final_norm = get_f32(m, "final_norm");
    static const char *wn[6] = {"w1a", "w1b", "w2a", "w2b", "w3a", "w3b"};
    static const int sites[ND_SITES] = {3, 7, 11, 15, 19};     // engram layers of Needle 3
    for (int l = 0; l < ND_L; l++) {
        nd_layer *L = &m->layer[l];
#define I8(field, n) (snprintf(nm, sizeof nm, n ".%d", l), L->field = get_i8(m, nm))
#define F32(field, n) (snprintf(nm, sizeof nm, n ".%d", l), L->field = get_f32(m, nm))
        I8(q, "q_proj");
        I8(k, "k_proj");
        I8(v, "v_proj");
        I8(gate, "gate_proj");
        I8(out, "out_proj");
        F32(q_taps, "q_taps");
        F32(k_taps, "k_taps");
        F32(v_taps, "v_taps");
        F32(q_norm, "q_norm");
        F32(k_norm, "k_norm");
        F32(attn_norm, "attn_norm");
        F32(post_attn_norm, "post_attn_norm");
        F32(pre_hada_norm, "pre_hada_norm");
        F32(d1, "d1");
        F32(d2, "d2");
        F32(b2, "b2");
        F32(d3, "d3");
        F32(d4, "d4");
        F32(cond_v, "cond_v");
        F32(cond_u, "cond_u");
        I8(mhc_phi, "mhc_phi");
        F32(mhc_a, "mhc_a");
        F32(mhc_b, "mhc_b");
#undef I8
#undef F32
        for (int i = 0; i < 6; i++) {
            snprintf(nm, sizeof nm, "%s.%d", wn[i], l);
            L->w[i] = get_f32(m, nm);
        }
        snprintf(nm, sizeof nm, "attn_gate.%d", l);
        const float *g = get_f32(m, nm);
        L->attn_gate = g ? g[0] : 0.0f;
        L->site = -1;
        for (int s = 0; s < ND_SITES; s++)
            if (sites[s] == l) L->site = s;
    }
    for (int s = 0; s < ND_SITES; s++) {
        snprintf(nm, sizeof nm, "eng_table.%d", s);
        m->eng[s].table = get_i8(m, nm);
        snprintf(nm, sizeof nm, "eng_key.%d", s);
        m->eng[s].key = get_i8(m, nm);
        snprintf(nm, sizeof nm, "eng_value.%d", s);
        m->eng[s].value = get_i8(m, nm);
        snprintf(nm, sizeof nm, "eng_taps.%d", s);
        m->eng[s].taps = get_f32(m, nm);
    }
    m->perm1 = get_raw(m, "perm1");
    m->perm2 = get_raw(m, "perm2");
    const void *tb = get_raw(m, "tokenizer");
    if (g_missing || !tb || tok_load(&m->tok, tb) != 0) {
        nd_free(m);
        return NULL;
    }
    return m;
}

void nd_free(nd_model *m) {
    if (!m) return;
    tok_free(&m->tok);
    if (m->file) munmap(m->file, m->file_size);
    free(m);
}
