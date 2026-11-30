// tokenizer.c - SentencePiece BPE encoder / decoder for Needle 3 (same output as sentencepiece's Encode).
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
//
// Needle 3's tokenizer.model: BPE, identity normalizer, no dummy prefix, spaces -> "▁" (U+2581),
// byte fallback (<0xXX> pieces). Steps (as in sentencepiece bpe_model.cc):
//   1. replace ' ' by "▁"
//   2. split into symbols: a user-defined piece (like <|im_end|>) if one starts here (longest), else one utf-8 char
//   3. repeat: merge the adjacent pair whose joined text is a piece with the best score (leftmost on ties);
//      user-defined symbols never merge
//   4. each symbol -> its id, or its bytes as <0xXX> pieces if it is not in the vocab
#include <stdlib.h>
#include <string.h>

#include "needle.h"

#define T_NORMAL 1
#define T_USER 4

static int find_piece(const nd_tok *t, const char *s, int n) {
    unsigned h = 2166136261u;                // FNV-1a (same as model.c)
    for (int i = 0; i < n; i++) h = (h ^ (unsigned char)s[i]) * 16777619u;
    h &= t->hmask;
    while (t->hash[h] >= 0) {
        int j = t->hash[h];
        if (t->len[j] == n && !memcmp(t->piece[j], s, n)) return j;
        h = (h + 1) & t->hmask;
    }
    return -1;
}

static int utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 6) return 2;
    if ((c >> 4) == 14) return 3;
    if ((c >> 3) == 30) return 4;
    return 1;                                // broken byte: one by one
}

typedef struct {
    int start, len;                          // bytes in the normalized text
    int frozen;                              // user-defined piece: never merged
} sym;

int nd_encode(const nd_tok *t, const char *text, int32_t *out, int max_out) {
    // 1. normalize: ' ' -> E2 96 81
    int tl = (int)strlen(text);
    char *s = malloc(tl * 3 + 1);
    int n = 0;
    for (int i = 0; i < tl; i++) {
        if (text[i] == ' ') {
            s[n++] = (char)0xE2;
            s[n++] = (char)0x96;
            s[n++] = (char)0x81;
        } else {
            s[n++] = text[i];
        }
    }
    s[n] = 0;

    // 2. split into symbols (user-defined pieces first, longest match)
    sym *y = malloc((n + 1) * sizeof(sym));
    int ny = 0;
    for (int i = 0; i < n;) {
        int best = 0;
        for (int id = 0; id < t->n; id++)    // 24 user pieces: a plain scan is fast enough
            if (t->type[id] == T_USER && t->len[id] > best && t->len[id] <= n - i &&
                !memcmp(s + i, t->piece[id], t->len[id]))
                best = t->len[id];
        if (best) {
            y[ny++] = (sym){i, best, 1};
            i += best;
        } else {
            int l = utf8_len((unsigned char)s[i]);
            if (l > n - i) l = n - i;
            y[ny++] = (sym){i, l, 0};
            i += l;
        }
    }

    // 3. BPE merges: best score first, leftmost on ties
    for (;;) {
        int bi = -1;
        float bs = 0;
        for (int i = 0; i + 1 < ny; i++) {
            if (y[i].frozen || y[i + 1].frozen) continue;
            int id = find_piece(t, s + y[i].start, y[i].len + y[i + 1].len);   // symbols are contiguous
            if (id < 0 || (t->type[id] != T_NORMAL && t->type[id] != T_USER)) continue;
            if (bi < 0 || t->score[id] > bs) {
                bi = i;
                bs = t->score[id];
            }
        }
        if (bi < 0) break;
        y[bi].len += y[bi + 1].len;
        memmove(&y[bi + 1], &y[bi + 2], (ny - bi - 2) * sizeof(sym));
        ny--;
    }

    // 4. ids (byte fallback for unknown symbols)
    int no = 0;
    for (int i = 0; i < ny && no < max_out; i++) {
        int id = find_piece(t, s + y[i].start, y[i].len);
        if (id >= 0 && (t->type[id] == T_NORMAL || t->type[id] == T_USER)) {
            out[no++] = id;
        } else {
            for (int b = 0; b < y[i].len && no < max_out; b++)
                out[no++] = t->byte_id[(unsigned char)s[y[i].start + b]];
        }
    }
    free(y);
    free(s);
    return no;
}

int nd_decode_piece(const nd_tok *t, int id, char *buf, int len, int cap) {
    if (id < 0 || id >= t->n) return len;
    int ty = t->type[id];
    if (ty == 3 || ty == 2) return len;      // control / unknown: no text
    if (ty == 6) {                           // byte piece
        int b = (int)strtol(t->piece[id] + 3, NULL, 16);
        if (len < cap) buf[len++] = (char)b;
        return len;
    }
    const char *p = t->piece[id];
    for (int i = 0; i < t->len[id];) {       // "▁" -> ' '
        if (i + 2 < t->len[id] && (unsigned char)p[i] == 0xE2 && (unsigned char)p[i + 1] == 0x96 &&
            (unsigned char)p[i + 2] == 0x81) {
            if (len < cap) buf[len++] = ' ';
            i += 3;
        } else {
            if (len < cap) buf[len++] = p[i];
            i++;
        }
    }
    return len;
}

int nd_argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[b]) b = i;
    return b;
}
