// prompt.c - builds Needle 3 prompts (same tokens as cactus finetune.render_example + run.generate).
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
//
// prompt = [BOS] + encode("<|im_start|>user\n<tools>" + tools_json + "</tools>")      <- same for every query
//                + encode("\n" + query + "<|im_end|>\n<|im_start|>assistant\n")       <- the query part
// The two parts are encoded separately (like the Python code), so the first part can be computed once
// and kept (prefix cache). tools_json is compact JSON (json.dumps separators (",", ":")).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "needle.h"
#include "needle_prompt.h"

char *nd_json_minify(const char *in) {
    // drop whitespace outside strings: gives json.dumps(..., separators=(",", ":")) for plain files
    size_t n = strlen(in);
    char *o = malloc(n + 1);
    size_t k = 0;
    int str = 0, esc = 0;
    for (size_t i = 0; i < n; i++) {
        char c = in[i];
        if (str) {
            o[k++] = c;
            if (esc) esc = 0;
            else if (c == '\\') esc = 1;
            else if (c == '"') str = 0;
        } else if (c == '"') {
            o[k++] = c;
            str = 1;
        } else if (c != ' ' && c != '\n' && c != '\r' && c != '\t') {
            o[k++] = c;
        }
    }
    o[k] = 0;
    return o;
}

char *nd_read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1);
    if (fread(b, 1, n, f) != (size_t)n) n = 0;
    b[n] = 0;
    fclose(f);
    return b;
}

int nd_prompt_head(const nd_tok *t, const char *tools_json, int32_t *out, int max_out) {
    size_t n = strlen(tools_json) + 64;
    char *s = malloc(n);
    snprintf(s, n, "<|im_start|>user\n<tools>%s</tools>", tools_json);
    out[0] = ND_BOS;
    int k = 1 + nd_encode(t, s, out + 1, max_out - 1);
    free(s);
    return k;
}

int nd_prompt_query(const nd_tok *t, const char *query, int32_t *out, int max_out) {
    size_t n = strlen(query) + 64;
    char *s = malloc(n);
    snprintf(s, n, "\n%s<|im_end|>\n<|im_start|>assistant\n", query);
    int k = nd_encode(t, s, out, max_out);
    free(s);
    return k;
}
