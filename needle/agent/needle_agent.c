// needle_agent.c - see needle_agent.h. Same decode as cactus run.generate: greedy, stop at <|im_end|> / EOS.
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "needle.h"
#include "needle_agent.h"
#include "needle_prompt.h"
#ifdef ND_GPU
#include "needle_gpu.h"
#endif

#define MAX_CTX 1024
#define MAX_GEN 96            // a tool call is ~20-50 tokens

struct nd_agent {
    nd_model *m;
    nd_state *s;              // CPU backend (NULL when GPU)
#ifdef ND_GPU
    nd_gpu *g;                // GPU backend
#endif
    nd_snap prefix;           // state after the shared tools prefix
    double prefix_ms;
    int prefix_tokens;
};

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

// one token on the selected backend
static const float *step(nd_agent *a, int tok) {
#ifdef ND_GPU
    if (a->g) return nd_gpu_step(a->g, tok);
#endif
    return nd_step(a->m, a->s, tok);
}

nd_agent *nd_agent_new(const char *model_path, const char *tools_path, int use_gpu, const char *spv_dir) {
    nd_agent *a = calloc(1, sizeof *a);
    a->m = nd_load(model_path);
    char *raw = nd_read_file(tools_path);
    if (!a->m || !raw) {
        fprintf(stderr, "nd_agent: cannot load %s or %s\n", model_path, tools_path);
        free(raw);
        nd_agent_free(a);
        return NULL;
    }
    char *tools = nd_json_minify(raw);
    free(raw);
#ifdef ND_GPU
    if (use_gpu) {
        a->g = nd_gpu_new(a->m, MAX_CTX, spv_dir);
        if (!a->g) {
            free(tools);
            nd_agent_free(a);
            return NULL;
        }
    }
#else
    (void)spv_dir;
    if (use_gpu) fprintf(stderr, "nd_agent: built without GPU, using the CPU\n");
#endif
    if (!use_gpu || 0
#ifdef ND_GPU
        || !a->g
#endif
    )
        a->s = nd_state_new(a->m, MAX_CTX);

    // shared prefix: [BOS] <|im_start|>user\n<tools>...</tools>  -> feed once, keep a snapshot
    int32_t *toks = malloc(MAX_CTX * sizeof(int32_t));
    int n = nd_prompt_head(&a->m->tok, tools, toks, MAX_CTX);
    free(tools);
    double t0 = now_ms();
    for (int i = 0; i < n; i++) step(a, toks[i]);
    a->prefix_ms = now_ms() - t0;
    a->prefix_tokens = n;
    free(toks);
#ifdef ND_GPU
    if (a->g) nd_gpu_snap_save(a->g, &a->prefix);
    else
#endif
        nd_snap_save(a->s, &a->prefix);
    return a;
}

void nd_agent_free(nd_agent *a) {
    if (!a) return;
    nd_snap_free(&a->prefix);
    nd_state_free(a->s);
#ifdef ND_GPU
    nd_gpu_free(a->g);
#endif
    if (a->m) nd_free(a->m);
    free(a);
}

const char *nd_agent_backend(const nd_agent *a) {
#ifdef ND_GPU
    if (a->g) return nd_gpu_name(a->g);
#endif
    (void)a;
    return "cpu";
}

int nd_agent_run(nd_agent *a, const char *query, char *out, int cap, char *raw, int raw_cap, nd_agent_stats *st) {
    nd_agent_stats z = {0};
    if (!st) st = &z;
    memset(st, 0, sizeof *st);
    st->prefix_ms = a->prefix_ms;
    st->prefix_tokens = a->prefix_tokens;
    // 1) back to the state right after the tools prefix
#ifdef ND_GPU
    if (a->g) nd_gpu_snap_load(a->g, &a->prefix);
    else
#endif
        nd_snap_load(a->s, &a->prefix);

    // 2) query tokens: "\n<query><|im_end|>\n<|im_start|>assistant\n"
    int32_t q[512];
    int nq = nd_prompt_query(&a->m->tok, query, q, 512);
    if (a->prefix_tokens + nq + MAX_GEN > MAX_CTX) return 1;
    double t0 = now_ms();
    const float *lg = NULL;
    for (int i = 0; i < nq; i++) lg = step(a, q[i]);
    double t1 = now_ms();
    if (!lg) return 1;

    // 3) greedy decode until <|im_end|> or EOS; keep the text and where <tool_call> ... </tool_call> are
    char text[8192];
    int len = 0, tc_start = -1, tc_end = -1, ng = 0;
    for (; ng < MAX_GEN; ng++) {
        int tok = nd_argmax(lg, ND_VOCAB);
        if (tok == ND_IM_END || tok == ND_EOS) break;
        if (tok == ND_TOOL_CALL) tc_start = -2;               // the JSON starts after this token
        else if (tok == ND_TOOL_CALL_END && tc_end < 0) tc_end = len;
        len = nd_decode_piece(&a->m->tok, tok, text, len, (int)sizeof text - 1);
        if (tc_start == -2) tc_start = len;
        lg = step(a, tok);
        if (!lg) break;
    }
    text[len] = 0;
    double t2 = now_ms();
    st->prompt_tokens = nq;
    st->gen_tokens = ng;
    st->prefill_ms = t1 - t0;
    st->decode_ms = t2 - t1;

    // 4) outputs
    if (raw && raw_cap > 0) snprintf(raw, raw_cap, "%s", text);
    out[0] = 0;
    if (tc_start >= 0) {
        int e = tc_end >= tc_start ? tc_end : len;
        int n = e - tc_start;
        if (n > cap - 1) n = cap - 1;
        memcpy(out, text + tc_start, n);
        out[n] = 0;
        // trim spaces / newlines around the JSON
        int b = 0;
        while (out[b] == ' ' || out[b] == '\n') b++;
        memmove(out, out + b, strlen(out + b) + 1);
        for (int k = (int)strlen(out) - 1; k >= 0 && (out[k] == ' ' || out[k] == '\n'); k--) out[k] = 0;
    }
    return 0;
}
