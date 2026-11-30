// test_golden.c - checks the C tokenizer and forward pass (CPU, and GPU when built with ND_GPU)
// against tests/golden.bin, written by tools/golden.py from the official JAX model (float32).
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
//
//   test_golden <needle3-q8.bin> <golden.bin> <phone_tools.json> [cpu|gpu|both] [spv_dir]
//
// For each case: 1) our prompt tokens == golden prompt tokens   2) feed the prompt, then the golden output
// tokens (teacher forcing); at each step compare our logits with the golden logits: greedy token match,
// max |diff|. With "both": also GPU vs CPU logits.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "needle.h"
#include "needle_prompt.h"
#ifdef ND_GPU
#include "needle_gpu.h"
#endif

static const char *QUERIES[] = {      // same list as tools/golden.py
    "turn on the flashlight", "set an alarm for 7:30 am", "open youtube",
    "set the volume to 40 percent", "call mom",
};

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static float max_abs_diff(const float *a, const float *b, int n) {
    float m = 0;
    for (int i = 0; i < n; i++) m = fmaxf(m, fabsf(a[i] - b[i]));
    return m;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <needle3-q8.bin> <golden.bin> <tools.json> [cpu|gpu|both] [spv_dir]\n", argv[0]);
        return 2;
    }
    const char *mode = argc > 4 ? argv[4] : "cpu";
    int use_cpu = strcmp(mode, "gpu") != 0;
    int use_gpu = strcmp(mode, "cpu") != 0;
#ifndef ND_GPU
    if (use_gpu) {
        fprintf(stderr, "built without GPU\n");
        return 2;
    }
#endif
    nd_model *m = nd_load(argv[1]);
    if (!m) return 1;
    FILE *f = fopen(argv[2], "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", argv[2]);
        return 1;
    }
    char *tools_raw = nd_read_file(argv[3]);
    if (!tools_raw) {
        fprintf(stderr, "cannot open %s\n", argv[3]);
        return 1;
    }
    char *tools = nd_json_minify(tools_raw);

    nd_state *s = use_cpu ? nd_state_new(m, 1024) : NULL;
#ifdef ND_GPU
    nd_gpu *g = NULL;
    if (use_gpu) {
        g = nd_gpu_new(m, 1024, argc > 5 ? argv[5] : ".");
        if (!g) return 1;
    }
#endif
    int ncase;
    if (fread(&ncase, 4, 1, f) != 1) return 1;
    int fails = 0;
    double t_cpu = 0, t_gpu = 0;
    long n_steps = 0;
    for (int c = 0; c < ncase; c++) {
        int np, no;
        if (fread(&np, 4, 1, f) != 1 || fread(&no, 4, 1, f) != 1) return 1;
        int32_t *prompt = malloc(np * 4), *out = malloc(no * 4);
        float *gl = malloc((size_t)no * ND_VOCAB * 4);
        if (fread(prompt, 4, np, f) != (size_t)np || fread(out, 4, no, f) != (size_t)no ||
            fread(gl, 4, (size_t)no * ND_VOCAB, f) != (size_t)no * ND_VOCAB)
            return 1;

        // 1) tokenizer
        int32_t mine[2048];
        int nh = nd_prompt_head(&m->tok, tools, mine, 2048);
        int nq = nd_prompt_query(&m->tok, QUERIES[c], mine + nh, 2048 - nh);
        int tok_ok = (nh + nq == np) && !memcmp(mine, prompt, np * 4);
        if (!tok_ok) {
            fails++;
            printf("case %d: TOKENIZER MISMATCH (ours %d tokens, golden %d)\n", c, nh + nq, np);
            for (int i = 0; i < np && i < nh + nq; i++)
                if (mine[i] != prompt[i]) {
                    printf("  first diff at %d: ours %d golden %d\n", i, mine[i], prompt[i]);
                    break;
                }
        }

        // 2) forward with teacher forcing
        if (s) s->pos = 0;
#ifdef ND_GPU
        if (g) nd_gpu_reset(g);
#endif
        int match_cpu = 0, match_gpu = 0;
        float d_cpu = 0, d_gpu = 0, d_gc = 0;
        for (int i = 0; i < np + no - 1; i++) {
            int tok = i < np ? prompt[i] : out[i - np];
            const float *lc = NULL, *lg = NULL;
            double t0 = now_s();
            if (s) lc = nd_step(m, s, tok);
            double t1 = now_s();
#ifdef ND_GPU
            if (g) lg = nd_gpu_step(g, tok);
#endif
            double t2 = now_s();
            t_cpu += t1 - t0;
            t_gpu += t2 - t1;
            n_steps++;
            if (i < np - 1) continue;        // prompt positions: no golden logits
            const float *ref = gl + (size_t)(i - (np - 1)) * ND_VOCAB;
            int want = out[i - (np - 1)];
            if (lc) {
                match_cpu += nd_argmax(lc, ND_VOCAB) == want;
                d_cpu = fmaxf(d_cpu, max_abs_diff(lc, ref, ND_VOCAB));
            }
            if (lg) {
                match_gpu += nd_argmax(lg, ND_VOCAB) == want;
                d_gpu = fmaxf(d_gpu, max_abs_diff(lg, ref, ND_VOCAB));
            }
            if (lc && lg) d_gc = fmaxf(d_gc, max_abs_diff(lc, lg, ND_VOCAB));
        }
        printf("case %d %-30s prompt %d tok %s | steps %d", c, QUERIES[c], np, tok_ok ? "ok" : "BAD", no);
        if (s) printf(" | cpu: greedy %d/%d maxdiff %.3f", match_cpu, no, d_cpu);
        if (use_gpu) printf(" | gpu: greedy %d/%d maxdiff %.3f", match_gpu, no, d_gpu);
        if (s && use_gpu) printf(" | gpu-cpu %.4f", d_gc);
        printf("\n");
        // pass rule: >= 90% of greedy tokens equal to the float32 JAX model (int8 weights here)
        if (s && match_cpu * 10 < no * 9) fails++;
        if (use_gpu && match_gpu * 10 < no * 9) fails++;
        free(prompt);
        free(out);
        free(gl);
    }
    fclose(f);
    if (s) printf("cpu: %.2f ms / token (%ld tokens)\n", 1e3 * t_cpu / n_steps, n_steps);
    if (use_gpu) printf("gpu: %.2f ms / token (%ld tokens)\n", 1e3 * t_gpu / n_steps, n_steps);
    printf("%s\n", fails ? "FAIL" : "PASS");
    nd_state_free(s);
#ifdef ND_GPU
    nd_gpu_free(g);
#endif
    free(tools);
    free(tools_raw);
    nd_free(m);
    return fails ? 1 : 0;
}
