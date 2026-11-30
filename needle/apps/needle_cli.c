// needle_cli.c - command line Needle 3: text -> tool call JSON, on the CPU or the phone GPU.
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
//
//   needle_cli <needle3-q8.bin> <tools.json> <cpu|gpu> <spv_dir> ["query" ...]
// With no query on the command line, reads one query per line from stdin (empty line or EOF = quit).
// Prints one JSON line per query:
//   {"query":"open youtube","tool_call":[{"name":"open_app","arguments":{"app":"youtube"}}],
//    "backend":"Mali-G52","prefill_ms":...,"decode_ms":...,"gen_tokens":...}
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "needle_agent.h"

// print s as a JSON string (escape quotes, backslashes and control chars)
static void json_str(const char *s) {
    putchar('"');
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') printf("\\%c", *s);
        else if (*s == '\n') printf("\\n");
        else if ((unsigned char)*s < 0x20) printf("\\u%04x", *s);
        else putchar(*s);
    }
    putchar('"');
}

static void run(nd_agent *a, const char *query, int verbose) {
    char out[4096], raw[8192];
    nd_agent_stats st;
    if (nd_agent_run(a, query, out, sizeof out, raw, sizeof raw, &st)) {
        printf("{\"query\":");
        json_str(query);
        printf(",\"error\":\"too long\"}\n");
        return;
    }
    printf("{\"query\":");
    json_str(query);
    // the tool call is already JSON (a list of calls): print it as is, null when there is none
    printf(",\"tool_call\":%s", out[0] ? out : "null");
    printf(",\"backend\":");
    json_str(nd_agent_backend(a));
    printf(",\"query_tokens\":%d,\"prefill_ms\":%.1f,\"gen_tokens\":%d,\"decode_ms\":%.1f,\"ms_per_token\":%.1f",
           st.prompt_tokens, st.prefill_ms, st.gen_tokens, st.decode_ms,
           st.gen_tokens ? st.decode_ms / st.gen_tokens : 0.0);
    if (verbose) {
        printf(",\"raw\":");
        json_str(raw);
    }
    printf("}\n");
    fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <needle3-q8.bin> <tools.json> <cpu|gpu> <spv_dir> [\"query\" ...]\n", argv[0]);
        return 2;
    }
    int use_gpu = strcmp(argv[3], "gpu") == 0;
    int verbose = getenv("ND_RAW") != NULL;                 // ND_RAW=1: also print the whole generated text
    nd_agent *a = nd_agent_new(argv[1], argv[2], use_gpu, argv[4]);
    if (!a) return 1;
    nd_agent_stats st;
    char dummy[8];
    nd_agent_run(a, "hi", dummy, sizeof dummy, NULL, 0, &st);   // warm-up (first submit is slower)
    fprintf(stderr, "backend %s, tools prefix %d tokens in %.0f ms (cached)\n", nd_agent_backend(a),
            st.prefix_tokens, st.prefix_ms);
    if (argc > 5) {
        for (int i = 5; i < argc; i++) run(a, argv[i], verbose);
    } else {
        char line[1024];
        while (fgets(line, sizeof line, stdin)) {
            line[strcspn(line, "\r\n")] = 0;
            if (!line[0]) break;
            run(a, line, verbose);
        }
    }
    nd_agent_free(a);
    return 0;
}
