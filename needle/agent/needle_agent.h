// needle_agent.h - text in, tool call out: prompt building, prefix cache, greedy decode (CPU or GPU).
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
//
//   nd_agent *a = nd_agent_new("needle3-q8.bin", "phone_tools.json", 1, "spv/dir");   // 1 = GPU
//   char out[4096];
//   nd_agent_run(a, "turn on the flashlight", out, sizeof out, &st);
//   -> out = [{"name":"set_flashlight","arguments":{"on":true}}]      (the text inside <tool_call>)
//
// The tools part of the prompt (~255 tokens) is the same for every query: it is computed once in
// nd_agent_new and kept (snapshot), so a query only costs its own ~10 tokens + the answer.
#pragma once

typedef struct nd_agent nd_agent;

typedef struct {
    int prompt_tokens;        // query tokens fed (after the cached prefix)
    int gen_tokens;           // tokens generated
    double prefill_ms;        // time to feed the query tokens
    double decode_ms;         // time to generate
    double prefix_ms;         // time of the shared prefix (once, in nd_agent_new)
    int prefix_tokens;
} nd_agent_stats;

// use_gpu: 0 CPU, 1 GPU (only when built with ND_GPU). NULL on error.
nd_agent *nd_agent_new(const char *model_path, const char *tools_path, int use_gpu, const char *spv_dir);
void nd_agent_free(nd_agent *a);
const char *nd_agent_backend(const nd_agent *a);   // "cpu" or the GPU name
// run one query. out gets the tool call JSON (the text between <tool_call> and </tool_call>), or "" if
// the model answered without a tool call. raw (optional) gets the whole generated text. Returns 0 = ok.
int nd_agent_run(nd_agent *a, const char *query, char *out, int cap, char *raw, int raw_cap, nd_agent_stats *st);
