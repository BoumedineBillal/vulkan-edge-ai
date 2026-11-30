// needle_prompt.h - prompt building helpers for Needle 3 (see prompt.c).
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "needle.h"

#define ND_IM_END 5        // <|im_end|>: end of the assistant turn
#define ND_TOOL_CALL 10    // <tool_call>
#define ND_TOOL_CALL_END 11   // </tool_call>

char *nd_read_file(const char *path);          // whole file as a string (malloc), NULL on error
char *nd_json_minify(const char *json);        // compact JSON (malloc)
// [BOS] + tokens of "<|im_start|>user\n<tools>...</tools>" ; returns count
int nd_prompt_head(const nd_tok *t, const char *tools_json, int32_t *out, int max_out);
// tokens of "\n<query><|im_end|>\n<|im_start|>assistant\n" ; returns count
int nd_prompt_query(const nd_tok *t, const char *query, int32_t *out, int max_out);
