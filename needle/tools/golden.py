# golden.py - runs the official JAX Needle 3 (cactus-compute) in float32 and saves golden data for the C engine.
# Author: Billal Boumedine - https://github.com/BoumedineBillal
#
# For each query: the prompt tokens, the greedy output tokens and the logits of every output step.
# Output: needle/tests/golden.bin  (read by apps/test_golden.c)
#   int32 n_cases
#   per case: int32 n_prompt, int32 n_out, int32 prompt[n_prompt], int32 out[n_out], float32 logits[n_out][8192]
# Also prints the decoded text (to check the model works at all).
#
# Usage (WSL venv):  python golden.py <needle3.safetensors> <tokenizer.model> <tools.json> <out.bin>
import json
import struct
import sys

import numpy as np
import jax
import jax.numpy as jnp
import sentencepiece as spm

from cactus.model.architecture import SimpleAttentionNetwork
from cactus.model.run import load_checkpoint

QUERIES = [
    "turn on the flashlight",
    "set an alarm for 7:30 am",
    "open youtube",
    "set the volume to 40 percent",
    "call mom",
]
BOS, EOS = 2, 1
MAX_NEW = 48


def prompt_ids(sp, tools_json, query):
    # same as finetune.render_example + run.generate: BOS + encode(head) + encode(turn), no system text
    head = "<|im_start|>user\n<tools>" + tools_json + "</tools>"
    turn = "\n" + query + "<|im_end|>\n<|im_start|>assistant\n"
    return [BOS] + sp.Encode(head) + sp.Encode(turn)


def main():
    ckpt, tok_path, tools_path, out_path = sys.argv[1:5]
    params, config = load_checkpoint(ckpt)
    config.dtype = "float32"                     # full precision reference (the checkpoint is fp16)
    params = jax.tree.map(lambda a: jnp.asarray(a, jnp.float32), params)
    model = SimpleAttentionNetwork(config)
    sp = spm.SentencePieceProcessor()
    sp.Load(tok_path)
    tools_json = json.dumps(json.load(open(tools_path)), separators=(",", ":"), ensure_ascii=False)

    fwd = jax.jit(lambda p, t: model.apply({"params": p}, t))
    cases = []
    for q in QUERIES:
        ids = prompt_ids(sp, tools_json, q)
        n0 = len(ids)
        buf_len = (n0 + MAX_NEW + 63) // 64 * 64           # fixed size: one jit compile per size
        out, logs = [], []
        buf = np.zeros((1, buf_len), np.int32)
        buf[0, :n0] = ids
        for pos in range(n0 - 1, n0 - 1 + MAX_NEW):
            lg = np.asarray(fwd(params, jnp.asarray(buf))[0, pos], np.float32)
            nt = int(np.argmax(lg))
            logs.append(lg)
            out.append(nt)
            if nt == EOS:
                break
            buf[0, pos + 1] = nt
        print(f"{q!r} ({n0} prompt tokens) -> {sp.Decode([t for t in out if t != EOS])!r}", flush=True)
        cases.append((ids, out, np.stack(logs)))

    with open(out_path, "wb") as f:
        f.write(struct.pack("<i", len(cases)))
        for ids, out, lg in cases:
            f.write(struct.pack("<ii", len(ids), len(out)))
            f.write(np.asarray(ids, "<i4").tobytes())
            f.write(np.asarray(out, "<i4").tobytes())
            f.write(lg.astype("<f4").tobytes())
    print("wrote", out_path)


if __name__ == "__main__":
    main()
