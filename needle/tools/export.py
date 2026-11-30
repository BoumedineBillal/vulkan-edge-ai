# export.py - converts needle3.safetensors (+ tokenizer.model) to needle3-q8.bin, the file the C engine reads.
# Author: Billal Boumedine - https://github.com/BoumedineBillal
#
# File layout (little endian), all sections 64-byte aligned:
#   header: "NDL3" magic, int32 version, int32 n_tensors, then a table of n_tensors entries:
#           char name[48], int32 kind, int32 rows, int32 cols, int64 offset, int64 nbytes
#   kind 0 = float32 [rows*cols]
#   kind 1 = int8 matrix [rows][cols] + float32 scale[rows]   (one scale per output row, symmetric: w ~ q * s)
#   kind 2 = raw bytes (tokenizer blob)
# Matrices are stored as [out][in] (the transpose of the flax kernel [in][out]), so one output = one row.
# Names: see NAMES below (one per layer with ".<l>" suffix).
#
# Usage (WSL venv):  python export.py <needle3.safetensors> <tokenizer.model> <out.bin>
import struct
import sys

import numpy as np
from safetensors.numpy import load_file
from sentencepiece import sentencepiece_model_pb2 as pb

ALIGN = 64


def q8_rows(w):
    """int8 per-row symmetric quantization of w [rows][cols] (float32)."""
    amax = np.abs(w).max(axis=1)
    s = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / s[:, None]), -127, 127).astype(np.int8)
    return q, s


def tokenizer_blob(path):
    """pieces for the C BPE encoder: int32 n, then per piece: float32 score, int32 type, int32 len, bytes."""
    m = pb.ModelProto()
    m.ParseFromString(open(path, "rb").read())
    out = [struct.pack("<i", len(m.pieces))]
    for p in m.pieces:
        b = p.piece.encode("utf-8")
        out.append(struct.pack("<fii", p.score, p.type, len(b)) + b)
    return b"".join(out)


def main():
    st_path, tok_path, out_path = sys.argv[1:4]
    W = {k: v.astype(np.float32) for k, v in load_file(st_path).items()}
    L = W["stack/mhc_a_pre"].shape[0]
    tensors = []   # (name, kind, rows, cols, payload bytes)

    def f32(name, a):
        a = np.ascontiguousarray(a, np.float32)
        r = a.shape[0] if a.ndim > 1 else 1
        tensors.append((name, 0, r, a.size // r, a.tobytes()))

    def i8(name, w_out_in):
        q, s = q8_rows(np.ascontiguousarray(w_out_in, np.float32))
        tensors.append((name, 1, q.shape[0], q.shape[1], q.tobytes() + s.tobytes()))

    # embedding (also the output head, tied): int8 rows [8192][768]
    i8("emb", W["embedding/embedding"])
    f32("final_norm", W["stack/final_norm/scale"])

    B = "stack/layers/block/"
    for l in range(L):
        # attention projections, transposed to [out][in]
        for n in ("q_proj", "k_proj", "v_proj", "gate_proj", "out_proj"):
            i8(f"{n}.{l}", W[B + f"self_attn/{n}/kernel"][l].T)
        for n in ("q_taps", "k_taps", "v_taps"):
            f32(f"{n}.{l}", W[B + f"self_attn/{n}"][l])            # [3][dim]
        f32(f"q_norm.{l}", W[B + "self_attn/q_norm/scale"][l])
        f32(f"k_norm.{l}", W[B + "self_attn/k_norm/scale"][l])
        f32(f"attn_norm.{l}", W[B + "ZCRMSNorm_0/scale"][l])
        f32(f"post_attn_norm.{l}", W[B + "post_attn_norm/scale"][l])
        f32(f"pre_hada_norm.{l}", W[B + "pre_hada_norm/scale"][l])
        f32(f"attn_gate.{l}", W[B + "attn_gate"][l:l + 1])
        # Hadamard MLP: small, kept in float32
        H = B + "hadamard_mlp/"
        for n in ("d1", "d2", "b2", "d3", "d4", "w1a", "w1b", "w2a", "w2b", "w3a", "w3b"):
            f32(f"{n}.{l}", W[H + n][l])
        f32(f"cond_v.{l}", W[H + "cond_v"][l].T)                    # [8][768]
        f32(f"cond_u.{l}", W[H + "cond_u"][l])                      # [8][1024]
        # mHC: phi matrices joined as [24][3072] (rows 0-3 pre, 4-7 post, 8-23 res), int8
        phi = np.concatenate([W["stack/mhc_phi_pre"][l].T, W["stack/mhc_phi_post"][l].T,
                              W["stack/mhc_phi_res"][l].T], axis=0)
        i8(f"mhc_phi.{l}", phi)
        f32(f"mhc_a.{l}", np.array([W["stack/mhc_a_pre"][l], W["stack/mhc_a_post"][l], W["stack/mhc_a_res"][l]]))
        f32(f"mhc_b.{l}", np.concatenate([W["stack/mhc_b_pre"][l], W["stack/mhc_b_post"][l],
                                          W["stack/mhc_b_res"][l].reshape(-1)]))       # 4 + 4 + 16

    # engram sites: tables [6*18432][128] int8 rows, key/value projections, taps
    s = 0
    while f"engrams_{s}/embedding" in W:
        E = f"engrams_{s}/"
        t = W[E + "embedding"]
        i8(f"eng_table.{s}", t.reshape(-1, t.shape[-1]))
        i8(f"eng_key.{s}", W[E + "key_proj/kernel"].T)
        i8(f"eng_value.{s}", W[E + "value_proj/kernel"].T)
        f32(f"eng_taps.{s}", W[E + "taps"])                          # [4][768]
        s += 1

    # Hadamard permutations (same as architecture._hada_perms, not split)
    for i, seed in enumerate((11, 13)):
        p = np.random.RandomState(seed).permutation(1024).astype(np.int32)
        tensors.append((f"perm{i + 1}", 2, 1, 1024 * 4, p.tobytes()))
    tok = tokenizer_blob(tok_path)
    tensors.append(("tokenizer", 2, 1, len(tok), tok))

    # write: header + table, then payloads at aligned offsets
    entry = struct.Struct("<48siiiqq")
    off = (12 + entry.size * len(tensors) + ALIGN - 1) // ALIGN * ALIGN
    table, offs = [], []
    for name, kind, r, c, data in tensors:
        offs.append(off)
        table.append(entry.pack(name.encode(), kind, r, c, off, len(data)))
        off = (off + len(data) + ALIGN - 1) // ALIGN * ALIGN
    with open(out_path, "wb") as f:
        f.write(b"NDL3" + struct.pack("<ii", 1, len(tensors)) + b"".join(table))
        for (name, kind, r, c, data), o in zip(tensors, offs):
            f.seek(o)
            f.write(data)
        f.truncate(off)
    print(f"wrote {out_path}: {len(tensors)} tensors, {off / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
