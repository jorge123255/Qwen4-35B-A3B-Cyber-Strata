#!/usr/bin/env python3
"""qwen4_split_gguf.py plus llama.cpp split-shard follow.

Cyber Q8_0 (and other HF 50 GB splits) put trunk tensors in 00001 and 00002.
The stock splitter only opens shard 1, so layers 24-39 never reach iq_pack.
"""
from __future__ import annotations

import argparse
import re
import sys
import os
from pathlib import Path

import numpy as np

def control_tools() -> Path:
    env = os.environ.get("STRATA_CONTROL")
    if env:
        p = Path(env) / "tools"
        if (p / "qwen4_split_gguf.py").is_file():
            return p
    home = Path.home() / ".local/share/strata/components/control"
    if home.is_dir():
        cands = sorted(home.iterdir(), reverse=True)
        for c in cands:
            p = c / "tools"
            if (p / "qwen4_split_gguf.py").is_file():
                return p
    raise SystemExit("set STRATA_CONTROL to a Strata Control tree that has tools/qwen4_split_gguf.py")

HERE = control_tools()
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()

# Reuse the stock splitter's helpers by executing the file's function defs.
import qwen4_split_gguf as stock  # noqa: E402


def sibling_shards(shard1: Path) -> list[Path]:
    name = shard1.name
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", name)
    if not m:
        return [shard1]
    idx, total = int(m.group(1)), int(m.group(2))
    if idx != 1 or total < 2:
        return [shard1]
    out = [shard1]
    prefix = name[: m.start()]
    for i in range(2, total + 1):
        p = shard1.with_name(f"{prefix}-{i:05d}-of-{total:05d}.gguf")
        if not p.is_file():
            raise SystemExit(f"missing split shard {p}")
        out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="shard 1 of a qwen4exp GGUF")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iq1s-as-iq1m", action="store_true")
    a = ap.parse_args()
    src = Path(a.gguf)
    shards = sibling_shards(src)
    readers = [gguf.GGUFReader(str(p)) for p in shards]
    r = readers[0]
    meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    arch = meta.get("general.architecture")
    if arch != "qwen4exp":
        print("this is %r, not a qwen4exp file" % (arch,))
        return 1
    pfx = "qwen4exp."
    block_count = int(meta[pfx + "block_count"])
    n_mtp = int(meta.get(pfx + "nextn_predict_layers", 0) or 0)
    trunk = block_count - n_mtp
    print("shards %d, tensors %d, block_count %d, mtp %d, trunk %d"
          % (len(shards), sum(len(x.tensors) for x in readers), block_count, n_mtp, trunk), flush=True)
    if n_mtp <= 0:
        print("the file has no in-file MTP block (block_count %d); nothing to cut" % block_count)
    splits = stock.merged_splits(meta)
    drop_prefix = "blk.%d." % trunk

    w = gguf.GGUFWriter(a.out, arch="qwen4exp")
    w.data_alignment = r.alignment
    written = transcoded = kept_iq1s = 0
    for key, f in r.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("split."):
            continue
        vtype = gguf.GGUFValueType(f.types[0])
        subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
        val = f.contents()
        if key == pfx + "block_count":
            val = trunk
        elif key == pfx + "nextn_predict_layers":
            continue
        elif key in (pfx + "attention.compress_ratios", pfx + "attention.recurrent_layers"):
            val = list(val)[:trunk]
        w.add_key_value(key, val, vtype, subtype)

    for reader, path in zip(readers, shards):
        print("reading", path.name, "n=", len(reader.tensors), flush=True)
        for t in reader.tensors:
            if t.name.startswith(drop_prefix) or t.name == "per_layer_token_embd.weight":
                continue
            data = t.data
            if t.name in splits:
                rows = int(t.shape[1]) if len(t.shape) > 1 else 1
                if rows <= 0:
                    print("%s: no output rows" % t.name)
                    return 1
                row_bytes = data.nbytes // rows
                flat = data.reshape(-1).view(np.uint8)
                for name, r0, r1 in splits[t.name]:
                    part = np.ascontiguousarray(flat[r0 * row_bytes:r1 * row_bytes]).reshape(r1 - r0, row_bytes)
                    w.add_tensor(name, part, raw_dtype=t.tensor_type)
                    written += 1
            elif t.tensor_type == gguf.GGMLQuantizationType.IQ1_S and stock.ROUTED_EXPERTS.match(t.name) and a.iq1s_as_iq1m:
                w.add_tensor(t.name, stock.iq1s_tensor_to_iq1m(data), raw_dtype=gguf.GGMLQuantizationType.IQ1_M)
                written += 1
                transcoded += 1
            else:
                if t.tensor_type == gguf.GGMLQuantizationType.IQ1_S and stock.ROUTED_EXPERTS.match(t.name):
                    kept_iq1s += 1
                w.add_tensor(t.name, data, raw_dtype=t.tensor_type)
                written += 1
            if written % 64 == 0:
                print("%d tensors" % written, flush=True)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote %s: %d tensors, trunk %d (+%d MTP left out), %d splits"
          % (a.out, written, trunk, n_mtp, sum(len(v) for v in splits.values())))
    if kept_iq1s:
        print("note: %d routed-expert tensors are IQ1_S" % kept_iq1s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
