# Qwen4-35B-A3B-Cyber for Strata q4_lite

Pack recipe that turns [sergiogmn/Qwen4-35B-A3B-Cyber-GGUF](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) `Q8_0` into a native [Strata](https://github.com/Niko1221/Strata) `q4_lite` pack.

The published Cyber files are llama.cpp / tintero GGUF. They will not load as-is on `strata-q4-lite`. This repo is the missing step: follow both shards of the HF 50 GB split, emit a 40-layer trunk, then `iq_pack.py --compat-bf16`.

Also on Hugging Face: [jorge123255/Qwen4-35B-A3B-Cyber-Strata](https://huggingface.co/jorge123255/Qwen4-35B-A3B-Cyber-Strata). Discussion on the Cyber GGUF repo: [sergiogmn/Qwen4-35B-A3B-Cyber-GGUF#1](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF/discussions/1).

Live check on two RTX 3090s, Strata Control **0.1.76**, engine **q4_lite 0.1.76**, NVIDIA FAST (`STRATA_NV_Q4=1`), Loop 2, KV int8, context 262144:

- Model id: `qwen4-35b-a3b-cyber-q8_0`
- Experts 31.88 GiB loaded at 2.81 GiB/s; idle VRAM about 21514 / 22028 MiB of 24576
- Local and public `/v1/chat/completions` both returned READY
- Non-thinking ~80–90 token replies: about **22–24 tok/s** decode (first-load READY was 76 then 150 tok/s on 2-token answers). Prefill of a 50-token prompt was about 116 tok/s. The previous Unsloth UD-Q8 thinking reply on the same box was about 99 tok/s on a 2660-token answer.

## Why a custom split

Stock `tools/qwen4_split_gguf.py` only opens shard `00001`. Unsloth UD-Q8 puts almost all trunk tensors in shard 1 and the PLE table in shard 2, so that works.

Cyber `Q8_0` is a true tensor split for the Hugging Face 50 GB file limit:

| Shard | Role |
| --- | --- |
| `Qwen4-35B-A3B-Cyber-Q8_0-00001-of-00002.gguf` | layers ~0–24, PLE `per_layer_token_embd.weight` |
| `Qwen4-35B-A3B-Cyber-Q8_0-00002-of-00002.gguf` | layers ~24–39 |

`qwen4-split-multishard.py` follows the sibling `00002-of-00002`, drops `split.*` keys and the PLE tensor, unfuses merged tensors, and writes a 40-layer trunk (`1021` tensors, no in-file MTP). `--ple-gguf` at serve time still points at **shard 1**, because that is where Cyber stored PLE.

`dense.bin` after `iq_pack --compat-bf16` is about **741 MB**. Cyber already keeps attention, SSM, and shared experts as native `Q8_0`, so there is less BF16 conversion than Unsloth UD-Q8 (about 3.4 GB dense).

## Pack

Needs Strata Control 0.1.76+ (`tools/qwen4_split_gguf.py`, `tools/iq_pack.py`). Set `STRATA_CONTROL` if Control is not under `~/.local/share/strata/components/control/<version>`.

```bash
hf download sergiogmn/Qwen4-35B-A3B-Cyber-GGUF \
  Qwen4-35B-A3B-Cyber-Q8_0-00001-of-00002.gguf \
  Qwen4-35B-A3B-Cyber-Q8_0-00002-of-00002.gguf \
  mmproj-Qwen4-35B-A3B-BF16.gguf \
  --local-dir ./models

python3 qwen4-split-multishard.py \
  --gguf ./models/Qwen4-35B-A3B-Cyber-Q8_0-00001-of-00002.gguf \
  --out ./models/trunk40-cyber-q8_0.gguf

python3 "$STRATA_CONTROL/tools/iq_pack.py" --compat-bf16 \
  --gguf ./models/trunk40-cyber-q8_0.gguf \
  --out ./packs/qwen4-35b-a3b-cyber-q8_0
```

Copy the Qwen4 tokenizer into `packs/qwen4-35b-a3b-cyber-q8_0/tokenizer/`. Reuse the stock 40×256 expert profile, Loop adapter, and `mtp-rt` from an Unsloth Qwen4-35B-A3B tree. Cyber did not edit those. Use Cyber's own `mmproj-Qwen4-35B-A3B-BF16.gguf` (hash differs from Unsloth's mmproj).

Serve flags that match the live box (engine on `127.0.0.1`, not `:8080`):

```text
--pack ./packs/qwen4-35b-a3b-cyber-q8_0
--native ./models/trunk40-cyber-q8_0.gguf
--native-dense-gguf ./models/trunk40-cyber-q8_0.gguf
--ple-gguf ./models/Qwen4-35B-A3B-Cyber-Q8_0-00001-of-00002.gguf
--expert-profile ./models/expert-profile-40x256.bin
--loop-adapter ./models/Qwen4-35B-A3B-Loop.safetensors
--loop-passes 2 --loop-coda universal
--vision --spec 2 --max-context 262144 --kv int8
```

NVIDIA FAST: `STRATA_NV_Q4=1`. Do not set `STRATA_NV8211=1` unless you mean to. Do not set the native 1,048,576 context on a 2×24 GB / 61 GB RAM box.

## What this is not

- Not a Compact/Ultra `.strata` v1.2 pack. That path is slower on this engine and there is no Cyber `.strata` file.
- Not a llama.cpp drop-in. Keep using the GGUF files above for llama.cpp / tintero.
- Not a replacement for the published Cyber LoRA. The pack is the baked `Q8_0` weights, not the 74 MB LoRA.

## License

Apache-2.0, same as Qwen4-35B-A3B and the Cyber bake.

- Base: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- Cyber BF16: [sergiogmn/Qwen4-35B-A3B-Cyber](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber)
- Cyber GGUF: [sergiogmn/Qwen4-35B-A3B-Cyber-GGUF](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF)

Authorized-research notice from the Cyber card still applies: reduced refusal on technical security prompts, no guardrails added back.
