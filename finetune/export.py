"""Merge a trained LoRA adapter into its base model and register it with Ollama, so DocFlow serves it like any model.

    python finetune/export.py --base Qwen/Qwen2.5-0.5B-Instruct --adapter F:/mission-ml/runs/r1/epoch2 \
        --out F:/mission-ml/runs/r1/merged --name docflow-receipts-0.5b --quantize q8_0

The adapter is merged into the full-precision base weights (for a QLoRA run too: merging into the 4-bit weights would
bake in the quantisation error twice). Without --adapter the base model takes the same path, so the prompted baseline and the
fine-tuned model share conversion, template and quantisation. Ollama converts and quantises the safetensors.
The template below is plain ChatML, which is what Qwen2.5's Hugging Face template produces for a system + user
turn; comparing Ollama's outputs with the training-time dev predictions checks that the two agree.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

# ChatML, as Qwen2.5 renders a system + user turn (no tools). Matches tokenizer.apply_chat_template in training.
TEMPLATE = """{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
"""

BASE_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def merge(base_dir: Path, adapter: Path, out: Path, shard_bytes: int = 800 << 20) -> None:
    """base + scale * B @ A, one tensor at a time in float32, saved as float16 shards.

    Merging into the bf16 weights directly rounds away part of the change, because LoRA updates are small next to the
    weights. Working per tensor also keeps memory low enough for the 1.5B on a laptop.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    scale = config["lora_alpha"] / config["r"]
    with safe_open(adapter / "adapter_model.safetensors", "pt") as lora, safe_open(base_dir / "model.safetensors", "pt") as base:
        lora_keys, used = set(lora.keys()), set()
        shards: list[list[str]] = [[]]
        size = 0
        for key in base.keys():
            nbytes = 2 * math.prod(base.get_slice(key).get_shape())
            if shards[-1] and size + nbytes > shard_bytes:
                shards.append([])
                size = 0
            shards[-1].append(key)
            size += nbytes
        index = {}
        for n, keys in enumerate(shards, 1):
            tensors = {}
            for key in keys:
                weight = base.get_tensor(key).float()
                stem = "base_model.model." + key.removesuffix(".weight")
                a, b = f"{stem}.lora_A.weight", f"{stem}.lora_B.weight"
                if a in lora_keys:
                    weight += scale * (lora.get_tensor(b).float() @ lora.get_tensor(a).float())
                    used |= {a, b}
                tensors[key] = weight.to(torch.float16)
                if not tensors[key].isfinite().all():
                    raise ValueError(f"{key} has non-finite values after merging")
            name = f"model-{n:05d}-of-{len(shards):05d}.safetensors"
            save_file(tensors, out / name, metadata={"format": "pt"})
            index.update(dict.fromkeys(keys, name))
        if used != lora_keys:
            raise ValueError(f"adapter tensors that match no base weight: {sorted(lora_keys - used)[:3]}")
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}), encoding="utf-8")
    print(f"merged {len(used) // 2} layers into {out}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", type=Path, help="omit to register the base model itself (the prompted baseline)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True, help="Ollama model name")
    ap.add_argument("--quantize", default="q8_0", help="q8_0, q4_K_M, ... or 'none' for f16")
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    args.out.mkdir(parents=True, exist_ok=True)
    base_dir = Path(snapshot_download(args.base, local_files_only=True))  # the base model as downloaded
    if args.adapter is None:
        weights = base_dir
    else:
        weights = args.out
        if not list(args.out.glob("model-*.safetensors")):
            merge(base_dir, args.adapter, args.out)
        # Merging changes only the weights. transformers 5 writes rope_theta inside "rope_parameters", where Ollama's
        # converter doesn't look, and the converted model then crashes on its first token. Use the base model's files.
        for name in BASE_FILES:
            shutil.copyfile(base_dir / name, args.out / name)

    modelfile = args.out / "Modelfile"
    modelfile.write_text(
        f"FROM {weights.resolve().as_posix()}\n"
        f'TEMPLATE """{TEMPLATE}"""\n'
        'PARAMETER stop "<|im_end|>"\nPARAMETER stop "<|endoftext|>"\nPARAMETER temperature 0\n',
        encoding="utf-8",
    )
    cmd = ["ollama", "create", args.name, "-f", str(modelfile)]
    if args.quantize != "none":
        cmd += ["--quantize", args.quantize]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env={**os.environ, "OLLAMA_HOST": args.ollama.split("//")[-1]})
    with urllib.request.urlopen(
        urllib.request.Request(f"{args.ollama}/api/show", data=json.dumps({"model": args.name}).encode()), timeout=60
    ) as r:
        info = json.loads(r.read())
    print(args.name, info.get("details"))


if __name__ == "__main__":
    main()
