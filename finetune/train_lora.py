"""LoRA / QLoRA fine-tuning of a small Qwen2.5 instruct model on the receipt data from build_data.py.

    python finetune/train_lora.py --base Qwen/Qwen2.5-0.5B-Instruct --data F:/mission-ml/data/ft --out F:/mission-ml/runs/r1
    python finetune/train_lora.py --base Qwen/Qwen2.5-1.5B-Instruct --qlora ...      # 4-bit base, fits a 4 GB GPU

Loss is on the answer tokens only. It checkpoints every --save-every steps and resumes from the latest one, so a run
that gets killed loses minutes, not the run. After each epoch it writes greedy predictions for the dev set to
<out>/epoch<N>/val_preds.jsonl; finetune/score_preds.py scores them with the same metrics as the main eval.
Needs torch (CUDA), transformers, peft, accelerate and, for --qlora, bitsandbytes.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# Settings that may change between a run and its resumption without changing what is trained.
RUNTIME_ONLY = {"save_every", "no_predict", "pred_batch", "max_new_tokens", "predict_only", "adapter"}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def encode(tok, messages: list[dict], max_len: int) -> dict | None:
    """Token ids for one chat example, with labels = -100 on everything but the answer and its end-of-turn token."""
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False)
    assert full.startswith(prompt), "chat template does not extend the prompt"
    answer = full[len(prompt) :].rstrip("\n")  # '<json><|im_end|>'
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    ids = p_ids + a_ids
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [-100] * len(p_ids) + a_ids}


def batches(examples: list[dict], size: int, seed: int, epoch: int) -> list[list[dict]]:
    """Shuffle, then group neighbours of similar length so padding stays small. Deterministic per (seed, epoch)."""
    rng = random.Random(seed * 1000 + epoch)
    order = list(range(len(examples)))
    rng.shuffle(order)
    chunks = [order[i : i + size * 16] for i in range(0, len(order), size * 16)]
    out = []
    for c in chunks:
        c.sort(key=lambda i: len(examples[i]["input_ids"]))
        out += [[examples[i] for i in c[j : j + size]] for j in range(0, len(c), size)]
    rng.shuffle(out)
    return out


def collate(batch: list[dict], pad_id: int, device) -> dict:
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for r, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[r, :k], labels[r, :k], mask[r, :k] = torch.tensor(b["input_ids"]), torch.tensor(b["labels"]), 1
    return {"input_ids": ids.to(device), "labels": labels.to(device), "attention_mask": mask.to(device)}


def _chunk_ce(head, h, y):
    return F.cross_entropy(head(h).float(), y, reduction="sum")


def answer_loss(model, b: dict, chunk: int = 256) -> torch.Tensor:
    """Mean cross-entropy over answer tokens only. Qwen's vocabulary is 152k, so full-sequence logits for a 2k-token
    receipt would take over 1 GB; projecting just the answer positions, in recomputed chunks, keeps it to ~150 MB."""
    inner = model.get_base_model()
    h = inner.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state
    labels = b["labels"][:, 1:]
    keep = labels != -100
    h, y = h[:, :-1][keep], labels[keep]
    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, len(y), chunk):
        total = total + checkpoint(_chunk_ce, inner.lm_head, h[i : i + chunk], y[i : i + chunk], use_reentrant=False)
    return total / max(1, len(y))


@torch.no_grad()
def predict(model, tok, rows: list[dict], out: Path, batch_size: int, max_new_tokens: int) -> None:
    """Greedy predictions for each dev example, written as {id, source, output}."""
    model.eval()
    tok.padding_side = "left"
    done = {(r["id"], r["source"]) for r in load_rows(out)} if out.exists() else set()
    todo = [r for r in rows if (r["id"], r["source"]) not in done]
    todo.sort(key=lambda r: len(r["messages"][1]["content"]))
    with out.open("a", encoding="utf-8") as fh:
        for i in range(0, len(todo), batch_size):
            chunk = todo[i : i + batch_size]
            prompts = [tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True) for r in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            for r, g in zip(chunk, gen[:, enc["input_ids"].shape[1] :], strict=True):
                text = tok.decode(g, skip_special_tokens=True)
                fh.write(json.dumps({"id": r["id"], "source": r["source"], "output": text}, ensure_ascii=False) + "\n")
            fh.flush()
    tok.padding_side = "right"
    model.train()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--max-steps", type=int, help="stop after this many optimizer steps (smoke tests)")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--no-predict", action="store_true")
    ap.add_argument("--pred-batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--predict-only", action="store_true", help="no training: dev predictions from --base (+ --adapter)")
    ap.add_argument("--adapter", type=Path, help="with --predict-only: a trained adapter to load")
    args = ap.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {k: str(v) for k, v in vars(args).items() if k not in RUNTIME_ONLY}
    args_file = args.out / "args.json"
    if args_file.exists() and not args.predict_only:
        before = json.loads(args_file.read_text(encoding="utf-8"))
        changed = {k: (before.get(k), v) for k, v in settings.items() if before.get(k) != v}
        if changed:
            sys.exit(f"{args.out} holds a run with other settings {changed}; use a new --out")
    args_file.write_text(json.dumps(settings, indent=1), encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.padding_side = "right"

    train_rows, val_rows = load_rows(args.data / "train.jsonl"), load_rows(args.data / "val.jsonl")
    train = [] if args.predict_only else [e for r in train_rows if (e := encode(tok, r["messages"], args.max_len))]
    if train:
        print(f"train examples: {len(train)} (dropped {len(train_rows) - len(train)} longer than {args.max_len} tokens)")
        lengths = sorted(len(e["input_ids"]) for e in train)
        print(f"tokens per example: p50 {lengths[len(lengths) // 2]}, p95 {lengths[int(0.95 * len(lengths))]}, max {lengths[-1]}")

    if args.qlora:
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
        )
        # Not prepare_model_for_kbit_training: it casts the 152k x 1536 embedding to fp32 (~0.9 GB) on a 4 GB card.
        model = AutoModelForCausalLM.from_pretrained(
            args.base, quantization_config=quant, torch_dtype=torch.bfloat16, device_map={"": 0}
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, device_map={"": 0})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False

    if args.predict_only:
        if args.adapter:
            model = PeftModel.from_pretrained(model, args.adapter)
        model.config.use_cache = True
        predict(model, tok, val_rows, args.out / "val_preds.jsonl", args.pred_batch, args.max_new_tokens)
        print(
            f"predictions in {args.out / 'val_preds.jsonl'}; peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB"
        )
        return

    ckpt_dir, old_dir = args.out / "checkpoint", args.out / "checkpoint.old"
    if not (ckpt_dir / "state.pt").exists() and (old_dir / "state.pt").exists():
        old_dir.replace(ckpt_dir)  # killed in the middle of a swap: the previous checkpoint is complete
    if (ckpt_dir / "state.pt").exists():
        model = PeftModel.from_pretrained(model, ckpt_dir, is_trainable=True)
        state = torch.load(ckpt_dir / "state.pt", weights_only=False)
        print(f"resuming from step {state['step']}")
    else:
        lora = LoraConfig(
            r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, target_modules=LORA_TARGETS, task_type="CAUSAL_LM"
        )
        model = get_peft_model(model, lora)
        state = None
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # LoRA weights in fp32, compute in bf16
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(batches(train, args.batch, args.seed, 0)) / args.accum)
    total = args.max_steps or steps_per_epoch * args.epochs
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(args.warmup * total), total)
    step = 0
    if state:
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        step = state["step"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])

    def save() -> None:
        """Write the new checkpoint beside the old one, then swap, so a kill at any moment leaves one complete copy."""
        tmp = args.out / "checkpoint.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        model.save_pretrained(tmp)
        state = {"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}
        torch.save({**state, "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, tmp / "state.pt")
        shutil.rmtree(old_dir, ignore_errors=True)
        if ckpt_dir.exists():
            ckpt_dir.replace(old_dir)
        tmp.replace(ckpt_dir)
        shutil.rmtree(old_dir, ignore_errors=True)

    log = (args.out / "log.jsonl").open("a", encoding="utf-8")
    model.train()
    torch.cuda.reset_peak_memory_stats()
    started, tokens = time.perf_counter(), 0
    for epoch in range(args.epochs):
        if args.max_steps and step >= args.max_steps:
            break
        groups = batches(train, args.batch, args.seed, epoch)
        first = max(0, step - epoch * steps_per_epoch) * args.accum  # skip micro-batches already trained on (resume)
        if first >= len(groups) and step != (epoch + 1) * steps_per_epoch:
            continue  # an earlier, finished epoch
        running = 0.0
        for k, mb in enumerate(groups[first:], first):
            b = collate(mb, tok.pad_token_id, model.device)
            group = min(args.accum, len(groups) - (k // args.accum) * args.accum)  # the last group may be short
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = answer_loss(model, b) / group
            loss.backward()
            running += loss.item()
            tokens += int(b["attention_mask"].sum())
            if (k + 1) % args.accum and k + 1 != len(groups):
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            rec = {
                "step": step,
                "epoch": epoch + (k + 1) / len(groups),
                "loss": round(running, 4),
                "lr": sched.get_last_lr()[0],
                "tok_s": round(tokens / (time.perf_counter() - started)),  # average since start, includes any sleep
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20),
            }
            running = 0.0
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 10 == 0 or step == 1:
                print(rec, flush=True)
            if step % args.save_every == 0:
                save()
            if args.max_steps and step >= args.max_steps:
                break
        save()
        epoch_dir = args.out / f"epoch{epoch + 1}"
        model.save_pretrained(epoch_dir)
        if not args.no_predict:
            model.config.use_cache = True
            predict(model, tok, val_rows, epoch_dir / "val_preds.jsonl", args.pred_batch, args.max_new_tokens)
            model.config.use_cache = False
        print(f"epoch {epoch + 1} done, step {step}, {time.perf_counter() - started:.0f} s", flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
