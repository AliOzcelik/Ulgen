"""Pretrain UlgenLLM (v2 + Gated DeltaNet hybrid) on the uint16 token files written by prepare_data.py.

Mac (MPS, fp32; defaults are tuned for 16 GB):
  python3 train.py
Colab A100 (bf16):
  python3 train.py --data-dir /content/data --out-dir /content/drive/MyDrive/ulgen/checkpoints_gdn \
      --batch-size 16 --seq-len 1024 --grad-accum 16 --max-steps 20000 --warmup-steps 1000

Optimizer (--optimizer muon, the default): Muon for the 2-D weight matrices inside the
blocks, AdamW for the token embedding / tied LM head and the norm gains. Muon uses
torch.optim.Muon (PyTorch >= 2.9) with Moonlight's "match_rms_adamw" scaling, so one --lr
and --weight-decay work for both; --muon-lr-mult scales the Muon groups on top of that.
--optimizer adamw gives the plain AdamW baseline back.

Re-running the same command resumes from <out-dir>/last.pt automatically
(--fresh starts over). Ctrl-C saves last.pt before exiting.
"""
import argparse
import contextlib
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

import gdn_ops
import mla
from generate import generate
from prepare_data import ROOT, TOKENIZERS

cfg = mla.cfg


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints_gdn"))
    ap.add_argument("--resume", default="", help="checkpoint to resume from (default: <out-dir>/last.pt)")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing last.pt and start over")
    ap.add_argument("--no-best", action="store_true",
                    help="only keep last.pt (no best.pt copy), e.g. to save disk / Drive space")
    # tokens per optimizer step = batch_size * seq_len * grad_accum
    ap.add_argument("--batch-size", type=int, default=4)       # micro-batch
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--grad-accum", type=int, default=16)      # 4 * 512 * 16 = 32,768 tokens/step
    ap.add_argument("--max-steps", type=int, default=10_000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--muon-lr-mult", type=float, default=1.0, help="Muon lr = --lr * this (sweep it)")
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--muon-ns-steps", type=int, default=5, help="Newton-Schulz steps (Qwen3.8 used 8)")
    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--eval-iters", type=int, default=50)
    ap.add_argument("--log-interval", type=int, default=10)
    ap.add_argument("--sample-prompt", default="Türkiye'nin başkenti")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="", help="cuda / mps / cpu (default: best available)")
    return ap.parse_args()


VAL_SEED = 0   # fixed validation positions; keep equal across runs you want to compare


def fixed_val_positions(args):
    """[eval_iters, batch_size] start offsets into val.bin, identical at every eval and in every run."""
    n = len(np.memmap(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r"))
    g = torch.Generator().manual_seed(VAL_SEED)
    return torch.randint(n - args.seq_len - 1, (args.eval_iters, args.batch_size), generator=g)


def get_batch(split, args, device, ix=None):
    # Re-open the memmap every call: avoids numpy's memmap memory growth.
    data = np.memmap(os.path.join(args.data_dir, f"{split}.bin"), dtype=np.uint16, mode="r")
    if ix is None:                                              # random positions unless given
        ix = torch.randint(len(data) - args.seq_len - 1, (args.batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + args.seq_len].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + args.seq_len].astype(np.int64)) for i in ix])
    if device == "cuda":                                        # overlap host->GPU copy with compute
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)                           # y = x shifted by one token


def get_lr(step, args):
    # linear warmup -> cosine decay to min_lr
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    if step >= args.max_steps:
        return args.min_lr
    ratio = (step - args.warmup_steps) / (args.max_steps - args.warmup_steps)
    return args.min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (args.lr - args.min_lr)


class MultiOptimizer:
    """Steps several optimizers as one (Muon + AdamW), with one state_dict for checkpoints."""

    def __init__(self, *optimizers):
        self.optimizers = optimizers

    @property
    def param_groups(self):
        return [g for opt in self.optimizers for g in opt.param_groups]

    def step(self):
        for opt in self.optimizers:
            opt.step()

    def zero_grad(self, set_to_none=True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state):
        for opt, s in zip(self.optimizers, state["optimizers"], strict=True):
            opt.load_state_dict(s)


def build_optimizer(model, args):
    """Split the parameters into Muon / AdamW-with-decay / AdamW-without-decay groups.

    Muon: every 2-D weight inside the blocks (attention, gate and FFN projections).
    AdamW + decay: the token embedding (= tied LM head) and, with zero-centered norms, the
      norm gains (decay pulls 1 + w toward 1). Muon is for hidden-layer matrices only;
      embeddings and the output head stay on AdamW (Muon paper, Qwen3.8, DeepSeek-V4).
    AdamW, no decay: the remaining 1-D params (norm gains in the classic 1-init form).
    Every group carries an "lr_mult" that the training loop applies to the scheduled lr.
    """
    muon, decay, no_decay = [], [], []
    for name, p in model.named_parameters():                  # tied lm_head appears once, as tok_emb
        is_embedding = name.startswith(("tok_emb.", "lm_head."))
        if args.optimizer == "muon" and p.dim() == 2 and not is_embedding:
            muon.append(p)
        elif p.dim() >= 2 or (mla.cfg.zero_centered_norm and name.endswith("norm.weight")):
            decay.append(p)
        else:
            no_decay.append(p)

    adamw = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay, "lr_mult": 1.0},
         {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    if args.optimizer == "adamw":
        return adamw, (0, sum(map(torch.numel, decay)) + sum(map(torch.numel, no_decay)))
    if not hasattr(torch.optim, "Muon"):
        raise SystemExit(f"torch.optim.Muon needs PyTorch >= 2.9 (found {torch.__version__}); "
                         f"upgrade torch or use --optimizer adamw")
    muon_opt = torch.optim.Muon(
        [{"params": muon, "lr_mult": args.muon_lr_mult}],
        lr=args.lr * args.muon_lr_mult, weight_decay=args.weight_decay, momentum=args.muon_momentum,
        nesterov=True, ns_steps=args.muon_ns_steps, adjust_lr_fn="match_rms_adamw")
    n_muon = sum(map(torch.numel, muon))
    n_adamw = sum(map(torch.numel, decay)) + sum(map(torch.numel, no_decay))
    return MultiOptimizer(muon_opt, adamw), (n_muon, n_adamw)


@torch.no_grad()
def estimate_loss(model, args, device, autocast, val_ix):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = []
        for i in range(args.eval_iters):
            ix = val_ix[i] if split == "val" else None           # val: same text every eval; train: random
            with autocast():
                losses.append(model(*get_batch(split, args, device, ix))[1].item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available()
                             else "mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    # bf16 autocast on CUDA; plain fp32 on MPS (bf16 measured slower there) and CPU
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device == "cuda" else contextlib.nullcontext

    with open(os.path.join(args.data_dir, "meta.json")) as f:
        meta = json.load(f)
    if meta["vocab_size"] != cfg.vocab_size:
        raise SystemExit(f"data vocab {meta['vocab_size']} != config.vocab_size {cfg.vocab_size}: "
                         f"re-run prepare_data.py or change config.py")
    assert args.seq_len <= cfg.max_seq_len, "seq-len must be <= config.max_seq_len"
    tok_path = meta["tokenizer"] if Path(meta["tokenizer"]).exists() else str(TOKENIZERS[cfg.vocab_size])
    sp = spm.SentencePieceProcessor(model_file=tok_path)
    os.makedirs(args.out_dir, exist_ok=True)
    val_ix = fixed_val_positions(args)

    model = mla.UlgenLLM().to(device)
    optimizer, (n_muon, n_adamw) = build_optimizer(model, args)

    step, best_val = 0, float("inf")
    last = os.path.join(args.out_dir, "last.pt")
    resume = args.resume or (last if os.path.exists(last) and not args.fresh else "")
    if resume:
        ckpt = torch.load(resume, map_location="cpu")   # load_state_dict copies onto the device

        if ckpt["config"] != asdict(cfg):
            raise SystemExit(f"{resume} was trained with a different config.py; use --fresh or restore it")
        if ckpt["args"].get("optimizer", "adamw") != args.optimizer:
            raise SystemExit(f"{resume} was trained with --optimizer {ckpt['args'].get('optimizer', 'adamw')}; "
                             f"use the same one or --fresh")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        del ckpt                                         # don't keep a second copy (~1.3 GB) alive all run
        print(f"resumed from {resume} at step {step}")

    def save(name):
        path = os.path.join(args.out_dir, name)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "step": step, "best_val": best_val, "config": asdict(cfg),
                    "tokenizer": tok_path, "args": vars(args)}, path + ".tmp")
        os.replace(path + ".tmp", path)                         # atomic: a cut-off session can't corrupt it

    def evaluate():
        nonlocal best_val
        losses = estimate_loss(model, args, device, autocast, val_ix)
        print(f"step {step}: train {losses['train']:.3f} | val {losses['val']:.3f} "
              f"| val ppl {math.exp(losses['val']):.1f}", flush=True)
        if losses["val"] < best_val:
            best_val = losses["val"]
            if not args.no_best:
                save("best.pt")
        save("last.pt")
        prompt = torch.tensor([[cfg.eos_id] + sp.encode(args.sample_prompt)], device=device)
        with autocast():
            out = generate(model, prompt, 40, cfg.max_seq_len, eos_id=cfg.eos_id)
        print("  sample:", sp.decode(out[0, 1:].tolist()), flush=True)

    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum
    total = args.max_steps * tokens_per_step
    print(f"device={device} | params={sum(p.numel() for p in model.parameters()):,} "
          f"| {tokens_per_step:,} tokens/step | {args.max_steps} steps = {total / 1e9:.2f}B tokens "
          f"= {total / meta['tokens']['train']:.2f} epochs of {meta['tokens']['train'] / 1e9:.2f}B", flush=True)
    print(f"optimizer={args.optimizer} | Muon params {n_muon:,} | AdamW params {n_adamw:,} "
          f"| attn_gate={cfg.attn_gate} | zero_centered_norm={cfg.zero_centered_norm}", flush=True)
    layout = "".join("A" if b.is_attention else "g" for b in model.blocks)
    print(f"layers: {layout} (A = MLA, g = Gated DeltaNet) | GDN kernel: "
          f"{'fla (Triton)' if (gdn_ops.fla_chunk and device == 'cuda') else 'PyTorch'}", flush=True)

    model.train()
    x, y = get_batch("train", args, device)
    t0 = time.time()
    try:
        while step < args.max_steps:
            lr = get_lr(step, args)
            for group in optimizer.param_groups:
                group["lr"] = lr * group["lr_mult"]

            if step % args.eval_interval == 0:
                evaluate()
                t0 = time.time()                                # don't count eval time in tok/s

            for _ in range(args.grad_accum):                    # gradient accumulation
                with autocast():
                    _, loss = model(x, y)
                x, y = get_batch("train", args, device)
                (loss / args.grad_accum).backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_interval == 0:
                dt = time.time() - t0
                t0 = time.time()
                tok_s = args.log_interval * tokens_per_step / dt
                eta_h = (args.max_steps - step) * tokens_per_step / tok_s / 3600
                print(f"step {step} | loss {loss.item():.3f} | lr {lr:.2e} | grad {grad_norm.item():.2f} "
                      f"| {tok_s:,.0f} tok/s | eta {eta_h:.1f} h", flush=True)
    except KeyboardInterrupt:
        save("last.pt")
        print(f"\ninterrupted: saved last.pt at step {step}")
        return

    evaluate()


if __name__ == "__main__":
    main()
