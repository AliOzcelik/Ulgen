"""Generate text with a trained UlgenLLM checkpoint.

  python3 generate.py --prompt "Türkiye'nin başkenti"
  python3 generate.py --checkpoint ../checkpoints_gdn/last.pt --interactive
  python3 generate.py --prompt "..." --rope-scaling-factor 4     # YaRN: 4x longer context

Sampling uses the MLA latent KV cache: the prompt runs once, then each new token
is a single-token forward pass over the cached latents.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import sentencepiece as spm
import torch

import mla
from config import ModelConfig
from prepare_data import ROOT, TOKENIZERS


@torch.no_grad()
def generate(model, idx, max_new_tokens, context_len, temperature=0.8, top_k=50, top_p=0.95, eos_id=None):
    """Extend idx [B, T] by up to max_new_tokens sampled tokens.

    KV cache: the prompt is prefilled once, then only the newest token is fed each step.
    Once the cache holds context_len tokens, it is rebuilt from the last context_len
    tokens (the same sliding window as re-running the whole context every step).
    """
    was_training = model.training
    model.eval()
    cache, step_input = model.new_kv_cache(), idx[:, -context_len:]    # prefill with the prompt
    for _ in range(max_new_tokens):
        logits, _ = model(step_input, cache=cache)
        logits = logits[:, -1, :].float()                         # [B, V] last position only
        if temperature <= 0:
            next_id = logits.argmax(dim=-1, keepdim=True)         # greedy
        else:
            logits = logits / temperature
            if top_k:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                logits[logits < kth] = float("-inf")
            if top_p < 1.0:                                       # nucleus: smallest set with mass >= top_p
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = torch.softmax(sorted_logits, dim=-1)
                sorted_logits[probs.cumsum(dim=-1) - probs > top_p] = float("-inf")
                logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
            next_id = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
        if eos_id is not None and (next_id == eos_id).all():
            break
        if model.cache_len(cache) < context_len:
            step_input = next_id                                  # cached: feed only the new token
        else:                                                     # window full: rebuild from the last context_len
            cache, step_input = model.new_kv_cache(), idx[:, -context_len:]
    if was_training:
        model.train()
    return idx


def load_model(checkpoint, device, rope_scaling_factor=None):
    """Rebuild the model with the config it was trained with, then load its weights."""
    ckpt = torch.load(checkpoint, map_location="cpu")
    config = ModelConfig(**ckpt["config"])
    if rope_scaling_factor:
        config = replace(config, rope_scaling_factor=rope_scaling_factor)
    mla.cfg = config                    # mla.py builds every layer from its module-level cfg
    model = mla.UlgenLLM()
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), config, ckpt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="",
                    help="default: ../checkpoints_gdn/best.pt, or last.pt if there is no best.pt")
    ap.add_argument("--tokenizer", default="", help="defaults to the one stored in the checkpoint")
    ap.add_argument("--prompt", default="Türkiye'nin başkenti")
    ap.add_argument("--interactive", action="store_true", help="read prompts from stdin until empty line")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--num-samples", type=int, default=1)
    ap.add_argument("--rope-scaling-factor", type=float, default=0.0, help="YaRN context extension, e.g. 4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available()
                             else "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if not args.checkpoint:
        best = ROOT / "checkpoints_gdn" / "best.pt"
        args.checkpoint = str(best if best.exists() else best.with_name("last.pt"))
    model, config, ckpt = load_model(args.checkpoint, device, args.rope_scaling_factor or None)

    tok_path = args.tokenizer or ckpt.get("tokenizer", "")
    if not Path(tok_path).exists():                 # e.g. checkpoint trained on Colab
        tok_path = str(TOKENIZERS[config.vocab_size])
    sp = spm.SentencePieceProcessor(model_file=tok_path)
    context_len = int(config.max_seq_len * max(config.rope_scaling_factor, 1.0))
    print(f"step {ckpt['step']} | best val loss so far {ckpt['best_val']:.3f} | device {device} | context {context_len}\n")

    def run(prompt):
        # training data separates documents with </s>, so </s> + prompt = "a new document starts"
        ids = torch.tensor([[config.eos_id] + sp.encode(prompt)] * args.num_samples, device=device)
        out = generate(model, ids, args.max_new_tokens, context_len, args.temperature,
                       args.top_k, args.top_p, eos_id=config.eos_id)
        for row in out.tolist():
            row = row[1:]
            if config.eos_id in row:
                row = row[: row.index(config.eos_id)]
            print(sp.decode(row), "\n" + "-" * 60)

    if args.interactive:
        while prompt := input("prompt> ").strip():
            run(prompt)
    else:
        run(args.prompt)


if __name__ == "__main__":
    main()
