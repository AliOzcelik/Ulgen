# Ülgen LLM: Gated DeltaNet hybrid

A ~140M-parameter decoder-only Turkish LM (64k tokenizer from
[`../tokenizers/turkish-unigram-64k`](../tokenizers/turkish-unigram-64k)): RMSNorm pre-norm,
SwiGLU, tied embeddings, Muon optimizer, sigmoid attention gate, zero-centered RMSNorm, and
Qwen3.8-Next's token-mixing layout: **three Gated DeltaNet (GDN) layers for every MLA layer**.

```
layer:  0 1 2 3 4 5 6 7 8 9 10 11
        g g g A g g g A g g g  A        g = Gated DeltaNet, A = MLA (RoPE, KV cache)
```

`full_attn_every = 1` in `config.py` makes every layer MLA (the all-attention "v2" model;
tested: identical logits).

## What a GDN layer does

MLA lets every token look back at every earlier token. GDN instead keeps, per head, a
fixed-size memory matrix `S` (128 × 128) and updates it once per token:

```
S_t = a_t · (I − b_t k_t k_tᵀ) S_{t−1} + b_t k_t v_tᵀ        y_t = S_tᵀ q_t
```

- `a_t ∈ (0, 1)` (decay) controls how quickly old content fades, per head and per token.
- The delta term reads what `S` already stores under `k_t` and writes only the difference,
  so a repeated key overwrites its old value instead of adding on top.
- `b_t ∈ (0, 1)` controls how strongly the token writes.

The layer (`GatedDeltaNet` in `mla.py`) follows the paper's Eqs. 6–11:
- q, k, v: projection → short causal conv (size 4) → SiLU; q and k are L2-normalized.
- `b = σ(W_b x)`, `a = exp(−exp(A) · softplus(W_a x + dt_bias))`.
- Output `W_O[σ(W_z x) ⊙ RMSNorm(y)]`, with a sigmoid gate (the paper found it better than SiLU).
- No positional encoding: the recurrence and the conv already see token order. The MLA
  layers keep RoPE, since Qwen saw endless generation without it.

The MLA layers provide exact lookup of any earlier token, which a fixed-size memory can't do.
The GDN layers are cheap and add a recency bias. In Qwen's ablation (Table 1), this hybrid
averaged 53.81 vs 49.87 for full attention and 51.15 for a sliding-window hybrid.

## Kernels (`gdn_ops.py`)

| Function | Used for | Device |
|---|---|---|
| `recurrent_gated_delta_rule` | ≤ 16 tokens (decoding), and as the reference | any |
| `chunk_gated_delta_rule` | training and prefill: 64-token chunks, matmuls inside each chunk | any (MPS, CPU, CUDA) |
| `fla_chunk` (flash-linear-attention) | used automatically on CUDA if installed | CUDA only |

The chunked PyTorch version matches the token-by-token loop to ~1e-7 (outputs, final state,
and gradients) on CPU and MPS. The fla path could not be tested on the Mac. Run
`python3 check_fla.py` once on Colab after installing fla; it compares fla against the
PyTorch version.

Generation: GDN layers cache the last 3 conv inputs and the state `S` (constant size, any
context length). MLA layers cache the latent KV as before. Cached decoding matches a full
forward pass.

## Cost

| | `model_v2` | `model_gdn` |
|---|---|---|
| Parameters | 136.2M | 140.1M (GDN mixer 2.97M vs MLA mixer 2.53M) |
| Mac MPS, batch 8 × 256, PyTorch kernel | ~1,550 tok/s | ~1,300 tok/s |
| Decode cache | all 12 MLA layers grow with context | only 3 MLA layers grow; 9 GDN layers stay fixed |

At 1,024 tokens GDN saves no compute; the reason to use it is quality. On the Mac the
PyTorch kernel makes training ~15% slower. On Colab, install fla and the kernel is fast.

## Run

Mac (PyTorch kernel):

```bash
python3 prepare_data.py          # local parquet shards (set ULGEN_CORPUS=...) -> ../data/
python3 train.py                 # checkpoints to ../checkpoints_gdn/
python3 generate.py --prompt "Türkiye'nin başkenti"
```

Colab (A100):

```bash
git clone https://github.com/AliOzcelik/Ulgen.git && cd Ulgen/model_gdn
pip install "torch>=2.9" sentencepiece pyarrow huggingface_hub flash-linear-attention
python3 check_fla.py             # once: fla must match the PyTorch kernel
python3 prepare_data.py --source hf --out-dir /content/data \
    --bella akademik-derlem,ozenli-derlem --tascib-files 100 --rg-stride 10   # + duplicate removal
python3 train.py --data-dir /content/data --out-dir /content/drive/MyDrive/ulgen/checkpoints_gdn \
    --batch-size 16 --seq-len 1024 --grad-accum 16 --max-steps 20000 --warmup-steps 1000
```

The startup line `layers: gggAgggAgggA ... | GDN kernel: fla (Triton)` confirms the fast path.

## Comparing against the all-attention model

Train a second run with `full_attn_every = 1`. Use identical data, seed, batch/sequence
settings, LR schedule and `--muon-lr-mult`, and
compare validation loss at equal tokens. Hybrid models often start slower than full attention
and catch up later, so judge after a substantial number of tokens, not the first few hundred
steps. Also try a few prompts: Qwen found loss and generation quality don't always agree.

Things worth sweeping afterwards: `full_attn_every` (3 or 6), `gdn_heads` / `gdn_head_dim`
(e.g. 12 × 64 for more, smaller memories), and the learning rate.

Data: BellaTurca and tascib/turkish-llm-dataset (CC-BY-SA-4.0) plus vngrs-web-corpus
(CC-BY-NC-SA-4.0, non-commercial); see `prepare_data.py` for the mix and duplicate-removal
options. Trained models are non-commercial.
