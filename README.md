# Ülgen

Turkish specific, from scratch LLM with its own trained tokenizer; with the goal of practicing and learning.

## Tokenizers

![Ülgen tokenizer dashboard — token-count bar chart plus the colored token stream for each model](images/dashboard-1.png)

![Resulting tokens per model — the same Turkish sentence tokenized by every model; general LLM tokenizers split Turkish into far more pieces](images/dashboard-2.png)

Turkish **SentencePiece Unigram** tokenizers trained on the
[vngrs-web-corpus](https://huggingface.co/datasets/vngrs-ai/vngrs-web-corpus)
(cleaned Turkish OSCAR + mC4), exported to HuggingFace format. Shared config:
`byte_fallback` (never out-of-vocabulary), `split_digits` (numbers split per digit),
whitespace preserved, NFKC normalization **without** case folding (Turkish İ/ı/I/i
and casing kept). Special tokens: `<unk>=0 <s>=1 </s>=2 <pad>=3`.

| Folder | Vocab | Fertility (tok/word)¹ |
|---|--:|--:|
| [`tokenizers/turkish-unigram-32k`](tokenizers/turkish-unigram-32k) | 32,000 | 1.564 |
| [`tokenizers/turkish-unigram-48k`](tokenizers/turkish-unigram-48k) | 48,000 | 1.501 |
| [`tokenizers/turkish-unigram-64k`](tokenizers/turkish-unigram-64k) | 64,000 | 1.461 |

¹ Tokens per word on a held-out Turkish sample — lower is better. For reference on the
same text: BERTurk 1.55, XLM-R 1.82, GPT-4o 2.19, GPT-2 3.77 — i.e. these beat every
general LLM tokenizer on Turkish. Bigger vocab lowers fertility with diminishing
returns (32k→64k: −6.6% tokens for double the embedding size), so **32k** is the
efficient default and **48k/64k** trade parameters for shorter sequences.

Each folder contains `tokenizer.json` + configs (HF fast tokenizer) and the original
SentencePiece `.model`.

### Use in Python

```python
# HuggingFace fast tokenizer (no `transformers` needed)
from tokenizers import Tokenizer
tok = Tokenizer.from_file("tokenizers/turkish-unigram-32k/tokenizer.json")
enc = tok.encode("Türkiye'nin başkenti Ankara'dır.")
print(enc.tokens, enc.ids)

# or with transformers
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("tokenizers/turkish-unigram-32k")

# or raw SentencePiece
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file="tokenizers/turkish-unigram-32k/tr_unigram_32k.model")
```

## Dashboard

[`dashboard/compare_dashboard.py`](dashboard/compare_dashboard.py) is a small Flask app
that tokenizes a sentence you type with **every tokenizer at once** — the three Turkish
ones above plus open LLM tokenizers (BERTurk, XLM-R, Qwen, Llama 3, Gemma 3, GPT-2,
GPT-4o/o200k, …) — and shows a **bar chart of token counts** and the **colored token
stream** per model. It has a light/dark toggle and a PNG export for reports.

```bash
cd dashboard
pip install flask tokenizers sentencepiece huggingface_hub tiktoken
python3 compare_dashboard.py          # then open http://localhost:8001
```

Tokenizers are listed in [`dashboard/registry.json`](dashboard/registry.json) (edit to
add/remove models). Gated models (Llama, Gemma, Mistral) load only after
`hf auth login` with a token that has accepted their license; they're skipped otherwise.
`compare_tokenizers.py` is a CLI for the same comparison (single-text HTML report or a
corpus fertility benchmark).

## Model

[`model_gdn/`](model_gdn) is the Ülgen language model: a **140.1M-parameter** (91.0M
without embeddings) decoder-only Turkish LM built from scratch in PyTorch on the 64k
tokenizer. It uses Qwen3.8-Next's hybrid layout: **three Gated DeltaNet layers for every
full-attention layer**.

### Layer layout

```
tokens ─► embedding (64,000 × 768, tied with LM head)
          │
          ├─ layer  0  GDN ┐
          ├─ layer  1  GDN │ ×3 repeats
          ├─ layer  2  GDN │
          ├─ layer  3  MLA ┘   (layers 3, 7, 11 are attention; the other 9 are GDN)
          │   ...
          ├─ layer 11  MLA
          │
          └─ final RMSNorm ─► LM head ─► next-token logits
```

Every layer has the same pre-norm residual shape; only the token mixer changes:

```
x = x + Mixer(RMSNorm(x))      # Mixer = Gated DeltaNet or MLA
x = x + SwiGLU(RMSNorm(x))
```

### Components

| Part | What it is | Details |
|---|---|---|
| **Gated DeltaNet** (9 layers) | Linear-time recurrent mixer with a fixed-size memory | 6 heads × 128-dim; each head keeps a 128 × 128 state `S`, updated per token as `S_t = a_t (I − b_t k_t k_tᵀ) S_{t−1} + b_t k_t v_tᵀ`, read as `y_t = S_tᵀ q_t`. Short causal conv (size 4) + SiLU on q/k/v, L2-normalized q/k, learned decay `a_t` and write strength `b_t`, sigmoid output gate. No positional encoding. |
| **Multi-head Latent Attention** (3 layers) | Full causal softmax attention with a compressed KV cache | 12 heads; head = 64 content + 32 RoPE dims, values 64. K/V come from a 256-dim latent, queries from a 384-dim latent; one RoPE key shared across heads. Elementwise sigmoid gate on the output. |
| **SwiGLU FFN** (every layer) | Gated feed-forward | 768 → 2048 → 768 |
| **RMSNorm** | Pre-norm before each sublayer and before the LM head | Zero-centered gain: stored as `w`, applied as `1 + w` |
| **Embedding / LM head** | Tied weights | 64,000 × 768 |

GDN layers are cheap and their generation cache stays a fixed size at any context
length. The MLA layers give exact lookup of any earlier token, which a fixed-size
memory can't do. Setting `full_attn_every = 1` in [`config.py`](model_gdn/config.py)
turns every layer into MLA for an all-attention comparison.

### Parameters

| Group | Count | Params |
|---|--:|--:|
| Gated DeltaNet blocks (mixer 2.97M + FFN 4.72M) | 9 | 69.2M |
| MLA blocks (mixer 2.53M + FFN 4.72M) | 3 | 21.8M |
| Token embedding = LM head (tied) | 1 | 49.2M |
| **Total** | | **140.1M** |

### Configuration

| Setting | Value |
|---|---|
| `d_model` / layers | 768 / 12 |
| Vocabulary | 64,000 (`tokenizers/turkish-unigram-64k`) |
| Context length | 1,024 tokens (RoPE θ = 10,000; YaRN available for extension) |
| GDN heads × head dim | 6 × 128 |
| MLA heads / KV latent / Q latent | 12 / 256 / 384 |
| FFN hidden | 2,048 |
| Dropout | 0 |

### Training

- **Optimizer:** Muon for the 2-D weight matrices inside the blocks (91M params),
  AdamW for the embedding and norm gains. lr 6e-4 with warmup, then cosine decay to 6e-5;
  weight decay 0.1; gradient clip 1.0.
- **Precision:** bf16 autocast on CUDA, fp32 on Apple MPS.
- **GDN kernel:** [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
  Triton kernel on CUDA; a chunked pure-PyTorch kernel (checked against the token-by-token
  reference) everywhere else.
- **Data:** about 6.5B tokens before duplicate removal, from three corpora, tokenized into
  whole documents separated by `</s>`:
  [BellaTurca](https://huggingface.co/datasets/turkish-nlp-suite/BellaTurca)
  (akademik-derlem + ozenli-derlem, ~1.4B tokens),
  [tascib/turkish-llm-dataset](https://huggingface.co/datasets/tascib/turkish-llm-dataset)
  (BellaTurca + Cosmos + FineWeb-2 Turkish; 100 evenly spaced files, ~2.6B tokens) and
  [vngrs-web-corpus](https://huggingface.co/datasets/vngrs/vngrs-web-corpus) (cleaned OSCAR +
  mC4, every 10th row group, ~2.5B tokens). Before tokenization, repeated documents and every
  repeated sentence of 20+ characters are removed across all sources and both splits (the
  first copy is kept). The suggested Colab run is 20k steps × 262k tokens ≈ 5.2B tokens.
  [`colab_pretrain.py`](colab_pretrain.py) runs the whole pipeline in Colab cells.

See [`model_gdn/README.md`](model_gdn/README.md) for data preparation, training and
generation commands on a Mac or Colab.

## License / attribution

The model's pretraining data also includes **BellaTurca** (CC-BY-SA-4.0) and
**tascib/turkish-llm-dataset** (CC-BY-SA-4.0; its sources BellaTurca, Cosmos-Turkish-Corpus
and FineWeb-2 keep their own terms, FineWeb-2 being ODC-By 1.0). Combined with vngrs-web-corpus (below), trained models are for
non-commercial use.

The tokenizers were trained on **vngrs-web-corpus** (CC-BY-NC-SA-4.0: non-commercial,
share-alike, attribution). If you reuse them, credit the
[VBART paper](https://arxiv.org/abs/2403.01308) and keep the same license.
