# =============================================================================
# Ülgen LLM: pretraining from scratch on Google Colab
#
# Model:     model_gdn/ (140.1M params, 9 Gated DeltaNet + 3 MLA layers)
# Tokenizer: tokenizers/turkish-unigram-64k (64,000 vocab)
# Data:      three Hugging Face corpora (~6.5B tokens before duplicate removal):
#              - turkish-nlp-suite/BellaTurca (akademik-derlem + ozenli-derlem)
#              - tascib/turkish-llm-dataset   (BellaTurca + Cosmos + FineWeb-2 Turkish)
#              - vngrs/vngrs-web-corpus       (cleaned OSCAR + mC4)
#            Repeated documents and sentences are removed across all of them before
#            tokenization (see CELL 1 "dedup").
#
# HOW TO USE
#   Copy each "CELL n" block below into its own Colab cell and run them in order.
#   Runtime > Change runtime type > A100 GPU (High-RAM not needed).
#
#   Recommended order across sessions:
#     Session 1 (CPU runtime is enough and cheaper): CELLS 1, 2, 3, 4, 6
#         -> downloads + tokenizes all three corpora once and stores them on Google Drive.
#     Session 2+ (A100 GPU runtime): CELLS 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
#         -> CELL 6 then only copies the ready data from Drive to the local disk.
#   If Colab disconnects mid-training: run CELLS 1-4, 6 and 8 again.
#   Training resumes automatically from the last checkpoint on Drive.
#
# Google Drive space needed: ~12 GB data + ~2.6 GB checkpoints (last.pt + best.pt)
# + ~0.6 GB final model. The free 15 GB Drive is not enough; use a 100 GB plan.
#
# Licenses: vngrs-web-corpus is CC-BY-NC-SA-4.0 (non-commercial, share-alike);
# BellaTurca and tascib/turkish-llm-dataset are CC-BY-SA-4.0, and tascib's sources keep
# their own terms (FineWeb-2 is ODC-By 1.0). The mix is therefore non-commercial;
# credit all sources.
# =============================================================================


# %% =========================================================================
# CELL 1: Settings (edit here, then run)
# =============================================================================
import os

REPO_URL = "https://github.com/AliOzcelik/Ulgen.git"
REPO_DIR = "/content/Ulgen"                         # where the repo is cloned
MODEL_DIR = f"{REPO_DIR}/model_gdn"

DRIVE_DIR = "/content/drive/MyDrive/ulgen"          # persistent storage
DRIVE_DATA_DIR = f"{DRIVE_DIR}/data"                # tokenized corpus (kept between sessions)
CKPT_DIR = f"{DRIVE_DIR}/checkpoints_gdn"           # last.pt / best.pt (resume point)
FINAL_MODEL_PATH = f"{DRIVE_DIR}/ulgen_gdn_140m.pt"  # weights-only export (CELL 10)

LOCAL_DATA_DIR = "/content/data"                    # fast local disk, training reads from here
HF_TMP_DIR = "/content/hf_tmp"                      # HF downloads, one shard / file at a time

# --- data (64k tokenizer token counts, before duplicate removal) ---
# turkish-nlp-suite/BellaTurca subsets, comma separated. "name" = whole subset,
# "name:N" = an N GB sample spread through the subset, "" = don't use BellaTurca.
#   akademik-derlem  3.8 GB  (~0.6B tokens)   theses and papers
#   ozenli-derlem    4.7 GB  (~0.8B tokens)   curated websites
#   temiz-oscar      50 GB   cleaned OSCAR    (overlaps vngrs, so sample it, e.g. ":2")
#   temiz-mC4        130 GB  cleaned mC4      (overlaps vngrs, so sample it, e.g. ":2")
BELLA = "akademik-derlem,ozenli-derlem"
# vngrs/vngrs-web-corpus: read every Nth parquet row group of its 284 shards.
#   5 -> ~5.0B tokens   10 -> ~2.5B (default)   20 -> ~1.2B   0 -> don't use it
RG_STRIDE = 10
# tascib/turkish-llm-dataset: number of its 3,382 JSONL files to use, spread evenly
# (~150 MB / ~26M tokens each, downloaded one at a time).
#   50 -> ~1.3B tokens   100 -> ~2.6B (default)   200 -> ~5.2B   0 -> don't use it
TASCIB_FILES = 100
TASCIB_VAL_DOCS = 5000   # validation docs taken from every 20th selected tascib file
# dedup: before tokenizing, drop documents seen before and remove every sentence of at
# least DEDUP_MIN_CHARS characters that already appeared anywhere in the data (in any
# source, train or val). Shorter sentences ("Evet.", "Teşekkürler.") are natural
# repeats and stay. Uses ~1 GB RAM.
DEDUP = True
DEDUP_MIN_CHARS = 20     # 0 = deduplicate every sentence, however short
# Changing BELLA, RG_STRIDE, TASCIB_FILES or the dedup settings makes CELL 6 rebuild
# the data (the old copy is replaced).

# --- training ---
# tokens per optimizer step = BATCH_SIZE * SEQ_LEN * GRAD_ACCUM = 262,144
# MAX_STEPS * tokens per step = ~5.2B tokens. With the default data (~6.5B tokens before
# duplicate removal) that is close to one pass; CELL 6 prints the exact epoch count.
BATCH_SIZE = 16          # micro-batch; if CUDA runs out of memory use 8 and GRAD_ACCUM = 32
SEQ_LEN = 1024
GRAD_ACCUM = 16
MAX_STEPS = 20_000
WARMUP_STEPS = 1_000
LR = 6e-4
MIN_LR = 6e-5
MUON_LR_MULT = 1.0
WEIGHT_DECAY = 0.1
EVAL_INTERVAL = 250      # also how often last.pt is saved to Drive
EVAL_ITERS = 50
SEED = 1337

SAMPLE_PROMPTS = [
    "Türkiye'nin başkenti",
    "Yapay zeka, gelecekte",
    "Bir varmış bir yokmuş,",
]

print("settings loaded")


# %% =========================================================================
# CELL 2: Runtime check, Google Drive, helpers
# =============================================================================
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from google.colab import drive

drive.mount("/content/drive")
os.makedirs(DRIVE_DIR, exist_ok=True)

HAS_GPU = shutil.which("nvidia-smi") is not None and subprocess.run(
    ["nvidia-smi"], capture_output=True).returncode == 0
if HAS_GPU:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    print("GPU:", gpu)
    if "A100" not in gpu and "H100" not in gpu:
        print("WARNING: an A100 or H100 is recommended. Other GPUs will be much slower "
              "(T4 has no bf16 and is not practical).")
else:
    print("No GPU: fine for data preparation (CELLS 1-4, 6). Switch to an A100 for training.")

# Hugging Face token (optional, avoids download rate limits):
# Colab sidebar > key icon (Secrets) > add HF_TOKEN and allow notebook access.
try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    print("HF_TOKEN loaded from Colab secrets")
except Exception:
    print("No HF_TOKEN secret found: downloading anonymously (works, may be rate limited)")

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"


def run(cmd, cwd=None):
    """Run a command, stream its output live, return the full output.

    Interrupting the cell (stop button) forwards Ctrl-C to the command, so train.py
    can save last.pt before exiting.
    """
    print("$", " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.Popen([str(c) for c in cmd], cwd=cwd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        proc.wait()
    except KeyboardInterrupt:
        print("\n[interrupt] forwarding Ctrl-C to the process and waiting for it to save...")
        proc.send_signal(signal.SIGINT)
        for line in proc.stdout:
            print(line, end="", flush=True)
        proc.wait()
        raise
    if proc.returncode != 0:
        raise RuntimeError(f"command failed with exit code {proc.returncode}")
    return "".join(lines)


print("helpers ready")


# %% =========================================================================
# CELL 3: Install dependencies
# =============================================================================
import torch

print("torch", torch.__version__)
major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
if (major, minor) < (2, 9):
    # train.py uses torch.optim.Muon, which needs PyTorch >= 2.9
    run([sys.executable, "-m", "pip", "install", "-q", "-U", "torch>=2.9"])
    raise SystemExit("torch was upgraded: Runtime > Restart session, then run from CELL 1 again.")

packages = ["sentencepiece", "pyarrow", "huggingface_hub", "numpy"]
if HAS_GPU:
    packages.append("flash-linear-attention")      # fast Triton kernel for the GDN layers
run([sys.executable, "-m", "pip", "install", "-q", *packages])
print("dependencies installed")


# %% =========================================================================
# CELL 4: Get the code and the 64k tokenizer (clone or update the repo)
# =============================================================================
if Path(REPO_DIR, ".git").exists():
    run(["git", "-C", REPO_DIR, "pull", "--ff-only"])
else:
    run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR])

TOKENIZER_PATH = Path(REPO_DIR, "tokenizers", "turkish-unigram-64k", "tr_unigram_64k.model")
assert TOKENIZER_PATH.exists(), f"tokenizer missing: {TOKENIZER_PATH}"

# The model must be configured for the 64k tokenizer.
sys.path.insert(0, MODEL_DIR)
from config import ModelConfig  # noqa: E402

cfg = ModelConfig()
assert cfg.vocab_size == 64000, f"config.py has vocab_size={cfg.vocab_size}, expected 64000"
print(f"repo ready | tokenizer {TOKENIZER_PATH.name} | vocab {cfg.vocab_size} | "
      f"d_model {cfg.d_model} | layers {cfg.n_layers} | full_attn_every {cfg.full_attn_every}")


# %% =========================================================================
# CELL 5: (GPU only) Verify the fla kernel against the tested PyTorch kernel
# =============================================================================
# Run once per session before training. Both lines must end with "OK".
# If you see MISMATCH: run `pip uninstall -y flash-linear-attention`, restart the
# session and train with the slower PyTorch kernel instead.
assert HAS_GPU, "CELL 5 needs a GPU runtime"
out = run([sys.executable, "check_fla.py"], cwd=MODEL_DIR)
assert "MISMATCH" not in out, "fla kernel does not match the PyTorch reference (see above)"
print("fla kernel OK")


# %% =========================================================================
# CELL 6: Training data (restore from Drive, or download + tokenize once)
# =============================================================================
# The first run downloads the BellaTurca subsets (~8.5 GB), TASCIB_FILES tascib JSONL
# files (~15 GB for 100) and only the selected row groups of the vngrs shards (~8.5 GB
# at RG_STRIDE = 10) from Hugging Face, one file at a time, removes repeated documents
# and sentences, tokenizes the rest with the 64k tokenizer and writes
# train.bin / val.bin / meta.json.
# This takes a few hours, so do it on a CPU runtime.
# Later sessions only copy the finished files from Drive (a few minutes).
import json  # noqa: E402

DATA_FILES = ("train.bin", "val.bin", "meta.json")


def data_complete(folder):
    """All files present AND built with the current data settings."""
    if not all(Path(folder, f).exists() for f in DATA_FILES):
        return False
    meta = json.loads(Path(folder, "meta.json").read_text())
    dedup = meta.get("dedup")
    same = (meta.get("vocab_size") == 64000 and meta.get("rg_stride") == RG_STRIDE
            and meta.get("tascib_files", 0) == TASCIB_FILES and meta.get("bella", "") == BELLA
            and (dedup is not None) == DEDUP
            and (not DEDUP or dedup.get("min_sentence_chars") == DEDUP_MIN_CHARS))
    if not same:
        print(f"{folder}: built with different settings (bella={meta.get('bella', '')!r}, "
              f"rg_stride={meta.get('rg_stride')}, tascib_files={meta.get('tascib_files', 0)}, "
              f"dedup={dedup and dedup.get('min_sentence_chars')}), ignoring it")
    return same


def save_data_to_drive():
    print("saving tokenized data to Drive...")
    os.makedirs(DRIVE_DATA_DIR, exist_ok=True)
    Path(DRIVE_DATA_DIR, "meta.json").unlink(missing_ok=True)  # an old meta.json must not vouch for new .bin files
    for f in ("train.bin", "val.bin", "meta.json"):           # meta.json last: marks the copy as complete
        shutil.copy2(Path(LOCAL_DATA_DIR, f), Path(DRIVE_DATA_DIR, f))


if data_complete(LOCAL_DATA_DIR):
    print("local data already present")
    if not data_complete(DRIVE_DATA_DIR):
        save_data_to_drive()
elif data_complete(DRIVE_DATA_DIR):
    print("copying tokenized data from Drive to the local disk...")
    os.makedirs(LOCAL_DATA_DIR, exist_ok=True)
    for f in DATA_FILES:
        shutil.copy2(Path(DRIVE_DATA_DIR, f), Path(LOCAL_DATA_DIR, f))
else:
    run([sys.executable, "prepare_data.py",
         "--source", "hf",
         "--out-dir", LOCAL_DATA_DIR,
         "--tmp-dir", HF_TMP_DIR,
         "--tokenizer", TOKENIZER_PATH,
         "--bella", BELLA,
         "--tascib-files", TASCIB_FILES,
         "--tascib-val-docs", TASCIB_VAL_DOCS,
         "--rg-stride", RG_STRIDE,
         "--dedup-min-chars", DEDUP_MIN_CHARS,
         *([] if DEDUP else ["--no-dedup"])], cwd=MODEL_DIR)
    save_data_to_drive()

meta = json.loads(Path(LOCAL_DATA_DIR, "meta.json").read_text())
assert meta["vocab_size"] == 64000, f"data was tokenized with vocab {meta['vocab_size']}"
n_train, n_val = meta["tokens"]["train"], meta["tokens"]["val"]
tokens_per_step = BATCH_SIZE * SEQ_LEN * GRAD_ACCUM
print(f"data ready | train {n_train / 1e9:.2f}B tokens | val {n_val / 1e6:.1f}M tokens")
for source, c in meta.get("tokens_per_source", {}).items():
    print(f"  {source:22s} train {c['train'] / 1e9:.2f}B ({c['train'] / n_train:.0%}) | val {c['val'] / 1e6:.1f}M")
if meta.get("dedup"):
    print("dedup:", meta["dedup"]["filter"])
    for source, st in meta["dedup"]["per_source"].items():
        print(f"  {source:22s} repeated docs {st['docs_repeated']:,} | sentences removed "
              f"{st['sentences_removed']:,} of {st['sentences_checked']:,} | "
              f"text kept {st['chars_out'] / max(st['chars_in'], 1):.1%}")
print(f"planned run: {MAX_STEPS:,} steps x {tokens_per_step:,} tokens = "
      f"{MAX_STEPS * tokens_per_step / 1e9:.2f}B tokens = {MAX_STEPS * tokens_per_step / n_train:.2f} epochs")


# %% =========================================================================
# CELL 7: (GPU, optional but recommended) 30-step smoke test
# =============================================================================
# Catches out-of-memory and setup errors in ~2 minutes instead of after hours.
# Uses the real batch settings but a throwaway checkpoint folder.
assert HAS_GPU, "CELL 7 needs a GPU runtime"
run([sys.executable, "train.py",
     "--data-dir", LOCAL_DATA_DIR,
     "--out-dir", "/content/smoke_ckpt",
     "--fresh",
     "--batch-size", BATCH_SIZE, "--seq-len", SEQ_LEN, "--grad-accum", GRAD_ACCUM,
     "--max-steps", 30, "--warmup-steps", 10,
     "--eval-interval", 1000, "--eval-iters", 2, "--log-interval", 5], cwd=MODEL_DIR)
shutil.rmtree("/content/smoke_ckpt", ignore_errors=True)
print("smoke test passed: check the startup lines say 'GDN kernel: fla (Triton)' "
      "and note the tok/s to estimate the full run time")


# %% =========================================================================
# CELL 8: (GPU) Pretrain
# =============================================================================
# Re-running this cell resumes from CKPT_DIR/last.pt automatically.
# Stopping the cell saves last.pt first. best.pt keeps the lowest validation loss.
# Expected on an A100 40GB: roughly 12-16 hours for 20k steps (watch the "eta" in the logs).
assert HAS_GPU, "CELL 8 needs a GPU runtime"
os.makedirs(CKPT_DIR, exist_ok=True)
run([sys.executable, "train.py",
     "--data-dir", LOCAL_DATA_DIR,
     "--out-dir", CKPT_DIR,
     "--batch-size", BATCH_SIZE, "--seq-len", SEQ_LEN, "--grad-accum", GRAD_ACCUM,
     "--max-steps", MAX_STEPS, "--warmup-steps", WARMUP_STEPS,
     "--lr", LR, "--min-lr", MIN_LR, "--muon-lr-mult", MUON_LR_MULT,
     "--weight-decay", WEIGHT_DECAY,
     "--eval-interval", EVAL_INTERVAL, "--eval-iters", EVAL_ITERS,
     "--seed", SEED], cwd=MODEL_DIR)
print("training finished")


# %% =========================================================================
# CELL 9: Generate text from the best checkpoint
# =============================================================================
best = Path(CKPT_DIR, "best.pt")
assert best.exists(), f"no checkpoint yet: {best}"
for prompt in SAMPLE_PROMPTS:
    run([sys.executable, "generate.py",
         "--checkpoint", best,
         "--tokenizer", TOKENIZER_PATH,
         "--prompt", prompt,
         "--max-new-tokens", 120,
         "--temperature", 0.8, "--top-k", 50, "--top-p", 0.95,
         "--num-samples", 2], cwd=MODEL_DIR)


# %% =========================================================================
# CELL 10: Export the final model (weights only, no optimizer state)
# =============================================================================
# best.pt also holds the optimizer state (~1.3 GB). This keeps only what is needed
# for inference (~560 MB) and still loads with generate.py --checkpoint.
ckpt = torch.load(Path(CKPT_DIR, "best.pt"), map_location="cpu")
final = {
    "model": ckpt["model"],
    "config": ckpt["config"],
    "step": ckpt["step"],
    "best_val": ckpt["best_val"],
    "tokenizer": "tokenizers/turkish-unigram-64k/tr_unigram_64k.model",
}
torch.save(final, FINAL_MODEL_PATH)
n_params = sum(t.numel() for k, t in ckpt["model"].items() if k != "lm_head.weight")
print(f"saved {FINAL_MODEL_PATH} | step {ckpt['step']} | val loss {ckpt['best_val']:.3f} | "
      f"{n_params / 1e6:.1f}M params | {Path(FINAL_MODEL_PATH).stat().st_size / 1e6:.0f} MB")
del ckpt
