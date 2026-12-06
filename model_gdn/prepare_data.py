"""Tokenize the pretraining corpora into uint16 token files.

Two sources, both written into the same train.bin / val.bin:

1. vngrs/vngrs-web-corpus (284 parquet shards, cleaned OSCAR + mC4, ~24B tokens).
   Every --rg-stride-th row group is read. Validation = the first selected row group
   of every 20th shard (shards are ordered OSCAR then mC4, so both are sampled).
     --rg-stride 5 -> ~5.0B tokens   10 -> ~2.5B   20 -> ~1.2B   0 -> skip this corpus
   (64k tokenizer; the 32k one gives ~7% more tokens)

2. tascib/turkish-llm-dataset (3,382 JSONL files, ~511 GB, ~89B tokens; BellaTurca +
   Cosmos-Turkish-Corpus + FineWeb-2 Turkish, cleaned and deduplicated). Always
   downloaded from Hugging Face. --tascib-files N picks N files spread evenly over the
   whole list (the files are roughly ordered by source, so this samples all three).
   Each file averages ~26M tokens:
     --tascib-files 50 -> ~1.3B tokens   100 -> ~2.6B   200 -> ~5.2B   0 -> skip
   Validation = the first --tascib-val-docs documents of every 20th selected file.

Keeps WHOLE documents and appends </s> after each one, so the model sees real
document boundaries. Training samples random windows from train.bin, so the order
the sources are written in doesn't matter. Output: <out-dir>/train.bin, val.bin, meta.json.

  python3 prepare_data.py                                       # vngrs only, local parquet (Mac)
  python3 prepare_data.py --source hf --out-dir /content/data \\
      --rg-stride 10 --tascib-files 100                         # Colab: ~50/50 mix, ~5.1B tokens
"""
import argparse
import glob
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm

from config import ModelConfig

ROOT = Path(__file__).resolve().parent.parent                  # repo root
TOKENIZERS = {                                                  # picked by config.vocab_size
    v: ROOT / "tokenizers" / f"turkish-unigram-{v // 1000}k" / f"tr_unigram_{v // 1000}k.model"
    for v in (32000, 48000, 64000)
}
# Local parquet shards of vngrs-web-corpus; override with ULGEN_CORPUS=/path/to/data
LOCAL_DATA = Path(os.environ.get("ULGEN_CORPUS",
                                 Path.home() / "Desktop" / "web_corpus" / "vngrs-web-corpus" / "data"))
HF_REPO = "vngrs/vngrs-web-corpus"
N_SHARDS = 284
TASCIB_REPO = "tascib/turkish-llm-dataset"
VAL_EVERY = 20
ENCODE_BATCH = 20_000            # JSONL documents tokenized per call


def shard_paths(args):
    """Yield (shard_index, parquet_path, delete_after) for local or HF vngrs shards."""
    if args.source == "local":
        paths = sorted(glob.glob(os.path.join(args.data_dir, "train-*.parquet")))
        for i, path in enumerate(paths[: args.limit_shards or None]):
            yield i, path, False
    else:
        from huggingface_hub import hf_hub_download
        for i in range(args.limit_shards or N_SHARDS):
            path = hf_hub_download(HF_REPO, f"data/train-{i:05d}-of-{N_SHARDS:05d}.parquet",
                                   repo_type="dataset", local_dir=args.tmp_dir)
            yield i, path, True                                 # delete: disk stays at ~1 shard


def tascib_selection(n):
    """N file paths spread evenly over tascib's data/dataset_part_<k>.jsonl list (numeric order)."""
    from huggingface_hub import HfApi
    files = [f.path for f in HfApi().list_repo_tree(TASCIB_REPO, repo_type="dataset", path_in_repo="data")
             if f.path.endswith(".jsonl")]
    files.sort(key=lambda p: int(re.search(r"(\d+)\.jsonl$", p).group(1)))
    if n >= len(files):
        return files
    if n == 1:
        return [files[0]]
    return [files[round(i * (len(files) - 1) / (n - 1))] for i in range(n)]


def main():
    vocab = ModelConfig().vocab_size
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["local", "hf"], default="local" if LOCAL_DATA.exists() else "hf",
                    help="where the vngrs shards come from (tascib always comes from HF)")
    ap.add_argument("--data-dir", default=str(LOCAL_DATA), help="local vngrs parquet folder (--source local)")
    ap.add_argument("--tmp-dir", default="/content/hf_tmp", help="download folder for HF files")
    ap.add_argument("--tokenizer", default=str(TOKENIZERS.get(vocab, "")),
                    help=f"defaults to the tokenizer matching config.vocab_size={vocab}")
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    ap.add_argument("--rg-stride", type=int, default=5,
                    help="vngrs: read every Nth row group per shard (0 = skip vngrs)")
    ap.add_argument("--limit-shards", type=int, default=0, help="vngrs, for testing: only the first K shards")
    ap.add_argument("--tascib-files", type=int, default=0,
                    help="tascib/turkish-llm-dataset: number of JSONL files to use (0 = skip)")
    ap.add_argument("--tascib-val-docs", type=int, default=5000,
                    help="tascib: documents taken for validation from every 20th selected file")
    ap.add_argument("--tascib-max-docs", type=int, default=0,
                    help="tascib, for testing: only the first K documents of each file")
    args = ap.parse_args()
    if args.rg_stride <= 0 and args.tascib_files <= 0:
        raise SystemExit("nothing to do: set --rg-stride > 0 and/or --tascib-files > 0")

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    if sp.vocab_size() != vocab:
        raise SystemExit(f"tokenizer vocab {sp.vocab_size()} != config.vocab_size {vocab}")
    assert sp.vocab_size() < 2**16, "uint16 storage needs vocab < 65536"
    eos = sp.eos_id()

    os.makedirs(args.out_dir, exist_ok=True)
    counts = {"train": 0, "val": 0}
    per_source = {"vngrs": {"train": 0, "val": 0}, "tascib": {"train": 0, "val": 0}}
    files = {split: open(os.path.join(args.out_dir, f"{split}.bin"), "wb") for split in counts}
    print(f"tokenizer={Path(args.tokenizer).name} | vngrs: source={args.source} rg-stride={args.rg_stride} "
          f"| tascib: files={args.tascib_files} -> {args.out_dir}", flush=True)
    t0 = time.time()

    def write(docs, split, source):
        """Tokenize docs and append doc_1 </s> doc_2 </s> ... to the split's uint16 stream."""
        docs = [d for d in docs if d]
        if not docs:
            return
        ids = sp.encode(docs, num_threads=os.cpu_count())
        flat = np.concatenate([np.array(doc + [eos], dtype=np.uint16) for doc in ids])
        flat.tofile(files[split])
        counts[split] += len(flat)
        per_source[source][split] += len(flat)

    def progress(label):
        print(f"[{label}] train={counts['train'] / 1e9:.3f}B val={counts['val'] / 1e6:.1f}M tokens "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    # ---- 1. vngrs-web-corpus (parquet) ----
    if args.rg_stride > 0:
        import pyarrow.parquet as pq
        for si, path, delete_after in shard_paths(args):
            pf = pq.ParquetFile(path)
            for j, rg in enumerate(range(0, pf.metadata.num_row_groups, args.rg_stride)):
                split = "val" if (si % VAL_EVERY == 0 and j == 0) else "train"
                write(pf.read_row_group(rg, columns=["text"]).column("text").to_pylist(), split, "vngrs")
            if delete_after:
                os.remove(path)
            progress(f"vngrs shard {si + 1}")

    # ---- 2. tascib/turkish-llm-dataset (JSONL, {"text": ...} per line) ----
    selected = []
    if args.tascib_files > 0:
        from huggingface_hub import hf_hub_download
        selected = tascib_selection(args.tascib_files)
        print(f"tascib: {len(selected)} files selected ({selected[0]} ... {selected[-1]})", flush=True)
        for fi, rel in enumerate(selected):
            path = hf_hub_download(TASCIB_REPO, rel, repo_type="dataset", local_dir=args.tmp_dir)
            val_left = args.tascib_val_docs if fi % VAL_EVERY == 0 else 0
            batch, val_docs, n_docs = [], [], 0
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if args.tascib_max_docs and n_docs >= args.tascib_max_docs:
                        break
                    try:
                        text = json.loads(line).get("text")
                    except (json.JSONDecodeError, AttributeError):
                        continue                                    # skip malformed lines
                    if not text:
                        continue
                    n_docs += 1
                    if val_left:
                        val_docs.append(text)
                        val_left -= 1
                        continue
                    batch.append(text)
                    if len(batch) >= ENCODE_BATCH:
                        write(batch, "train", "tascib")
                        batch = []
            write(batch, "train", "tascib")
            write(val_docs, "val", "tascib")
            os.remove(path)                                        # disk stays at ~1 file
            progress(f"tascib file {fi + 1}/{len(selected)}")

    for f in files.values():
        f.close()
    meta = {"vocab_size": sp.vocab_size(), "eos_id": eos, "dtype": "uint16",
            "tokenizer": str(Path(args.tokenizer).resolve()), "source": args.source,
            "rg_stride": args.rg_stride, "tascib_files": len(selected),
            "tokens": counts, "tokens_per_source": per_source}
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("done:", json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
