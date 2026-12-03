"""Tokenize the vngrs web corpus into uint16 token files for pretraining.

Keeps WHOLE documents and appends </s> after each one, so the model sees real
document boundaries. Output: <out-dir>/train.bin, val.bin, meta.json.

Validation = the first selected row group of every 20th shard. The shards are
ordered by source (OSCAR first, then mC4), so this samples both.

Corpus size with --rg-stride (32k tokenizer; the 64k one gives ~6.5% fewer tokens):
     24 ->  4%  ~1.2B tokens      5 -> 20%  ~5.3B tokens (default)
     13 ->  8%  ~2.1B tokens      1 -> all  ~26B tokens

  python3 prepare_data.py                                       # local parquet (this Mac)
  python3 prepare_data.py --source hf --out-dir /content/data   # Colab: download from HF
"""
import argparse
import glob
import json
import os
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
VAL_EVERY = 20


def shard_paths(args):
    """Yield (shard_index, parquet_path, delete_after) for local or HF shards."""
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


def main():
    vocab = ModelConfig().vocab_size
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["local", "hf"], default="local" if LOCAL_DATA.exists() else "hf")
    ap.add_argument("--data-dir", default=str(LOCAL_DATA), help="local parquet folder (--source local)")
    ap.add_argument("--tmp-dir", default="/content/hf_tmp", help="download folder (--source hf)")
    ap.add_argument("--tokenizer", default=str(TOKENIZERS.get(vocab, "")),
                    help=f"defaults to the tokenizer matching config.vocab_size={vocab}")
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    ap.add_argument("--rg-stride", type=int, default=5, help="read every Nth row group per shard")
    ap.add_argument("--limit-shards", type=int, default=0, help="for testing: only the first K shards")
    args = ap.parse_args()

    import pyarrow.parquet as pq

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    if sp.vocab_size() != vocab:
        raise SystemExit(f"tokenizer vocab {sp.vocab_size()} != config.vocab_size {vocab}")
    assert sp.vocab_size() < 2**16, "uint16 storage needs vocab < 65536"
    eos = sp.eos_id()

    os.makedirs(args.out_dir, exist_ok=True)
    counts = {"train": 0, "val": 0}
    files = {split: open(os.path.join(args.out_dir, f"{split}.bin"), "wb") for split in counts}
    print(f"source={args.source} | tokenizer={Path(args.tokenizer).name} | rg-stride={args.rg_stride} "
          f"-> {args.out_dir}", flush=True)
    t0 = time.time()

    for si, path, delete_after in shard_paths(args):
        pf = pq.ParquetFile(path)
        for j, rg in enumerate(range(0, pf.metadata.num_row_groups, args.rg_stride)):
            split = "val" if (si % VAL_EVERY == 0 and j == 0) else "train"
            docs = [d for d in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist() if d]
            ids = sp.encode(docs, num_threads=os.cpu_count())
            # doc_1 </s> doc_2 </s> ...  -> one flat uint16 stream
            flat = np.concatenate([np.array(doc + [eos], dtype=np.uint16) for doc in ids])
            flat.tofile(files[split])
            counts[split] += len(flat)
        if delete_after:
            os.remove(path)
        print(f"[shard {si + 1}] train={counts['train'] / 1e9:.3f}B val={counts['val'] / 1e6:.1f}M tokens "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    for f in files.values():
        f.close()
    meta = {"vocab_size": sp.vocab_size(), "eos_id": eos, "dtype": "uint16",
            "tokenizer": str(Path(args.tokenizer).resolve()), "source": args.source,
            "rg_stride": args.rg_stride, "tokens": counts}
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("done:", json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
