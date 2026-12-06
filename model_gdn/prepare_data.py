"""Tokenize the pretraining corpora into uint16 token files.

Three sources, all written into the same train.bin / val.bin (cleanest first, so when
a sentence appears in several sources the first, cleanest copy is the one kept):

1. turkish-nlp-suite/BellaTurca (CC-BY-SA-4.0), JSONL, picked with --bella:
     akademik-derlem   3.8 GB   theses / papers (~0.6B tokens)
     ozenli-derlem     4.7 GB   curated websites (~0.8B tokens)
     temiz-oscar        50 GB   cleaned OSCAR (4 files of 7-12 GB)
     temiz-mC4         130 GB   cleaned mC4 (6 files of ~23 GB)
   "--bella akademik-derlem,ozenli-derlem,temiz-oscar:2" = the first two in full plus
   2 GB of temiz-oscar, read as 64 MB windows spread evenly through its files (no need
   to download the huge files). Validation = the first --bella-val-docs documents of
   each subset.

2. tascib/turkish-llm-dataset (3,382 JSONL files, ~511 GB, ~89B tokens; BellaTurca +
   Cosmos-Turkish-Corpus + FineWeb-2 Turkish, cleaned and deduplicated). --tascib-files N
   picks N files spread evenly over the list. Each file averages ~26M tokens:
     --tascib-files 50 -> ~1.3B tokens   100 -> ~2.6B   200 -> ~5.2B   0 -> skip
   Validation = the first --tascib-val-docs documents of every 20th selected file.

3. vngrs/vngrs-web-corpus (284 parquet shards, 85 GB, cleaned OSCAR + mC4, ~24B tokens).
   Every --rg-stride-th row group is read; with --source hf only those row groups are
   downloaded. Validation = the first selected row group
   of every 20th shard.
     --rg-stride 5 -> ~5.0B tokens   10 -> ~2.5B   20 -> ~1.2B   0 -> skip

Duplicate removal (on by default, --no-dedup turns it off), done on every batch right
before tokenization, across all sources and both splits:
  - a document whose whole (normalized) text was already seen is dropped;
  - every sentence of at least --dedup-min-chars characters that was already seen is
    removed from the document. Shorter sentences ("Evet.", "Teşekkürler.") are natural
    repeats and stay;
  - a document left with no new sentence is dropped.
  Sentences are compared after lowercasing and collapsing whitespace. Seen sentences
  are kept in a Bloom filter (2^--dedup-log2-bits bits = 1 GB by default): for up to
  ~600M sentences about 0.1% of new sentences are wrongly treated as seen and dropped;
  it never keeps a duplicate. The final fill rate and error estimate are printed.

Keeps WHOLE documents and appends </s> after each one. Training samples random windows
from train.bin, so the order the sources are written in doesn't matter for training.
Output: <out-dir>/train.bin, val.bin, meta.json.

  python3 prepare_data.py                                       # vngrs only, local parquet (Mac)
  python3 prepare_data.py --source hf --out-dir /content/data \\
      --bella akademik-derlem,ozenli-derlem --tascib-files 100 --rg-stride 10   # Colab mix
"""
import argparse
import glob
import json
import math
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
BELLA_REPO = "turkish-nlp-suite/BellaTurca"
BELLA_SUBSETS = ("akademik-derlem", "ozenli-derlem", "temiz-oscar", "temiz-mC4")
BELLA_WINDOW = 64 << 20          # max bytes read per window when sampling a BellaTurca subset
VAL_EVERY = 20
ENCODE_BATCH = 20_000            # JSONL documents tokenized per call


# ----------------------------------------------------------------------------- dedup

SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")   # end punctuation + space, or line break


def _normalize(text):
    return " ".join(text.split()).lower()                    # collapse whitespace, lowercase


def _hashes(keys):
    """64-bit hashes of str/tuple keys as uint64 (Python's hash is stable within one run)."""
    return np.fromiter((hash(k) for k in keys), dtype=np.int64, count=len(keys)).view(np.uint64)


class Deduplicator:
    """Removes repeated documents and repeated sentences, remembering everything it has seen.

    filter(docs, source) returns the documents with already-seen sentences removed, and
    drops documents that are exact repeats or have nothing new left. Order matters: the
    first copy of a sentence is kept, every later copy is removed.
    """

    def __init__(self, log2_bits=33, k=10, min_sentence_chars=20):
        self.k = k
        self.mask = np.uint64((1 << log2_bits) - 1)
        self.bits = np.zeros(1 << (log2_bits - 3), dtype=np.uint8)     # the Bloom filter
        self.min_chars = min_sentence_chars
        self.n_added = 0
        self.stats = {}

    def _seen_then_add(self, hashes):
        """For each hash: True if seen before (in the filter, or earlier in this batch). Adds the new ones."""
        if len(hashes) == 0:
            return np.zeros(0, dtype=bool)
        step = (hashes >> np.uint64(32)) | np.uint64(1)                 # double hashing: h + i * step
        pos = (hashes[:, None] + np.arange(self.k, dtype=np.uint64)[None, :] * step[:, None]) & self.mask
        byte, bit = (pos >> np.uint64(3)).astype(np.int64), (pos & np.uint64(7)).astype(np.uint8)
        in_filter = ((self.bits[byte] >> bit) & 1).all(axis=1)
        first = np.zeros(len(hashes), dtype=bool)
        first[np.unique(hashes, return_index=True)[1]] = True           # first copy within the batch
        seen = in_filter | ~first
        new = ~seen
        np.bitwise_or.at(self.bits, byte[new].ravel(), (np.uint8(1) << bit[new]).ravel())
        self.n_added += int(new.sum())
        return seen

    def filter(self, docs, source):
        st = self.stats.setdefault(source, {"docs_in": 0, "docs_repeated": 0, "docs_emptied": 0,
                                            "sentences_checked": 0, "sentences_removed": 0,
                                            "chars_in": 0, "chars_out": 0})
        docs = [d for d in docs if d and d.strip()]
        st["docs_in"] += len(docs)
        st["chars_in"] += sum(map(len, docs))

        # 1) whole-document repeats
        repeated = self._seen_then_add(_hashes([("doc", _normalize(d)) for d in docs]))
        st["docs_repeated"] += int(repeated.sum())
        docs = [d for d, r in zip(docs, repeated) if not r]

        # 2) sentence repeats: split, hash the long sentences of the whole batch at once
        pieces, keys, owner = [], [], []        # owner[i] = (doc index, piece index) of keys[i]
        for di, doc in enumerate(docs):
            parts, last = [], 0
            for m in SENTENCE_SPLIT.finditer(doc):
                parts.append([doc[last:m.start()], m.group(), True])    # [sentence, separator, keep]
                last = m.end()
            parts.append([doc[last:], "", True])
            for pi, part in enumerate(parts):
                if len(part[0].strip()) >= self.min_chars:
                    keys.append(_normalize(part[0]))
                    owner.append((di, pi))
            pieces.append(parts)
        seen = self._seen_then_add(_hashes(keys))
        st["sentences_checked"] += len(keys)
        st["sentences_removed"] += int(seen.sum())

        n_long = [0] * len(docs)
        n_new = [0] * len(docs)
        for (di, pi), s in zip(owner, seen):
            n_long[di] += 1
            if s:
                pieces[di][pi][2] = False
            else:
                n_new[di] += 1

        out = []
        for di, parts in enumerate(pieces):
            if n_long[di] and not n_new[di]:                      # nothing new left in it
                st["docs_emptied"] += 1
                continue
            text = "".join(s + sep for s, sep, keep in parts if keep).strip()
            if text:
                out.append(text)
        st["chars_out"] += sum(map(len, out))
        return out

    def report(self):
        """Fill rate of the filter and the resulting chance a new sentence is wrongly dropped."""
        popcount = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint64)
        ones = sum(int(popcount[self.bits[i:i + (1 << 24)]].sum()) for i in range(0, len(self.bits), 1 << 24))
        fill = ones / (len(self.bits) * 8)
        return {"items": self.n_added, "fill": round(fill, 4), "false_positive_rate": float(f"{fill ** self.k:.2e}")}


# ----------------------------------------------------------------------------- sources

def vngrs_shards(args):
    """Yield (shard_index, parquet source) for the vngrs shards: local paths, or (--source hf)
    remote files that pyarrow reads with HTTP range requests, so only the footer and the
    selected row groups are downloaded (~1/--rg-stride of the 85 GB) and nothing hits the disk."""
    if args.source == "local":
        paths = sorted(glob.glob(os.path.join(args.data_dir, "train-*.parquet")))
        for i, path in enumerate(paths[: args.limit_shards or None]):
            yield i, path
    else:
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
        for i in range(args.limit_shards or N_SHARDS):
            with fs.open(f"datasets/{HF_REPO}/data/train-{i:05d}-of-{N_SHARDS:05d}.parquet", "rb",
                         block_size=4 << 20) as f:
                yield i, f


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


def parse_bella(spec):
    """'akademik-derlem,temiz-oscar:2' -> [('akademik-derlem', None), ('temiz-oscar', 2e9)]."""
    out = []
    for item in filter(None, (s.strip() for s in spec.split(","))):
        name, _, gb = item.partition(":")
        if name not in BELLA_SUBSETS:
            raise SystemExit(f"unknown BellaTurca subset {name!r}; choose from {', '.join(BELLA_SUBSETS)}")
        out.append((name, float(gb) * 1e9 if gb else None))
    return out


def bella_lines(subset, budget, tmp_dir):
    """Yield raw JSONL lines of a BellaTurca subset: every file in full (budget None or larger
    than the subset), else ~budget bytes as evenly spaced 64 MB windows over its files."""
    from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
    files = sorted((f.path, f.size) for f in HfApi().list_repo_tree(BELLA_REPO, repo_type="dataset",
                                                                     path_in_repo=subset)
                   if hasattr(f, "size") and f.path.endswith(".jsonl"))
    total = sum(size for _, size in files)
    if budget is None or budget >= total:
        for path, _ in files:
            local = hf_hub_download(BELLA_REPO, path, repo_type="dataset", local_dir=tmp_dir)
            with open(local, "rb") as f:
                yield from f
            os.remove(local)
        return
    # Split the budget into equal windows (at most 64 MB each) and hand them out to the
    # files in proportion to their size (largest remainder), then spread each file's
    # windows evenly from its start to its end.
    n_total = max(1, math.ceil(budget / BELLA_WINDOW))
    window = budget / n_total
    quota = [n_total * size / total for _, size in files]
    n_win = [int(q) for q in quota]
    for i in sorted(range(len(files)), key=lambda i: quota[i] - n_win[i], reverse=True)[: n_total - sum(n_win)]:
        n_win[i] += 1
    fs = HfFileSystem()
    for (path, size), n in zip(files, n_win):
        if n == 0:
            continue
        span = max(size - window, 0)
        offsets = [round(i * span / max(n - 1, 1)) for i in range(n)]
        with fs.open(f"datasets/{BELLA_REPO}/{path}", "rb", block_size=8 << 20) as f:
            for off in offsets:
                f.seek(off)
                if off:
                    f.readline()                                        # skip the cut-off line
                read = 0
                while read < window:
                    line = f.readline()
                    if not line:
                        break
                    read += len(line)
                    yield line


def jsonl_texts(lines):
    """The "text" field of each JSONL line, skipping malformed or empty lines."""
    for line in lines:
        try:
            text = json.loads(line).get("text")
        except (json.JSONDecodeError, AttributeError, UnicodeDecodeError):
            continue
        if text:
            yield text


# ----------------------------------------------------------------------------- main

def main():
    vocab = ModelConfig().vocab_size
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["local", "hf"], default="local" if LOCAL_DATA.exists() else "hf",
                    help="where the vngrs shards come from (the other corpora always come from HF)")
    ap.add_argument("--data-dir", default=str(LOCAL_DATA), help="local vngrs parquet folder (--source local)")
    ap.add_argument("--tmp-dir", default="/content/hf_tmp", help="download folder for HF files")
    ap.add_argument("--tokenizer", default=str(TOKENIZERS.get(vocab, "")),
                    help=f"defaults to the tokenizer matching config.vocab_size={vocab}")
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    # BellaTurca
    ap.add_argument("--bella", default="",
                    help="BellaTurca subsets, e.g. 'akademik-derlem,ozenli-derlem,temiz-oscar:2' "
                         "(':N' = sample N GB, none = whole subset; empty = skip)")
    ap.add_argument("--bella-val-docs", type=int, default=2000, help="BellaTurca: validation docs per subset")
    # tascib
    ap.add_argument("--tascib-files", type=int, default=0,
                    help="tascib/turkish-llm-dataset: number of JSONL files to use (0 = skip)")
    ap.add_argument("--tascib-val-docs", type=int, default=5000,
                    help="tascib: documents taken for validation from every 20th selected file")
    # vngrs
    ap.add_argument("--rg-stride", type=int, default=5,
                    help="vngrs: read every Nth row group per shard (0 = skip vngrs)")
    ap.add_argument("--limit-shards", type=int, default=0, help="vngrs, for testing: only the first K shards")
    # testing
    ap.add_argument("--max-docs", type=int, default=0,
                    help="for testing: at most K documents per tascib file / BellaTurca subset")
    # dedup
    ap.add_argument("--no-dedup", action="store_true", help="skip duplicate document / sentence removal")
    ap.add_argument("--dedup-min-chars", type=int, default=20,
                    help="only sentences at least this long are deduplicated (0 = every sentence)")
    ap.add_argument("--dedup-log2-bits", type=int, default=33,
                    help="Bloom filter size: 2^N bits (33 = 1 GB RAM, fine for ~600M sentences)")
    args = ap.parse_args()
    bella = parse_bella(args.bella)
    if args.rg_stride <= 0 and args.tascib_files <= 0 and not bella:
        raise SystemExit("nothing to do: set --bella, --tascib-files and/or --rg-stride")

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    if sp.vocab_size() != vocab:
        raise SystemExit(f"tokenizer vocab {sp.vocab_size()} != config.vocab_size {vocab}")
    assert sp.vocab_size() < 2**16, "uint16 storage needs vocab < 65536"
    eos = sp.eos_id()
    dedup = None if args.no_dedup else Deduplicator(args.dedup_log2_bits, min_sentence_chars=args.dedup_min_chars)

    os.makedirs(args.out_dir, exist_ok=True)
    counts = {"train": 0, "val": 0}
    per_source = {}
    files = {split: open(os.path.join(args.out_dir, f"{split}.bin"), "wb") for split in counts}
    print(f"tokenizer={Path(args.tokenizer).name} | bella={args.bella or '-'} | tascib files={args.tascib_files} "
          f"| vngrs: source={args.source} rg-stride={args.rg_stride} "
          f"| dedup={'off' if dedup is None else f'on (min {args.dedup_min_chars} chars)'} -> {args.out_dir}",
          flush=True)
    t0 = time.time()

    def write(docs, split, source):
        """Remove repeats, tokenize, append doc_1 </s> doc_2 </s> ... to the split's uint16 stream."""
        docs = dedup.filter(docs, source) if dedup else [d for d in docs if d]
        if not docs:
            return
        ids = sp.encode(docs, num_threads=os.cpu_count())
        flat = np.concatenate([np.array(doc + [eos], dtype=np.uint16) for doc in ids])
        flat.tofile(files[split])
        counts[split] += len(flat)
        c = per_source.setdefault(source, {"train": 0, "val": 0})
        c[split] += len(flat)

    def write_jsonl(texts, source, val_docs):
        """First val_docs texts -> val, the rest -> train, in batches of ENCODE_BATCH."""
        val, batch = [], []
        for n, text in enumerate(texts):
            if args.max_docs and n >= args.max_docs:
                break
            if n < val_docs:
                val.append(text)
                if len(val) == val_docs:
                    write(val, "val", source)
                    val = []
                continue
            batch.append(text)
            if len(batch) >= ENCODE_BATCH:
                write(batch, "train", source)
                batch = []
        write(val, "val", source)
        write(batch, "train", source)

    def progress(label):
        removed = ""
        if dedup:
            st = dedup.stats
            removed = (f" | repeats removed: {sum(s['docs_repeated'] for s in st.values()):,} docs, "
                       f"{sum(s['sentences_removed'] for s in st.values()):,} sentences")
        print(f"[{label}] train={counts['train'] / 1e9:.3f}B val={counts['val'] / 1e6:.1f}M tokens{removed} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    # ---- 1. BellaTurca (JSONL) ----
    for subset, budget in bella:
        what = "all" if budget is None else f"~{budget / 1e9:g} GB sample"
        print(f"bella {subset}: {what}", flush=True)
        write_jsonl(jsonl_texts(bella_lines(subset, budget, args.tmp_dir)), f"bella/{subset}", args.bella_val_docs)
        progress(f"bella {subset}")

    # ---- 2. tascib/turkish-llm-dataset (JSONL) ----
    selected = []
    if args.tascib_files > 0:
        from huggingface_hub import hf_hub_download
        selected = tascib_selection(args.tascib_files)
        print(f"tascib: {len(selected)} files selected ({selected[0]} ... {selected[-1]})", flush=True)
        for fi, rel in enumerate(selected):
            path = hf_hub_download(TASCIB_REPO, rel, repo_type="dataset", local_dir=args.tmp_dir)
            with open(path, "rb") as f:
                write_jsonl(jsonl_texts(f), "tascib", args.tascib_val_docs if fi % VAL_EVERY == 0 else 0)
            os.remove(path)                                         # disk stays at ~1 file
            progress(f"tascib file {fi + 1}/{len(selected)}")

    # ---- 3. vngrs-web-corpus (parquet) ----
    if args.rg_stride > 0:
        import pyarrow.parquet as pq
        for si, source in vngrs_shards(args):
            pf = pq.ParquetFile(source)
            for j, rg in enumerate(range(0, pf.metadata.num_row_groups, args.rg_stride)):
                split = "val" if (si % VAL_EVERY == 0 and j == 0) else "train"
                write(pf.read_row_group(rg, columns=["text"]).column("text").to_pylist(), split, "vngrs")
            progress(f"vngrs shard {si + 1}")

    for f in files.values():
        f.close()
    bloom = dedup.report() if dedup else None
    meta = {"vocab_size": sp.vocab_size(), "eos_id": eos, "dtype": "uint16",
            "tokenizer": str(Path(args.tokenizer).resolve()), "source": args.source,
            "bella": args.bella, "tascib_files": len(selected), "rg_stride": args.rg_stride,
            "dedup": None if dedup is None else {"min_sentence_chars": args.dedup_min_chars,
                                                 "filter": bloom, "per_source": dedup.stats},
            "tokens": counts, "tokens_per_source": per_source}
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    if dedup:
        print("dedup summary:")
        for source, s in dedup.stats.items():
            kept = s["chars_out"] / max(s["chars_in"], 1)
            print(f"  {source:24s} docs in {s['docs_in']:>10,} | repeated docs {s['docs_repeated']:>9,} "
                  f"| emptied {s['docs_emptied']:>8,} | sentences removed {s['sentences_removed']:>11,} "
                  f"of {s['sentences_checked']:>11,} | text kept {kept:.1%}")
        print("  bloom filter:", bloom)
    print("done:", json.dumps({k: meta[k] for k in ("tokens", "tokens_per_source")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
