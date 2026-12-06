#!/usr/bin/env python
"""Compute RDKit property labels for the train/val/test SMILES from encoder pretraining.

Reads   <input_dir>/{train,val,test}.txt    one SMILES per line
Writes  <output_dir>/{train,val,test}.csv.gz   columns: smiles + one column per label
        (plain .csv with --no-gzip)

SMILES are written exactly as read (not canonicalized), so they still match the
pretraining vocabulary. SMILES that RDKit cannot parse are dropped and listed in
<output_dir>/<split>_invalid.txt.

Example:
    python make_dataset.py -i ../Encoder_pretrain/test -o labeled -w 4
"""

import argparse
import csv
import gzip
import logging
import os
import time
from itertools import islice
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

try:
    from tqdm import tqdm
except ImportError:  # the progress bar is optional
    tqdm = None

# Silences RDKit parse warnings. This sits at module level (not in main) so that
# multiprocessing workers, which re-import this file on Windows, are silenced too.
RDLogger.DisableLog("rdApp.*")

# ==========================================
# CONFIGURATION
# ==========================================
# (column name, function(mol), decimals to round to; None = integer count)
LABELS = [
    ("RingCount",            rdMolDescriptors.CalcNumRings,             None),
    ("MolWt",                Descriptors.MolWt,                         4),
    ("MolLogP",              Descriptors.MolLogP,                       4),
    ("NumHAcceptors",        rdMolDescriptors.CalcNumHBA,               None),
    ("NumHDonors",           rdMolDescriptors.CalcNumHBD,               None),
    ("TPSA",                 rdMolDescriptors.CalcTPSA,                 4),
    ("NumRotatableBonds",    rdMolDescriptors.CalcNumRotatableBonds,    None),
    ("NumAtomStereoCenters", rdMolDescriptors.CalcNumAtomStereoCenters, None),
]
LABEL_NAMES = [name for name, _, _ in LABELS]

logger = logging.getLogger("make_dataset")


def parse_args():
    p = argparse.ArgumentParser(description="Compute RDKit property labels for SMILES splits.")
    p.add_argument("-i", "--input_dir", type=Path, default=Path("."),
                   help="Folder containing train.txt, val.txt, test.txt")
    p.add_argument("-o", "--output_dir", type=Path, default=Path("./labeled"),
                   help="Where the labeled CSV files are written")
    p.add_argument("-s", "--splits", nargs="+", default=["train", "val", "test"],
                   help="Which split files to process")
    p.add_argument("-w", "--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="Worker processes")
    p.add_argument("-c", "--chunk_size", type=int, default=2000,
                   help="SMILES handed to a worker at a time")
    p.add_argument("--gzip", action=argparse.BooleanOptionalAction, default=True,
                   help="Write .csv.gz instead of .csv (use --no-gzip for plain CSV)")
    p.add_argument("--limit", type=int, default=None,
                   help="Only process the first N SMILES of each split (for a quick test)")
    return p.parse_args()


def setup_logging(log_file: Path):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler()],
    )


# ==========================================
# FUNCTIONS
# ==========================================
def compute_chunk(chunk):
    """Worker: labels for a list of SMILES. Returns (chunk, rows); a row is None if unusable."""
    rows = []
    for smi in chunk:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            rows.append(None)
            continue
        try:
            rows.append([int(fn(mol)) if nd is None else round(float(fn(mol)), nd)
                         for _, fn, nd in LABELS])
        except Exception:  # RDKit occasionally fails on odd molecules; treat them as invalid
            rows.append(None)
    return chunk, rows


def read_smiles(path: Path, limit=None):
    """Yield non-empty, stripped lines, optionally only the first `limit`."""
    with open(path, encoding="utf-8") as f:
        lines = (line.strip() for line in f)
        lines = (line for line in lines if line)
        yield from (islice(lines, limit) if limit else lines)


def read_chunks(path: Path, chunk_size: int, limit=None):
    it = read_smiles(path, limit)
    while True:
        chunk = list(islice(it, chunk_size))
        if not chunk:
            return
        yield chunk


class RunningStats:
    """Streaming mean/std/min/max per label, as a sanity check on the output."""

    def __init__(self, n):
        self.n = 0
        self.s, self.ss = np.zeros(n), np.zeros(n)
        self.lo, self.hi = np.full(n, np.inf), np.full(n, -np.inf)

    def update(self, rows):
        if not rows:
            return
        a = np.asarray(rows, dtype=np.float64)
        self.n += len(a)
        self.s += a.sum(axis=0)
        self.ss += (a ** 2).sum(axis=0)
        self.lo = np.minimum(self.lo, a.min(axis=0))
        self.hi = np.maximum(self.hi, a.max(axis=0))

    def log(self):
        if self.n == 0:
            return
        mean = self.s / self.n
        std = np.sqrt(np.maximum(self.ss / self.n - mean ** 2, 0.0))
        for i, name in enumerate(LABEL_NAMES):
            logger.info(f"    {name:<22} mean {mean[i]:>9.3f} | std {std[i]:>8.3f} | "
                        f"min {self.lo[i]:>9.3f} | max {self.hi[i]:>9.3f}")


def process_split(split: str, args, pool):
    in_path = args.input_dir / f"{split}.txt"
    out_path = args.output_dir / f"{split}.csv{'.gz' if args.gzip else ''}"
    tmp_path = out_path.with_name(out_path.name + ".part")  # renamed on success, so a crash can't leave a truncated file
    bad_path = args.output_dir / f"{split}_invalid.txt"

    total = sum(1 for _ in read_smiles(in_path, args.limit))
    logger.info(f"[{split}] {total:,} SMILES from {in_path}")

    n_ok = n_bad = 0
    stats = RunningStats(len(LABELS))
    pbar = tqdm(total=total, desc=split, unit="mol") if tqdm else None
    t0 = time.perf_counter()

    opener = gzip.open if args.gzip else open
    with opener(tmp_path, "wt", newline="", encoding="utf-8") as fout, \
            open(bad_path, "w", encoding="utf-8") as fbad:
        writer = csv.writer(fout)
        writer.writerow(["smiles"] + LABEL_NAMES)

        # imap (not imap_unordered) keeps rows in the same order as the input file
        for i, (chunk, rows) in enumerate(
                pool.imap(compute_chunk, read_chunks(in_path, args.chunk_size, args.limit)), 1):
            good = []
            for smi, row in zip(chunk, rows):
                if row is None:
                    fbad.write(smi + "\n")
                    n_bad += 1
                else:
                    writer.writerow([smi] + row)
                    good.append(row)
            n_ok += len(good)
            stats.update(good)
            if pbar:
                pbar.update(len(chunk))
            elif i % 50 == 0:
                logger.info(f"[{split}] {n_ok + n_bad:,}/{total:,}")

    os.replace(tmp_path, out_path)  # both files are closed here, so the gzip trailer is written
    if pbar:
        pbar.close()
    if n_bad == 0:
        bad_path.unlink()  # nothing invalid, no need to leave an empty file behind

    elapsed = time.perf_counter() - t0
    logger.info(f"[{split}] wrote {n_ok:,} rows to {out_path} in {elapsed:.1f}s "
                f"({n_ok / max(elapsed, 1e-9):,.0f} mol/s); dropped {n_bad:,} invalid"
                + (f" (see {bad_path})" if n_bad else ""))
    stats.log()
    return n_ok, n_bad


# ==========================================
# MAIN
# ==========================================
def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(args.output_dir / "make_dataset.log")
    logger.info(f"Arguments: {vars(args)}")

    missing = [s for s in args.splits if not (args.input_dir / f"{s}.txt").is_file()]
    if missing:
        logger.error(f"Missing input file(s) in {args.input_dir}: {[f'{s}.txt' for s in missing]}")
        raise SystemExit(1)

    logger.info(f"Labels: {LABEL_NAMES}")
    with Pool(args.workers) as pool:
        for split in args.splits:
            process_split(split, args, pool)
    logger.info("Done")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        logger.exception("make_dataset failed")
        raise