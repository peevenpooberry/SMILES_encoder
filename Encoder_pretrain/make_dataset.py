#!/usr/bin/env python

from pathlib import Path
import requests
from tqdm import tqdm
import numpy as np
import gzip
import logging
import argparse

# ==========================================
# CONFIGURATION
# ==========================================

parser = argparse.ArgumentParser(
    description="PubChem SMILES dataset download and creation of train, val, test files",
)

parser.add_argument("-p", "--pubchem_output", type=str, default="CID-SMILES.gz", help="Name of PubChem SMILES dataset .gz file")
parser.add_argument("-c", "--count", type=int, default=10_000_000, help="How many total random lines of the dataset will be used")
parser.add_argument("-t", "--train_split", type=float, default=0.85, help="Portion of chosen lines to be used in training")
parser.add_argument("-v", "--val_split", type=float, default=0.15, help="Portion of chosen lines in training to be used as validation data")
parser.add_argument("-s", "--seed", type=int, default=43, help="What random seed is used for randomizing lines between data split")
parser.add_argument("-o", "--output_dir", type=str, default=Path(__file__).resolve().parent, help="The directory to create files in")  

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(message)s",
    handlers=[logging.FileHandler("app.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# ==========================================
# FUNCTIONS
# ==========================================

def get_pubchem_smiles(out_path: Path):
    url = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz"
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(tmp_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as pbar:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
                    pbar.update(len(chunk))
        tmp_path.replace(out_path) 
        logger.info("Download Successful!")
    except requests.exceptions.RequestException as e:
        logger.error(f"Request failed: {e}")
        tmp_path.unlink(missing_ok=True)
        raise SystemExit(1)

# ==========================================
# MAIN
# ==========================================

def main():
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    out_path = output_dir / args.pubchem_output
    if not out_path.is_file():
        logger.info("Downloading PubChem SMILES")
        get_pubchem_smiles(out_path)

    logger.info(f"Parsing File")
    line_count = 0
    try:
        with gzip.open(out_path, "rb") as f:
            for _ in f:
                line_count += 1
    except FileNotFoundError:
        logger.error(f"File not found: {out_path}")
        raise SystemExit(1)
    except (EOFError, gzip.BadGzipFile, OSError) as e:
        logger.error(f"Corrupt or truncated gzip {out_path} after {line_count} lines: {type(e).__name__}: {e}")
        raise SystemExit(1)


    logger.info(f"Total lines in file: {line_count:,}")

    seed = args.seed
    low = 0
    count = args.count
    high = line_count
    train_split = args.train_split
    val_split = args.val_split

    if count > line_count:
        logger.error("More rows selected than lines in the PubChem SMILES dataset!")
        raise SystemExit(1)

    if (train_split <= 0 or train_split >= 1) or (val_split <= 0 or val_split >= 1):
        logger.error("Incorrect values given to train split or val split."
                     + "\nValues must be between (0, 1)!"
                     )
        raise SystemExit(1)

    rng = np.random.default_rng(seed)
    selected_lines = set(rng.choice(np.arange(low, high), size=count, replace=False))

    logger.info(f"Selecting {count:,} random SMILES")
    smiles = []
    with gzip.open(out_path, "rt", encoding="utf-8") as file:
        for idx, line in enumerate(file):
            if len(selected_lines) == 0:
                break
            if idx not in selected_lines:
                continue
            selected_lines.discard(idx)

            cleaned_line = line.split()[1]
            if len(cleaned_line) <= 120 and len(cleaned_line) >= 5:
                smiles.append(cleaned_line)

    rng.shuffle(smiles)
    split_idx = round((len(smiles) - 1) * train_split)
    train_val = smiles[:split_idx]
    test_smiles = smiles[split_idx:]

    val_idx = round((len(train_val) - 1) * val_split)
    val_smiles = train_val[:val_idx]
    train_smiles = train_val[val_idx:]

    print(f"# Train SMILES: {len(train_smiles)}")
    print(f"# Val SMILES: {len(val_smiles)}")
    print(f"# Test SMILES: {len(test_smiles)}")
        
    logger.info(f"Writing SMILES to output dir {output_dir}")

    with open(output_dir / "train.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(train_smiles) + "\n")

    with open(output_dir / "val.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(val_smiles) + "\n")

    with open(output_dir / "test.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(test_smiles) + "\n")

    logger.info("Finished writing SMILES")

if __name__ == "__main__":
    main()
