#!/usr/bin/env python
"""Masked-LM pretraining of a small BERT on SMILES strings.

Expects train.txt and val.txt (one SMILES per line) in --input_dir.
If vocab.txt is missing it is built from train + val.

Example:
    python pretrain_smiles_bert.py -i test -e 6 -b 64
"""

import argparse
import copy
import itertools
import logging
import re
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; just write the PNG
import matplotlib.pyplot as plt
import torch
from rdkit import Chem, RDLogger
from torch.utils.data import DataLoader, Dataset
from transformers import BertConfig, BertForMaskedLM, get_linear_schedule_with_warmup

RDLogger.DisableLog("rdApp.*")
logger = logging.getLogger("pretrain")

# ==========================================
# CONFIGURATION
# ==========================================
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]

# Order matters: bracket atoms, ring-closure %nn, and ">>" come first,
# then the two-letter atoms Cl/Br, then single characters.
SMILES_PATTERN = re.compile(
    r"(\[[^\]]+\]"  # bracket atoms: [C@@H], [Na+], [13CH3]
    r"|%\d{2}"  # two-digit ring closures: %10
    r"|>>"  # reaction arrow
    r"|Br|Cl"  # two-letter organic-subset atoms
    r"|[A-Za-z]"  # B C N O P S F I b c n o s p
    r"|\d"  # single-digit ring closures
    r"|[()=#\-+\\/:~@?>*$.])"  # bonds, branches, dot, etc.
)


def parse_args():
    p = argparse.ArgumentParser(description="Masked-LM pretraining of BERT on SMILES.")
    p.add_argument("-i", "--input_dir", type=Path, default=Path(__file__).resolve().parent,
                   help="Directory with train.txt, val.txt (and optionally vocab.txt)")
    p.add_argument("-o", "--output_dir", type=Path, default=Path("./runs/smiles_bert"),
                   help="Where the log, checkpoint and loss curve are written")
    p.add_argument("-m", "--max_len", type=int, default=100, help="Max tokens incl. [CLS]/[SEP]")
    p.add_argument("-e", "--epochs", type=int, default=10)
    p.add_argument("-l", "--learn_rate", type=float, default=5e-4)
    p.add_argument("-b", "--batch_size", type=int, default=64)
    p.add_argument("-w", "--num_workers", type=int, default=0,
                   help="DataLoader workers (SMILES randomization is CPU work; try 2-4)")
    p.add_argument("-s", "--seed", type=int, default=43)
    p.add_argument("--log_every", type=int, default=100, help="Log every N training batches")
    p.add_argument("--benchmark_batches", type=int, default=20,
                   help="Batches to time before training for the estimate (0 = skip)")
    return p.parse_args()


# ==========================================
# TOKENIZER / VOCAB
# ==========================================
def tokenize(smiles: str) -> list[str]:
    """Split a SMILES string into atom-level tokens."""
    tokens = SMILES_PATTERN.findall(smiles)
    if "".join(tokens) != smiles:
        raise ValueError(f"Tokenization lost characters for: {smiles}")
    return tokens


def is_tokenizable(smiles: str) -> bool:
    try:
        tokenize(smiles)
        return True
    except ValueError:
        return False


def load_vocab(vocab_path) -> dict[str, int]:
    """Read vocab.txt (one token per line). Line number = token id."""
    token2id = {}
    with open(vocab_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            tok = line.strip()
            if tok:
                token2id.setdefault(tok, i)
    return token2id


def build_vocab(smiles_lists, vocab_path) -> None:
    tokens = set()
    for smiles_list in smiles_lists:
        for s in smiles_list:
            tokens.update(tokenize(s))
    with open(vocab_path, "w", encoding="utf-8") as f:
        for t in SPECIAL_TOKENS + sorted(tokens):
            f.write(t + "\n")
    logger.info(f"Built vocab with {len(tokens)} tokens + {len(SPECIAL_TOKENS)} specials -> {vocab_path}")


class SmilesTokenizer:
    def __init__(self, vocab_path):
        self.token2id = load_vocab(vocab_path)
        missing = [t for t in SPECIAL_TOKENS if t not in self.token2id]
        if missing:
            raise ValueError(f"vocab file {vocab_path} is missing special tokens: {missing}")
        self.id2token = {i: t for t, i in self.token2id.items()}
        self.pad_id = self.token2id["[PAD]"]
        self.unk_id = self.token2id["[UNK]"]
        self.cls_id = self.token2id["[CLS]"]
        self.sep_id = self.token2id["[SEP]"]
        self.mask_id = self.token2id["[MASK]"]

    @property
    def vocab_size(self) -> int:
        # max id + 1, so blank lines in vocab.txt can't make the embedding too small
        return max(self.token2id.values()) + 1

    def encode(self, smiles, max_length, add_special_tokens: bool = True, pad: bool = False) -> list[int]:
        ids = [self.token2id.get(t, self.unk_id) for t in tokenize(smiles)]
        if add_special_tokens:
            if max_length is not None:
                ids = ids[: max_length - 2]
            ids = [self.cls_id] + ids + [self.sep_id]
        elif max_length is not None:
            ids = ids[:max_length]
        if pad and max_length is not None:
            ids += [self.pad_id] * (max_length - len(ids))
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        specials = {self.pad_id, self.cls_id, self.sep_id, self.mask_id}
        toks = [self.id2token.get(i, "[UNK]") for i in ids
                if not (skip_special_tokens and i in specials)]
        return "".join(toks)


# ==========================================
# DATA
# ==========================================
class SmilesDataset(Dataset):
    def __init__(self, smiles: list[str], randomize: bool = False):
        self.smiles = smiles
        self.randomize = randomize

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        smi = self.smiles[idx]
        if self.randomize:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                smi = Chem.MolToSmiles(mol, doRandom=True)
        return smi


def mask_tokens(
    input_ids: torch.Tensor,  # (B, L) encoder ids
    special_mask: torch.Tensor,  # (B, L) bool, True = never mask (CLS/SEP/PAD)
    mask_id: int,
    random_ids: torch.Tensor,  # 1D tensor of ids allowed as random replacements
    mask_prob: float = 0.15,
    p_mask: float = 0.8,  # of selected tokens -> [MASK]
    p_random: float = 0.1,  # of selected tokens -> random token (rest unchanged)
    generator: torch.Generator | None = None,
):
    """BERT-style 80/10/10 corruption. Returns (corrupted_ids, mlm_labels).

    mlm_labels holds the original id at masked positions and -100 elsewhere.
    """
    ids = input_ids.clone()
    B, L = ids.shape

    selected = (torch.rand(B, L, generator=generator) < mask_prob) & ~special_mask

    # Guarantee at least one masked token per sequence
    empty = ~selected.any(dim=1)
    for b in empty.nonzero(as_tuple=True)[0]:
        candidates = (~special_mask[b]).nonzero(as_tuple=True)[0]
        if len(candidates) > 0:
            pick = candidates[torch.randint(len(candidates), (1,), generator=generator)]
            selected[b, pick] = True

    labels = torch.full_like(ids, -100)
    labels[selected] = ids[selected]

    r = torch.rand(B, L, generator=generator)
    to_mask = selected & (r < p_mask)
    to_random = selected & (r >= p_mask) & (r < p_mask + p_random)

    ids[to_mask] = mask_id
    n_random = int(to_random.sum())
    if n_random > 0:
        ids[to_random] = random_ids[torch.randint(len(random_ids), (n_random,), generator=generator)]
    return ids, labels


class MaskedSmilesCollator:
    """Turns a list of SMILES strings into a padded, masked batch.

    input_ids      : [CLS] corrupted_tokens [SEP] (+ padding)
    attention_mask : 1 for real tokens
    mlm_labels     : original id at masked positions, -100 elsewhere
    (decoder_* / labels are kept for a future encoder-decoder; BertForMaskedLM ignores them)

    If `seed` is given, masking uses a local generator re-seeded on every call, so the
    validation set is corrupted identically each epoch without touching the global RNG.
    """

    def __init__(self, tokenizer, max_length, mask_prob=0.15, p_mask=0.8, p_random=0.1, seed=None):
        self.tok = tokenizer
        self.max_length = max_length
        self.mask_prob = mask_prob
        self.p_mask = p_mask
        self.p_random = p_random
        self.seed = seed

        special_ids = {tokenizer.pad_id, tokenizer.unk_id, tokenizer.cls_id,
                       tokenizer.sep_id, tokenizer.mask_id}
        self.random_ids = torch.tensor([i for i in tokenizer.id2token if i not in special_ids])

    def __call__(self, batch: list[str]):
        tok = self.tok
        generator = None
        if self.seed is not None:
            generator = torch.Generator().manual_seed(self.seed)

        # leave room for CLS and SEP
        bodies = [tok.encode(s, max_length=self.max_length - 2, add_special_tokens=False)
                  for s in batch]
        B = len(bodies)
        L = max(len(b) for b in bodies) + 2  # CLS + body + SEP

        enc = torch.full((B, L), tok.pad_id, dtype=torch.long)
        dec_in = torch.full((B, L), tok.pad_id, dtype=torch.long)
        labels = torch.full((B, L), -100, dtype=torch.long)
        attn = torch.zeros((B, L), dtype=torch.long)

        for i, body in enumerate(bodies):
            n = len(body)
            body_t = torch.tensor(body, dtype=torch.long)

            enc[i, 0] = tok.cls_id
            enc[i, 1:n + 1] = body_t
            enc[i, n + 1] = tok.sep_id
            attn[i, :n + 2] = 1

            dec_in[i, 0] = tok.cls_id
            dec_in[i, 1:n + 1] = body_t

            labels[i, :n] = body_t
            labels[i, n] = tok.sep_id

        # Never mask CLS / SEP / PAD
        special_mask = (enc == tok.pad_id) | (enc == tok.cls_id) | (enc == tok.sep_id)

        corrupted, mlm_labels = mask_tokens(
            enc, special_mask, tok.mask_id, self.random_ids,
            self.mask_prob, self.p_mask, self.p_random, generator=generator,
        )

        return {
            "input_ids": corrupted,
            "attention_mask": attn,
            "decoder_input_ids": dec_in,
            "decoder_attention_mask": (dec_in != tok.pad_id).long(),
            "labels": labels,
            "mlm_labels": mlm_labels,
        }


# ==========================================
# TIMING HELPERS
# ==========================================
def fmt_time(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


class BatchTimer:
    """Wall-clock time per batch (includes data loading), ignoring the first `skip` batches
    because they carry one-off costs (worker start-up, CUDA init, kernel autotuning)."""

    def __init__(self, skip: int = 3):
        self.skip = skip
        self.laps: list[float] = []
        self._t = time.perf_counter()

    def start(self):
        self._t = time.perf_counter()

    def lap(self) -> float:
        now = time.perf_counter()
        dt = now - self._t
        self._t = now
        self.laps.append(dt)
        return dt

    @property
    def mean(self) -> float | None:
        laps = self.laps[self.skip:] if len(self.laps) > self.skip else self.laps
        return sum(laps) / len(laps) if laps else None


# ==========================================
# TRAINING
# ==========================================
def run_batch(batch: dict, model: BertForMaskedLM, device: str) -> torch.Tensor:
    out = model(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        labels=batch["mlm_labels"].to(device),  # -100 = ignored positions
    )
    return out.loss


def train_one_epoch(model, loader, optimizer, scheduler, device, epoch, epochs, log_every):
    model.train()
    n_batches = len(loader)
    total = 0.0
    timer = BatchTimer()
    timer.start()
    for i, batch in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        loss = run_batch(batch, model, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total += loss.item()  # .item() also syncs the GPU, so timings are accurate
        timer.lap()

        if i % log_every == 0 or i == n_batches:
            avg = timer.mean
            logger.info(
                f"Epoch {epoch}/{epochs} | batch {i}/{n_batches} | "
                f"loss {total / i:.4f} | lr {scheduler.get_last_lr()[0]:.2e} | "
                f"{avg:.3f}s/batch | epoch ETA {fmt_time(avg * (n_batches - i))}"
            )
    return total / n_batches, timer.mean


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total = 0.0
    timer = BatchTimer()
    timer.start()
    for batch in loader:
        total += run_batch(batch, model, device).item()
        timer.lap()
    return total / len(loader), timer.mean


def benchmark(model, train_loader, val_loader, device, n_batches, warmup=3):
    """Time real train/eval steps on a throwaway copy of the model.

    The real model and optimizer are untouched, so training starts from scratch.
    Returns (seconds per train batch, seconds per val batch).
    """
    m = copy.deepcopy(model)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-5)

    m.train()
    t = BatchTimer(skip=warmup)
    t.start()
    for batch in itertools.islice(train_loader, n_batches + warmup):
        opt.zero_grad(set_to_none=True)
        loss = run_batch(batch, m, device)
        loss.backward()
        opt.step()
        loss.item()
        t.lap()
    train_t = t.mean

    m.eval()
    t = BatchTimer(skip=min(warmup, 1))
    t.start()
    with torch.no_grad():
        for batch in itertools.islice(val_loader, n_batches + 1):
            run_batch(batch, m, device).item()
            t.lap()
    val_t = t.mean

    del m, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return train_t, val_t


def log_estimate(train_t, val_t, n_train, n_val, epochs, header="Estimate"):
    epoch_t = train_t * n_train + val_t * n_val
    logger.info(
        f"{header}: {train_t:.3f}s/train batch x {n_train} batches + "
        f"{val_t:.3f}s/val batch x {n_val} batches = {fmt_time(epoch_t)}/epoch; "
        f"{epochs} epochs ~ {fmt_time(epoch_t * epochs)}"
    )


def plot_losses(train_losses, val_losses, path):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, train_losses, marker="o", label="Train")
    plt.plot(epochs, val_losses, marker="s", label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("MLM cross-entropy loss")
    plt.title("SMILES BERT pretraining")
    plt.xticks(list(epochs))
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def setup_logging(log_file: Path):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler()],
    )


# ==========================================
# MAIN
# ==========================================
def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(args.output_dir / "pretrain.log")
    logger.info(f"Arguments: {vars(args)}")

    torch.manual_seed(args.seed)

    # ---------- Load data ----------
    input_dir = args.input_dir
    logger.info(f"Loading datasets from {input_dir}")

    def read_lines(name):
        with open(input_dir / name, encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    train_smiles = read_lines("train.txt")
    val_smiles = read_lines("val.txt")

    n_before = len(train_smiles) + len(val_smiles)
    train_smiles = [s for s in train_smiles if is_tokenizable(s)]
    val_smiles = [s for s in val_smiles if is_tokenizable(s)]
    dropped = n_before - len(train_smiles) - len(val_smiles)
    if dropped:
        logger.warning(f"Dropped {dropped} SMILES that the tokenizer could not parse")
    logger.info(f"Train: {len(train_smiles):,} | Val: {len(val_smiles):,}")

    vocab_path = input_dir / "vocab.txt"
    if not vocab_path.is_file():
        logger.info("vocab.txt not found, building it from train + val")
        build_vocab([train_smiles, val_smiles], vocab_path)
    tok = SmilesTokenizer(vocab_path)
    logger.info(f"Vocab size: {tok.vocab_size}")

    train_ds = SmilesDataset(train_smiles, randomize=True)
    val_ds = SmilesDataset(val_smiles, randomize=False)

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True,
                              collate_fn=MaskedSmilesCollator(tok, args.max_len, seed=None),
                              **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False,
                            collate_fn=MaskedSmilesCollator(tok, args.max_len, seed=0),
                            **loader_kwargs)
    n_train, n_val = len(train_loader), len(val_loader)
    logger.info(f"{n_train} train batches, {n_val} val batches (batch size {args.batch_size})")

    # ---------- Model ----------
    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    logger.info(f"Using {device} for training")

    config = BertConfig(
        vocab_size=tok.vocab_size,
        hidden_size=256,
        num_hidden_layers=6,
        num_attention_heads=8,
        intermediate_size=1024,
        max_position_embeddings=args.max_len,
        pad_token_id=tok.pad_id,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
    )
    model = BertForMaskedLM(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Parameters: {n_params / 1e6:.1f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learn_rate, weight_decay=0.01)
    total_steps = args.epochs * n_train
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.06 * total_steps), num_training_steps=total_steps
    )

    # ---------- Time estimate ----------
    if args.benchmark_batches > 0:
        logger.info(f"Benchmarking {args.benchmark_batches} batches (on a throwaway model copy)")
        train_t, val_t = benchmark(model, train_loader, val_loader, device, args.benchmark_batches)
        if train_t and val_t:
            log_estimate(train_t, val_t, n_train, n_val, args.epochs, header="Initial estimate")
        else:
            logger.warning("Not enough batches to benchmark; skipping initial estimate")

    # ---------- Training ----------
    logger.info("Beginning training")
    train_losses, val_losses = [], []
    best_val = float("inf")
    best_dir = args.output_dir / "smiles_bert_best"
    start = time.perf_counter()

    try:
        for epoch in range(1, args.epochs + 1):
            ep_start = time.perf_counter()
            tr, train_t = train_one_epoch(model, train_loader, optimizer, scheduler,
                                          device, epoch, args.epochs, args.log_every)
            va, val_t = evaluate(model, val_loader, device)
            train_losses.append(tr)
            val_losses.append(va)

            ep_time = time.perf_counter() - ep_start
            remaining = (args.epochs - epoch) * ep_time
            logger.info(
                f"Epoch {epoch:2d}/{args.epochs} done | train loss {tr:.4f} | val loss {va:.4f} | "
                f"epoch time {fmt_time(ep_time)} | elapsed {fmt_time(time.perf_counter() - start)} | "
                f"remaining ~ {fmt_time(remaining)}"
            )

            if va < best_val:
                best_val = va
                model.save_pretrained(best_dir)
                shutil.copy(vocab_path, best_dir / "vocab.txt")
                logger.info(f"New best val loss {va:.4f}; saved to {best_dir}")
    except KeyboardInterrupt:
        logger.warning("Interrupted by user; saving loss curve for completed epochs")

    logger.info(f"Total training time: {fmt_time(time.perf_counter() - start)}")
    if train_losses:
        plot_losses(train_losses, val_losses, args.output_dir / "loss_curve.png")
        logger.info(f"Saved loss curve to {args.output_dir / 'loss_curve.png'}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Training failed")
        raise