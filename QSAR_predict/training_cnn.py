#!/usr/bin/env python3
"""Fine-tune the pretrained SMILES BERT encoder plus a 1D-CNN head to predict RDKit property labels.

Needs pretrain_smiles_bert.py in the same folder, and the labeled files from make_dataset.py
(train/val/test .csv.gz or .csv, columns: smiles + one column per label).

Training is staged so the randomly initialised CNN cannot wreck the pretrained encoder:
  stage 1  encoder frozen (and in eval mode), only the CNN head trains
  stage 2  the top --top_layers encoder layers are unfrozen
  stage 3  every encoder layer and the embeddings are unfrozen
Each parameter group has its own learning rate (head > top layers > lower layers) and its own
schedule: 0 until it is unfrozen, then a short warmup, then linear decay. Gradients are clipped
separately for the head and the encoder, so a large head gradient can't shrink the encoder's.

Example:
    python train_encoder_cnn.py -d labeled -e runs/smiles_bert/smiles_bert_best -w 4
    python train_encoder_cnn.py -d labeled -e runs/smiles_bert/smiles_bert_best -w 4 --resume
"""

import argparse
import copy
import csv
import gzip
import json
import logging
import shutil
import time
from itertools import islice
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNGs without needing a display
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset
from transformers import BertModel

# pieces shared with the pretraining script (keep both files in the same folder)
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Encoder_pretrain"))

from training import (BatchTimer, ResumableBatchSampler, SmilesTokenizer,
                      fmt_time, is_tokenizable)

logger = logging.getLogger("train_cnn")

STAGE_NAMES = {1: "head only", 2: "head + top encoder layers", 3: "all layers"}


# ==========================================
# CONFIGURATION
# ==========================================
def parse_args():
    p = argparse.ArgumentParser(description="Staged fine-tuning of BERT encoder + 1D-CNN head.")
    # paths
    p.add_argument("-d", "--data_dir", type=Path, default=Path("labeled"),
                   help="Folder with train/val/test .csv.gz (or .csv) from make_dataset.py")
    p.add_argument("-e", "--encoder_dir", type=Path, default=Path("runs/smiles_bert/smiles_bert_best"),
                   help="Pretrained encoder folder (save_pretrained output, with vocab.txt)")
    p.add_argument("-o", "--output_dir", type=Path, default=Path("runs/smiles_cnn"))
    # staged schedule
    p.add_argument("--epochs_head", type=int, default=3, help="Stage 1 epochs (encoder frozen)")
    p.add_argument("--epochs_top", type=int, default=3, help="Stage 2 epochs (top layers unfrozen)")
    p.add_argument("--epochs_all", type=int, default=4, help="Stage 3 epochs (everything unfrozen)")
    p.add_argument("--top_layers", type=int, default=2, help="Encoder layers unfrozen in stage 2")
    # optimisation
    p.add_argument("-b", "--batch_size", type=int, default=128)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--lr_encoder", type=float, default=5e-5, help="LR of the top encoder layer")
    p.add_argument("--lr_decay", type=float, default=0.8,
                   help="Each lower encoder layer gets this factor times the LR of the layer above")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.05,
                   help="Fraction of a group's active steps spent warming up after it is unfrozen")
    p.add_argument("--clip_head", type=float, default=1.0, help="Max grad norm for the CNN head")
    p.add_argument("--clip_encoder", type=float, default=1.0, help="Max grad norm for the encoder")
    p.add_argument("--loss", choices=["huber", "mse"], default="huber")
    # CNN head
    p.add_argument("--channels", type=int, default=256, help="Filters per convolution")
    p.add_argument("--kernels", type=int, nargs="+", default=[3, 5, 7], help="Odd kernel sizes")
    p.add_argument("--dropout", type=float, default=0.2)
    # data
    p.add_argument("--max_len", type=int, default=None, help="Default: the encoder's position limit")
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True,
                   help="Randomize the SMILES string of training molecules each time (labels don't change)")
    p.add_argument("--train_max", type=int, default=None, help="Use only the first N training molecules")
    p.add_argument("--val_max", type=int, default=100_000,
                   help="Molecules used for per-epoch validation (0 = all)")
    p.add_argument("--test_max", type=int, default=None, help="Use only the first N test molecules")
    p.add_argument("-w", "--num_workers", type=int, default=0)
    p.add_argument("-s", "--seed", type=int, default=43)
    # bookkeeping
    p.add_argument("--log_every", type=int, default=100, help="Log every N training batches")
    p.add_argument("--ckpt_every", type=int, default=500,
                   help="Also save a checkpoint every N batches (0 = only at epoch end)")
    p.add_argument("--benchmark_batches", type=int, default=20,
                   help="Batches timed per stage for the up-front estimate (0 = skip)")
    p.add_argument("--resume", action="store_true", help="Continue from <output_dir>/checkpoint.pt")
    p.add_argument("--skip_test", action="store_true", help="Don't evaluate on the test set at the end")
    return p.parse_args()


def setup_logging(log_file: Path):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler()],
    )


# ==========================================
# DATA
# ==========================================
def find_split(data_dir: Path, split: str) -> Path:
    for name in (f"{split}.csv.gz", f"{split}.csv"):
        if (data_dir / name).is_file():
            return data_dir / name
    raise FileNotFoundError(f"No {split}.csv.gz or {split}.csv in {data_dir}")


def read_labeled(path: Path, label_names=None, limit=None):
    """Read a make_dataset.py file. Returns (smiles list, label names, float32 targets (N, K)).
    Rows are converted in chunks so the float lists never get big."""
    opener = gzip.open if str(path).endswith(".gz") else open
    smiles, chunks, buf = [], [], []
    with opener(path, "rt", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if label_names is None:
            label_names = [c for c in header if c != "smiles"]
        s_idx = header.index("smiles")
        l_idx = [header.index(n) for n in label_names]
        for row in reader:
            if not row:
                continue
            if limit is not None and len(smiles) >= limit:
                break
            smiles.append(row[s_idx])
            buf.append([row[i] for i in l_idx])
            if len(buf) >= 100_000:
                chunks.append(np.asarray(buf, dtype=np.float32))
                buf = []
    if buf:
        chunks.append(np.asarray(buf, dtype=np.float32))
    targets = np.concatenate(chunks) if chunks else np.zeros((0, len(l_idx)), dtype=np.float32)
    return smiles, label_names, targets


class PackedStrings:
    """Many strings in one bytes buffer plus offsets. Far smaller than a list of str objects, and
    quick to pickle into DataLoader workers (Windows starts workers by pickling the dataset)."""

    def __init__(self, strings):
        encoded = [s.encode("utf-8") for s in strings]
        lengths = np.fromiter((len(b) for b in encoded), dtype=np.int64, count=len(encoded))
        self.offsets = np.concatenate([[0], np.cumsum(lengths)])
        self.blob = b"".join(encoded)

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        return self.blob[self.offsets[i]:self.offsets[i + 1]].decode("utf-8")


class LabeledSmilesDataset(Dataset):
    def __init__(self, smiles, targets, randomize=False):
        self.smiles = smiles if isinstance(smiles, PackedStrings) else PackedStrings(smiles)
        self.targets, self.randomize = targets, randomize

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        smi = self.smiles[idx]
        if self.randomize:  # a different valid SMILES of the same molecule; the labels are identical
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                alt = Chem.MolToSmiles(mol, doRandom=True)
                if is_tokenizable(alt):
                    smi = alt
        return smi, self.targets[idx]


class RegressionCollator:
    """Pads a batch of (smiles, targets). Molecules the tokenizer can't parse are dropped."""

    def __init__(self, tokenizer, max_length):
        self.tok, self.max_length = tokenizer, max_length

    def __call__(self, batch):
        ids, ys = [], []
        for smi, y in batch:
            try:
                ids.append(self.tok.encode(smi, max_length=self.max_length))
                ys.append(y)
            except ValueError:
                continue
        if not ids:
            raise RuntimeError("No tokenizable SMILES in this batch")
        L = max(len(x) for x in ids)
        input_ids = torch.full((len(ids), L), self.tok.pad_id, dtype=torch.long)
        attn = torch.zeros((len(ids), L), dtype=torch.long)
        for i, x in enumerate(ids):
            input_ids[i, :len(x)] = torch.tensor(x)
            attn[i, :len(x)] = 1
        return {"input_ids": input_ids, "attention_mask": attn,
                "targets": torch.from_numpy(np.stack(ys))}


# ==========================================
# MODEL
# ==========================================
class CNNHead(nn.Module):
    """Parallel 1D convolutions over the encoder's token vectors, masked max+mean pooling, MLP."""

    def __init__(self, hidden, n_out, channels=256, kernel_sizes=(3, 5, 7), dropout=0.2):
        super().__init__()
        assert all(k % 2 == 1 for k in kernel_sizes), "kernel sizes must be odd"
        self.config = dict(hidden=hidden, n_out=n_out, channels=channels,
                           kernel_sizes=list(kernel_sizes), dropout=dropout)
        self.convs = nn.ModuleList(
            [nn.Conv1d(hidden, channels, k, padding=k // 2) for k in kernel_sizes])
        feat = 2 * channels * len(kernel_sizes)
        self.norm = nn.LayerNorm(feat)
        self.drop = nn.Dropout(dropout)
        self.mlp = nn.Sequential(nn.Linear(feat, 512), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(512, n_out))

    def forward(self, h, attn):  # h: (B, L, H), attn: (B, L)
        m = attn.unsqueeze(1).to(h.dtype)  # (B, 1, L), 1 = real token
        x = h.transpose(1, 2) * m  # zero out padding before convolving
        feats = []
        for conv in self.convs:
            y = F.gelu(conv(x))  # (B, C, L)
            feats.append(y.masked_fill(m == 0, float("-inf")).amax(dim=2))  # max over real tokens
            feats.append((y * m).sum(dim=2) / m.sum(dim=2).clamp(min=1))  # mean over real tokens
        z = torch.cat(feats, dim=1)
        return self.mlp(self.drop(self.norm(z)))


class EncoderCNN(nn.Module):
    def __init__(self, encoder: BertModel, head: CNNHead):
        super().__init__()
        self.encoder, self.head = encoder, head

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(h, attention_mask)

    def set_stage(self, stage: int, top_layers: int):
        """1: encoder frozen. 2: top layers trainable. 3: whole encoder trainable. Head always trains."""
        for p in self.encoder.parameters():
            p.requires_grad = False
        layers = self.encoder.encoder.layer
        if stage == 2:
            for layer in layers[len(layers) - top_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True
        elif stage >= 3:
            for p in self.encoder.parameters():
                p.requires_grad = True
        self.train()
        if stage == 1:
            self.encoder.eval()  # frozen encoder: no dropout noise in the features the head learns from


def save_model(model: EncoderCNN, directory: Path, label_stats: dict, vocab_path: Path):
    directory.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(directory / "encoder")
    torch.save({"head": model.head.state_dict(), "head_config": model.head.config},
               directory / "head.pt")
    with open(directory / "label_stats.json", "w", encoding="utf-8") as f:
        json.dump(label_stats, f, indent=2)
    shutil.copy(vocab_path, directory / "vocab.txt")


def load_model(directory: Path, device):
    """Rebuild a model written by save_model. Returns (model, label_stats)."""
    encoder = BertModel.from_pretrained(directory / "encoder", add_pooling_layer=False)
    blob = torch.load(directory / "head.pt", map_location="cpu", weights_only=False)  # our own file
    head = CNNHead(**blob["head_config"])
    head.load_state_dict(blob["head"])
    with open(directory / "label_stats.json", encoding="utf-8") as f:
        stats = json.load(f)
    return EncoderCNN(encoder, head).to(device), stats


# ==========================================
# OPTIMISER / STAGED SCHEDULE
# ==========================================
class GroupSchedule:
    """LR multiplier for one parameter group: 0 until its unfreeze step, then a linear
    warmup, then linear decay to 0 at the last step of training."""

    def __init__(self, start, total, warmup_ratio):
        self.start, self.total = start, total
        self.warmup = max(1, int(warmup_ratio * max(total - start, 1)))

    def __call__(self, step):
        if step < self.start:
            return 0.0
        t, T = step - self.start, max(self.total - self.start, 1)
        if t < self.warmup:
            return (t + 1) / self.warmup
        return max(0.0, (T - t) / max(T - self.warmup, 1))


def stage_of_epoch(epoch, e1, e2):
    """Stage (1-3) of a 1-based epoch."""
    return 1 if epoch <= e1 else 2 if epoch <= e1 + e2 else 3


def build_optimizer(model: EncoderCNN, args, steps_per_epoch):
    """One AdamW with a param group per head / encoder layer / embeddings (each split into
    decay and no-decay), and one GroupSchedule per group. Frozen groups just have no gradients."""
    e1, e2, e3 = args.epochs_head, args.epochs_top, args.epochs_all
    total = (e1 + e2 + e3) * steps_per_epoch
    start_top, start_rest = e1 * steps_per_epoch, (e1 + e2) * steps_per_epoch
    layers = model.encoder.encoder.layer
    n_layers = len(layers)
    groups, schedules, seen = [], [], set()

    def add(named_params, lr, start, name):
        decay, no_decay = [], []
        for _, p in named_params:
            seen.add(id(p))
            (no_decay if p.ndim < 2 else decay).append(p)  # biases and LayerNorm: no weight decay
        for params, wd, tag in ((decay, args.weight_decay, "decay"), (no_decay, 0.0, "no_decay")):
            if params:
                groups.append({"params": params, "lr": lr, "weight_decay": wd, "name": f"{name}/{tag}"})
                schedules.append(GroupSchedule(start, total, args.warmup_ratio))

    add(model.head.named_parameters(), args.lr_head, 0, "head")
    for i, layer in enumerate(layers):
        lr = args.lr_encoder * args.lr_decay ** (n_layers - 1 - i)  # lower layers get smaller LRs
        start = start_top if i >= n_layers - args.top_layers else start_rest
        add(layer.named_parameters(), lr, start, f"layer{i}")
    add(model.encoder.embeddings.named_parameters(),
        args.lr_encoder * args.lr_decay ** n_layers, start_rest, "embeddings")
    assert all(id(p) in seen for p in model.parameters()), "some parameters are in no optimizer group"

    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=schedules)
    return optimizer, scheduler


def group_lrs(optimizer):
    """(head LR, largest encoder LR) for the log line."""
    lrs = {g["name"]: g["lr"] for g in optimizer.param_groups}
    enc = [v for k, v in lrs.items() if not k.startswith("head")]
    return lrs["head/decay"], max(enc) if enc else 0.0


# ==========================================
# METRICS / LOSS
# ==========================================
def compute_loss(pred, target, kind, reduction="mean"):
    if kind == "mse":
        return F.mse_loss(pred, target, reduction=reduction)
    return F.smooth_l1_loss(pred, target, beta=1.0, reduction=reduction)


class MetricAccumulator:
    """Streaming per-label RMSE / MAE / R2 in original units (no predictions are stored)."""

    def __init__(self, k):
        self.n = 0
        self.sse, self.sae = np.zeros(k), np.zeros(k)
        self.st, self.stt = np.zeros(k), np.zeros(k)

    def update(self, pred, target):  # float64 arrays (B, K)
        err = pred - target
        self.n += len(err)
        self.sse += (err ** 2).sum(axis=0)
        self.sae += np.abs(err).sum(axis=0)
        self.st += target.sum(axis=0)
        self.stt += (target ** 2).sum(axis=0)

    def compute(self):
        sst = self.stt - self.st ** 2 / max(self.n, 1)
        return {"rmse": np.sqrt(self.sse / max(self.n, 1)),
                "mae": self.sae / max(self.n, 1),
                "r2": 1.0 - self.sse / np.maximum(sst, 1e-12)}


class GradStats:
    """Pre-clip gradient norms of the head vs the encoder, and how often clipping kicked in."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.n = self.n_enc = self.head_clipped = self.enc_clipped = 0
        self.head = self.enc = 0.0

    def update(self, hn, en, clip_h, clip_e):
        self.n += 1
        self.head += hn
        self.head_clipped += hn > clip_h
        if en is not None:
            self.n_enc += 1
            self.enc += en
            self.enc_clipped += en > clip_e

    def text(self):
        t = f"gnorm head {self.head / max(self.n, 1):.2f}"
        t += f" enc {self.enc / self.n_enc:.2f}" if self.n_enc else " enc -"
        t += f" | clipped head {self.head_clipped / max(self.n, 1):.0%}"
        t += f" enc {self.enc_clipped / self.n_enc:.0%}" if self.n_enc else ""
        return t


# ==========================================
# TRAIN / EVAL
# ==========================================
def train_one_epoch(model, loader, optimizer, scheduler, device, epoch, total_epochs, args,
                    start_batch=0, loss_sum=0.0, save_fn=None):
    """Train one epoch (call model.set_stage first). start_batch/loss_sum let a resumed run
    continue mid-epoch (the loader's sampler must already skip those batches)."""
    n_batches = len(loader)
    head_params = list(model.head.parameters())
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    total, skipped = loss_sum, 0
    epoch_gn, interval_gn = GradStats(), GradStats()
    timer = BatchTimer()
    timer.start()

    for i, batch in enumerate(loader, start_batch + 1):
        optimizer.zero_grad(set_to_none=True)
        pred = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        loss = compute_loss(pred, batch["targets"].to(device), args.loss)
        ok = bool(torch.isfinite(loss))  # also syncs the GPU, so timings are accurate

        if ok:
            loss.backward()
            hn = clip_grad_norm_(head_params, args.clip_head).item()
            # clip the encoder separately: one global norm would let a big head gradient
            # scale the (much smaller) encoder gradient down to nothing
            en = clip_grad_norm_(enc_params, args.clip_encoder).item() if enc_params else None
            ok = np.isfinite(hn) and (en is None or np.isfinite(en))
        if ok:
            optimizer.step()
            total += loss.item()
            for gn in (epoch_gn, interval_gn):
                gn.update(hn, en, args.clip_head, args.clip_encoder)
        else:
            skipped += 1
            logger.warning(f"Epoch {epoch} batch {i}: non-finite loss/gradient, step skipped")
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()  # always, so the schedule stays aligned with the batch count
        timer.lap()

        if i % args.log_every == 0 or i == n_batches:
            avg = timer.mean
            lr_h, lr_e = group_lrs(optimizer)
            logger.info(
                f"Epoch {epoch}/{total_epochs} | batch {i}/{n_batches} | loss {total / i:.4f} | "
                f"lr head {lr_h:.1e} enc {lr_e:.1e} | {interval_gn.text()} | "
                f"{avg:.3f}s/batch | epoch ETA {fmt_time(avg * (n_batches - i))}")
            interval_gn.reset()
        if save_fn and args.ckpt_every and i % args.ckpt_every == 0 and i < n_batches:
            save_fn(epoch, i, total)

    if skipped:
        logger.warning(f"Epoch {epoch}: {skipped} steps skipped for non-finite values")
    logger.info(f"Epoch {epoch} gradient summary: {epoch_gn.text()}")
    return total / n_batches, timer.mean


@torch.no_grad()
def evaluate(model, loader, device, loss_kind, mean_t, std_t):
    """Returns (loss on standardized targets, metrics in original units, seconds per batch)."""
    model.eval()
    loss_sum, n_el = 0.0, 0
    acc = None
    timer = BatchTimer()
    timer.start()
    for batch in loader:
        y = batch["targets"].to(device)
        pred = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        loss_sum += compute_loss(pred, y, loss_kind, "sum").item()
        n_el += y.numel()
        if acc is None:
            acc = MetricAccumulator(y.shape[1])
        acc.update((pred.float() * std_t + mean_t).double().cpu().numpy(),
                   (y * std_t + mean_t).double().cpu().numpy())
        timer.lap()
    return loss_sum / max(n_el, 1), acc.compute(), timer.mean


def benchmark_stages(model, train_loader, val_loader, device, args, stages, loss_kind,
                     mean_t, std_t, warmup=3):
    """Seconds per train batch for each stage in `stages`, and per validation batch.
    Uses throwaway copies of the model, so the real model and optimizer are untouched."""
    n = args.benchmark_batches
    train_t = {}
    for stage in stages:
        m = copy.deepcopy(model)
        m.set_stage(stage, args.top_layers)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-6)
        timer = BatchTimer(skip=warmup)
        timer.start()
        for batch in islice(train_loader, n + warmup):
            opt.zero_grad(set_to_none=True)
            loss = compute_loss(m(batch["input_ids"].to(device), batch["attention_mask"].to(device)),
                                batch["targets"].to(device), loss_kind)
            loss.backward()
            opt.step()
            loss.item()
            timer.lap()
        train_t[stage] = timer.mean
        del m, opt
        if device == "cuda":
            torch.cuda.empty_cache()

    m = copy.deepcopy(model).eval()
    timer = BatchTimer(skip=1)
    timer.start()
    with torch.no_grad():
        for batch in islice(val_loader, n + 1):
            m(batch["input_ids"].to(device), batch["attention_mask"].to(device)).float().sum().item()
            timer.lap()
    val_t = timer.mean
    del m
    return train_t, val_t


def plot_history(train_losses, val_losses, val_r2, label_names, e1, e2, path):
    epochs = range(1, len(train_losses) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_losses, marker="o", label="Train")
    axes[0].plot(epochs, val_losses, marker="s", label="Validation")
    axes[0].set_ylabel("Loss (standardized targets)")
    axes[0].set_title("Loss")
    r2 = np.asarray(val_r2)
    for j, name in enumerate(label_names):
        axes[1].plot(epochs, r2[:, j], marker="o", ms=3, label=name)
    axes[1].set_ylabel("Validation R$^2$")
    axes[1].set_title("Per-label validation R$^2$")
    for ax in axes:
        for boundary in (e1, e1 + e2):  # stage changes
            if 0 < boundary < len(train_losses):
                ax.axvline(boundary + 0.5, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("Epoch")
        ax.set_xticks(list(epochs))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def log_metrics(title, names, metrics):
    logger.info(title)
    for j, name in enumerate(names):
        logger.info(f"    {name:<22} RMSE {metrics['rmse'][j]:>9.3f} | MAE {metrics['mae'][j]:>9.3f} | "
                    f"R2 {metrics['r2'][j]:>7.4f}")


# ==========================================
# MAIN
# ==========================================
def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(args.output_dir / "train_cnn.log")
    logger.info(f"Arguments: {vars(args)}")

    e1, e2, e3 = args.epochs_head, args.epochs_top, args.epochs_all
    total_epochs = e1 + e2 + e3
    if total_epochs < 1:
        logger.error("At least one of --epochs_head/--epochs_top/--epochs_all must be positive")
        raise SystemExit(1)
    if any(k % 2 == 0 for k in args.kernels):
        logger.error("--kernels must all be odd")
        raise SystemExit(1)
    torch.manual_seed(args.seed)

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Using {device}")

    # ---------- encoder + tokenizer ----------
    encoder = BertModel.from_pretrained(args.encoder_dir, add_pooling_layer=False)
    vocab_path = args.encoder_dir / "vocab.txt"
    if not vocab_path.is_file():
        vocab_path = args.data_dir / "vocab.txt"
    tok = SmilesTokenizer(vocab_path)
    if encoder.config.vocab_size != tok.vocab_size:
        logger.error(f"Vocab mismatch: encoder {encoder.config.vocab_size} vs {vocab_path} {tok.vocab_size}")
        raise SystemExit(1)
    max_len = args.max_len or encoder.config.max_position_embeddings
    if max_len > encoder.config.max_position_embeddings:
        logger.error(f"--max_len {max_len} exceeds the encoder's limit {encoder.config.max_position_embeddings}")
        raise SystemExit(1)
    n_layers = len(encoder.encoder.layer)
    if not 1 <= args.top_layers <= n_layers:
        logger.error(f"--top_layers must be between 1 and {n_layers}")
        raise SystemExit(1)

    # ---------- data ----------
    t0 = time.perf_counter()
    train_smiles, label_names, train_y = read_labeled(find_split(args.data_dir, "train"), None, args.train_max)
    val_limit = args.val_max if args.val_max and args.val_max > 0 else None
    val_smiles, _, val_y = read_labeled(find_split(args.data_dir, "val"), label_names, val_limit)
    logger.info(f"Loaded {len(train_smiles):,} train / {len(val_smiles):,} val molecules, "
                f"{len(label_names)} labels {label_names} in {fmt_time(time.perf_counter() - t0)}")

    # standardize every label with train statistics (models predict z-scores)
    mean = train_y.mean(axis=0, dtype=np.float64)
    std = np.maximum(train_y.std(axis=0, dtype=np.float64), 1e-6)
    for arr in (train_y, val_y):
        arr -= mean.astype(np.float32)
        arr /= std.astype(np.float32)
    label_stats = {"labels": label_names, "mean": mean.tolist(), "std": std.tolist()}
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device)
    std_t = torch.tensor(std, dtype=torch.float32, device=device)

    collator = RegressionCollator(tok, max_len)
    worker_kwargs = dict(num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
                         pin_memory=device == "cuda")
    train_ds = LabeledSmilesDataset(train_smiles, train_y, randomize=args.augment)
    val_ds = LabeledSmilesDataset(val_smiles, val_y)
    del train_smiles, val_smiles  # the packed copies inside the datasets are much smaller
    sampler = ResumableBatchSampler(len(train_ds), args.batch_size, args.seed)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collator, **worker_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collator, **worker_kwargs)
    n_train, n_val = len(train_loader), len(val_loader)
    logger.info(f"{n_train:,} train batches/epoch, {n_val:,} val batches (batch size {args.batch_size})")

    # ---------- model ----------
    head = CNNHead(encoder.config.hidden_size, len(label_names), args.channels, args.kernels, args.dropout)
    model = EncoderCNN(encoder, head).to(device)
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_head = sum(p.numel() for p in model.head.parameters())
    logger.info(f"Encoder {n_enc / 1e6:.2f}M params | CNN head {n_head / 1e6:.2f}M params")

    optimizer, scheduler = build_optimizer(model, args, n_train)
    for e, s in ((e1, 1), (e2, 2), (e3, 3)):
        if e:
            logger.info(f"Stage {s} ({STAGE_NAMES[s]}): {e} epochs = {e * n_train:,} steps")

    # ---------- checkpoint / resume ----------
    ckpt_path = args.output_dir / "checkpoint.pt"
    settings = dict(epochs_head=e1, epochs_top=e2, epochs_all=e3, top_layers=args.top_layers,
                    batch_size=args.batch_size, lr_head=args.lr_head, lr_encoder=args.lr_encoder,
                    lr_decay=args.lr_decay, warmup_ratio=args.warmup_ratio, max_len=max_len,
                    train_max=args.train_max, seed=args.seed, channels=args.channels,
                    kernels=list(args.kernels), loss=args.loss)
    train_losses, val_losses, val_r2 = [], [], []
    best_val = float("inf")
    start_epoch, start_batch, loss_sum = 1, 0, 0.0
    resumed = False

    def save_checkpoint(epoch, batch, loss_sum_):
        """Atomic save: write a temp file, then rename over the old checkpoint."""
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "settings": settings,
                 "epoch": epoch, "batch": batch, "loss_sum": loss_sum_,
                 "train_losses": train_losses, "val_losses": val_losses, "val_r2": val_r2,
                 "best_val": best_val}
        tmp = ckpt_path.with_name(ckpt_path.name + ".tmp")
        torch.save(state, tmp)
        tmp.replace(ckpt_path)

    if args.resume and ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)  # our own file
        mismatched = {k: (ckpt["settings"].get(k), v) for k, v in settings.items()
                      if ckpt["settings"].get(k) != v}
        if mismatched:
            logger.error(f"Checkpoint settings differ (checkpoint, now): {mismatched}. "
                         "Use the original values, or run without --resume.")
            raise SystemExit(1)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        train_losses, val_losses, val_r2 = ckpt["train_losses"], ckpt["val_losses"], ckpt["val_r2"]
        best_val = ckpt["best_val"]
        start_epoch, start_batch, loss_sum = ckpt["epoch"], ckpt["batch"], ckpt["loss_sum"]
        resumed = True
        logger.info(f"Resumed from {ckpt_path}: epoch {start_epoch}, batch {start_batch}/{n_train}, "
                    f"best val {best_val:.4f}")
    elif args.resume:
        logger.warning("--resume given but no checkpoint found; starting fresh")
    elif ckpt_path.is_file():
        logger.warning(f"{ckpt_path} exists and will be overwritten (use --resume to continue from it)")

    # ---------- time estimate ----------
    stage_epoch_time = {}  # seconds for one full epoch (train + validation) of each stage
    if args.benchmark_batches > 0 and not resumed:
        stages = [s for s, e in ((1, e1), (2, e2), (3, e3)) if e]
        logger.info(f"Benchmarking {args.benchmark_batches} batches per stage (throwaway model copies)")
        train_t, val_t = benchmark_stages(model, train_loader, val_loader, device, args, stages,
                                          args.loss, mean_t, std_t)
        total_est = 0.0
        for s in stages:
            if train_t[s] and val_t:
                stage_epoch_time[s] = train_t[s] * n_train + val_t * n_val
                n_ep = {1: e1, 2: e2, 3: e3}[s]
                total_est += stage_epoch_time[s] * n_ep
                logger.info(f"  stage {s} ({STAGE_NAMES[s]}): {train_t[s]:.3f}s/train batch x {n_train:,} "
                            f"+ {val_t:.3f}s/val batch x {n_val:,} = {fmt_time(stage_epoch_time[s])}/epoch "
                            f"x {n_ep} epochs")
        if total_est:
            logger.info(f"Initial estimate for all {total_epochs} epochs: ~{fmt_time(total_est)} "
                        "(data loading included; checkpoint saves and the final test pass are not)")
        else:
            logger.warning("Not enough batches to benchmark; skipping the initial estimate")

    # ---------- training ----------
    logger.info(f"Resuming at epoch {start_epoch}, batch {start_batch}" if resumed else "Beginning training")
    if start_epoch > total_epochs:
        logger.info("Checkpoint is already past the final epoch; nothing left to train")
    best_dir = args.output_dir / "best"
    session_start = time.perf_counter()
    prev_stage = None

    try:
        for epoch in range(start_epoch, total_epochs + 1):
            ep_start = time.perf_counter()
            stage = stage_of_epoch(epoch, e1, e2)
            model.set_stage(stage, args.top_layers)
            n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            if stage != prev_stage:
                logger.info(f"=== Stage {stage}: {STAGE_NAMES[stage]} "
                            f"({n_trainable / 1e6:.2f}M trainable parameters) ===")
                prev_stage = stage

            first = epoch == start_epoch
            sampler.epoch = epoch
            sampler.start_batch = start_batch if first else 0
            tr, train_t = train_one_epoch(
                model, train_loader, optimizer, scheduler, device, epoch, total_epochs, args,
                start_batch=sampler.start_batch, loss_sum=loss_sum if first else 0.0,
                save_fn=save_checkpoint)
            va, metrics, val_t = evaluate(model, val_loader, device, args.loss, mean_t, std_t)
            train_losses.append(tr)
            val_losses.append(va)
            val_r2.append(metrics["r2"].tolist())

            # per-batch means extrapolate even a resumed, partial epoch to a full-epoch time
            stage_epoch_time[stage] = train_t * n_train + val_t * n_val
            remaining = sum(stage_epoch_time.get(stage_of_epoch(e, e1, e2), stage_epoch_time[stage])
                            for e in range(epoch + 1, total_epochs + 1))
            logger.info(
                f"Epoch {epoch:2d}/{total_epochs} done | train loss {tr:.4f} | val loss {va:.4f} | "
                f"mean val R2 {metrics['r2'].mean():.4f} | epoch time {fmt_time(time.perf_counter() - ep_start)} | "
                f"session {fmt_time(time.perf_counter() - session_start)} | remaining ~ {fmt_time(remaining)}")
            logger.info("    val R2: " + " | ".join(f"{n} {r:.3f}" for n, r in zip(label_names, metrics["r2"])))

            if va < best_val:
                best_val = va
                save_model(model, best_dir, label_stats, vocab_path)
                logger.info(f"New best val loss {va:.4f}; saved to {best_dir}")
            save_checkpoint(epoch + 1, 0, 0.0)  # next run starts at the top of the next epoch
    except KeyboardInterrupt:
        logger.warning("Interrupted by user; the last checkpoint is intact. Use --resume to continue.")

    logger.info(f"Training time this session: {fmt_time(time.perf_counter() - session_start)}")
    if train_losses:
        plot_history(train_losses, val_losses, val_r2, label_names, e1, e2,
                     args.output_dir / "training_curves.png")
        logger.info(f"Saved {args.output_dir / 'training_curves.png'}")

    # ---------- test set, using the best model ----------
    if args.skip_test:
        return
    try:
        test_path = find_split(args.data_dir, "test")
    except FileNotFoundError as e:
        logger.warning(f"{e}; skipping the test evaluation")
        return
    if not (best_dir / "head.pt").is_file():
        logger.warning("No best model was saved; skipping the test evaluation")
        return
    best_model, stats = load_model(best_dir, device)
    test_smiles, _, test_y = read_labeled(test_path, stats["labels"], args.test_max)
    test_y -= np.asarray(stats["mean"], dtype=np.float32)
    test_y /= np.asarray(stats["std"], dtype=np.float32)
    test_ds = LabeledSmilesDataset(test_smiles, test_y)
    del test_smiles
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collator, **worker_kwargs)
    logger.info(f"Evaluating the best model on {len(test_ds):,} test molecules")
    te_loss, te_metrics, _ = evaluate(best_model, test_loader, device, args.loss, mean_t, std_t)
    logger.info(f"Test loss {te_loss:.4f} | mean R2 {te_metrics['r2'].mean():.4f}")
    log_metrics("Test metrics (original units):", stats["labels"], te_metrics)
    with open(args.output_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"n": len(test_ds), "loss": te_loss,
                   "labels": {n: {k: float(v[j]) for k, v in te_metrics.items()}
                              for j, n in enumerate(stats["labels"])}}, f, indent=2)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        logger.exception("Training failed")
        raise