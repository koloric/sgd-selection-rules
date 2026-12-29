"""Rotation-schedule experiment on CIFAR-10 (CIFAR-style ResNet-18, SGD + momentum).

Three arms share seeds, so for a given seed they start from the same weights
and see the training images in the same order:

  A  symmetric  the whole batch is rotated by k * 90 degrees, k = (t // 16) % 4,
                so one period P is 64 steps
  B  baseline   every image is rotated by its own random multiple of 90 degrees
  C  broken     as A, and the learning rate is multiplied by 1 + 0.3 cos(2 pi t / P)

Every step logs the batch loss, the learning rate and k (k = -1 in arm B, where
k is per image). Every epoch logs test accuracy on the four rotations of the
test set; rotation 0 is the unrotated test set.

    python experiment.py --seeds 0-19 --arms ABC --out runs

Runs are written one file per (arm, seed) and finished files are skipped, so
the sweep can be stopped and restarted.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HOLD = 16          # steps per rotation
P = 4 * HOLD       # steps per period
LR_MOD = 0.3       # arm C modulation depth


# ----------------------------------------------------------------------------
# model: CIFAR-style ResNet-18 (3x3 stem, no max-pool, global average pooling)
# ----------------------------------------------------------------------------
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = None
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + (x if self.shortcut is None else self.shortcut(x)))


class ResNet18(nn.Module):
    def __init__(self, num_classes=10, width=64):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        blocks, cin = [], width
        for stage, cout in enumerate([width, 2 * width, 4 * width, 8 * width]):
            for b in range(2):
                blocks.append(BasicBlock(cin, cout, 2 if (stage > 0 and b == 0) else 1))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(cin, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.blocks(x)
        return self.fc(x.mean(dim=(2, 3)))      # global average pooling


# ----------------------------------------------------------------------------
# schedules
# ----------------------------------------------------------------------------
def rotation_k(t, shift=0):
    """Rotation index of step t in arms A and C."""
    return (t // HOLD + shift) % 4


def lr_at(t, arm, base_lr, warmup_steps):
    """Linear warmup to base_lr, then constant; arm C adds the period-P modulation."""
    lr = base_lr * min(1.0, (t + 1) / warmup_steps)
    if arm == "C":
        lr *= 1.0 + LR_MOD * math.cos(2.0 * math.pi * t / P)
    return lr


def rotate_each(x, ks):
    """Rotate image i of the batch by ks[i] * 90 degrees."""
    out = x
    sel = ks.view(-1, 1, 1, 1)
    for r in (1, 2, 3):
        out = torch.where(sel == r, torch.rot90(x, r, (2, 3)), out)
    return out


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load_data(path, canvas, device, train_subset=0, test_subset=0):
    """Normalised CIFAR-10 on the device.

    canvas > 32 places each image in the top-left of a canvas x canvas frame of
    zeros (zero = the mean colour after normalisation). Rotations act on the
    whole canvas. See README for why the default canvas is 33.
    The subset arguments keep only the first images; they exist for smoke tests.
    """
    d = dict(np.load(path))
    mean = d["x_train"].mean(axis=(0, 2, 3)) / 255.0
    std = d["x_train"].std(axis=(0, 2, 3)) / 255.0
    if train_subset:
        d["x_train"], d["y_train"] = d["x_train"][:train_subset], d["y_train"][:train_subset]
    if test_subset:
        d["x_test"], d["y_test"] = d["x_test"][:test_subset], d["y_test"][:test_subset]

    def prep(x):
        x = torch.from_numpy(x).float().div_(255.0)
        x = (x - torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)) \
            / torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        if canvas > 32:
            x = F.pad(x, (0, canvas - 32, 0, canvas - 32))
        return x.contiguous().to(device)

    return (prep(d["x_train"]), torch.from_numpy(d["y_train"]).long().to(device),
            prep(d["x_test"]), torch.from_numpy(d["y_test"]).long().to(device))


@torch.no_grad()
def evaluate(model, x, y, batch=1000):
    """Accuracy and mean loss on the test set rotated by 0, 90, 180, 270 degrees."""
    model.eval()
    acc, loss = np.zeros(4), np.zeros(4)
    for k in range(4):
        correct = torch.zeros((), device=x.device)
        total = torch.zeros((), device=x.device)
        for i in range(0, x.shape[0], batch):
            out = model(torch.rot90(x[i:i + batch], k, (2, 3)))
            yb = y[i:i + batch]
            correct += (out.argmax(1) == yb).sum()
            total += F.cross_entropy(out, yb, reduction="sum")
        acc[k] = correct.item() / x.shape[0]
        loss[k] = total.item() / x.shape[0]
    model.train()
    return acc, loss


# ----------------------------------------------------------------------------
# one training run
# ----------------------------------------------------------------------------
def run(arm, seed, cfg, data, device, verbose=False):
    xtr, ytr, xte, yte = data
    n = xtr.shape[0]
    steps_per_epoch = math.ceil(n / cfg["batch"])
    total = cfg["epochs"] * steps_per_epoch
    warmup_steps = cfg["warmup_epochs"] * steps_per_epoch

    # Three independent random streams. Initial weights and data order depend
    # only on the seed, so they are identical across arms.
    torch.manual_seed(seed)
    model = ResNet18().to(device)
    g_order = torch.Generator().manual_seed(1_000_003 * (seed + 1))
    g_rot = torch.Generator().manual_seed(2_000_003 * (seed + 1))

    opt = torch.optim.SGD(model.parameters(), lr=0.0, momentum=cfg["momentum"],
                          weight_decay=cfg["wd"])
    loss_log = np.zeros(total, dtype=np.float32)
    lr_log = np.zeros(total, dtype=np.float64)
    k_log = np.zeros(total, dtype=np.int8)
    test_acc = np.zeros((cfg["epochs"], 4))
    test_loss = np.zeros((cfg["epochs"], 4))

    t, t0 = 0, time.time()
    model.train()
    for epoch in range(cfg["epochs"]):
        perm = torch.randperm(n, generator=g_order).to(device)
        for i in range(0, n, cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            xb, yb = xtr[idx], ytr[idx]
            if arm == "B":
                ks = torch.randint(0, 4, (idx.numel(),), generator=g_rot).to(device)
                xb, k = rotate_each(xb, ks), -1
            else:
                k = rotation_k(t)
                xb = torch.rot90(xb, k, (2, 3))
            lr = lr_at(t, arm, cfg["lr"], warmup_steps)
            for group in opt.param_groups:
                group["lr"] = lr
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            value = loss.item()     # reading the value each step also stops the GPU queue running ahead
            if not math.isfinite(value):
                raise FloatingPointError("non-finite loss: arm %s seed %d step %d" % (arm, seed, t))
            loss_log[t], lr_log[t], k_log[t] = value, lr, k
            t += 1
        test_acc[epoch], test_loss[epoch] = evaluate(model, xte, yte)
        if verbose:
            print("    epoch %2d  train loss %.4f  test acc k=0..3: %s  (%.0fs)" % (
                epoch + 1, loss_log[t - steps_per_epoch:t].mean(),
                " ".join("%.4f" % a for a in test_acc[epoch]), time.time() - t0), flush=True)

    return dict(loss=loss_log, lr=lr_log, k=k_log, test_acc=test_acc, test_loss=test_loss,
                steps_per_epoch=steps_per_epoch, seconds=time.time() - t0)


# ----------------------------------------------------------------------------
# sweep
# ----------------------------------------------------------------------------
def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))
    return seeds


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="ABC")
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--canvas", type=int, default=33, help="input side; 32 = plain CIFAR, 33 = exact rotation symmetry")
    ap.add_argument("--data", default="data/cifar10.npz")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--verbose", action="store_true", help="print every epoch")
    ap.add_argument("--train-subset", type=int, default=0, help="smoke tests only: use the first N training images")
    ap.add_argument("--test-subset", type=int, default=0, help="smoke tests only: use the first N test images")
    args = ap.parse_args()

    cfg = dict(epochs=args.epochs, batch=args.batch, lr=args.lr, momentum=args.momentum,
               wd=args.wd, warmup_epochs=args.warmup_epochs, canvas=args.canvas,
               train_subset=args.train_subset, test_subset=args.test_subset,
               hold=HOLD, period=P, lr_mod=LR_MOD, torch=torch.__version__)
    device = pick_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(args.data, args.canvas, device, args.train_subset, args.test_subset)

    # Seeds in the outer loop: an interrupted sweep still holds complete A/B/C triples.
    todo = [(s, a) for s in parse_seeds(args.seeds) for a in args.arms
            if not (out / ("%s_seed%02d.npz" % (a, s))).exists()]
    print("device %s | %d runs to do | config %s" % (device, len(todo), json.dumps(cfg)), flush=True)
    done_seconds = []
    for n_done, (seed, arm) in enumerate(todo):
        print("[%d/%d] arm %s seed %d" % (n_done + 1, len(todo), arm, seed), flush=True)
        res = run(arm, seed, cfg, data, device, verbose=args.verbose)
        path = out / ("%s_seed%02d.npz" % (arm, seed))
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, arm=arm, seed=seed, config=json.dumps(cfg), **res)
        os.replace(tmp, path)
        done_seconds.append(res["seconds"])
        left = (len(todo) - n_done - 1) * float(np.mean(done_seconds))
        print("    done in %.0fs | final acc unrotated %.4f, four-rotation mean %.4f | about %.1f h left" % (
            res["seconds"], res["test_acc"][-1, 0], res["test_acc"][-1].mean(), left / 3600), flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
