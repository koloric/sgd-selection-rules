"""Check the symmetry that arm A relies on, at input side 32 and 33.

Let R rotate every 3x3 kernel of the network by 90 degrees. If

    f_{RW}(rot90 x) = f_W(x)    for all weights W and inputs x,

then training from RW0 with the rotation schedule shifted by one step
(k -> k + 1) gives the same losses as training from W0 with the original
schedule. Because k(t + 16) = k(t) + 1, the protocol of arm A is then unchanged
by a shift of 16 steps, which is what forbids loss harmonics of 1/P that are
not multiples of 4.

Everything runs in float64 on the CPU, so an exact symmetry shows up as a
difference at rounding level.

    python check_symmetry.py
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiment import HOLD, LR_MOD, P, ResNet18, lr_at, rotation_k


def rotate_kernels(model):
    twin = copy.deepcopy(model)
    with torch.no_grad():
        for m in twin.modules():
            if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3):
                m.weight.copy_(torch.rot90(m.weight, 1, (2, 3)))
    return twin


def function_check(side):
    torch.manual_seed(0)
    model = ResNet18().double().train()
    twin = rotate_kernels(model)
    x = torch.randn(16, 3, side, side, dtype=torch.float64)
    with torch.no_grad():
        a, b = model(x), twin(torch.rot90(x, 1, (2, 3)))
    return (a - b).abs().max().item(), a.std().item()


def train_losses(model, x, y, shift, arm, steps, batch):
    opt = torch.optim.SGD(model.parameters(), lr=0.0, momentum=0.9, weight_decay=5e-4)
    losses = []
    for t in range(steps):
        i = (t * batch) % x.shape[0]
        xb = torch.rot90(x[i:i + batch], rotation_k(t, shift), (2, 3))
        for group in opt.param_groups:      # small rate: keeps the toy problem stable
            group["lr"] = lr_at(t, arm, 0.005, warmup_steps=8)
        loss = F.cross_entropy(model(xb), y[i:i + batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return torch.tensor(losses, dtype=torch.float64)


def dynamics_check(side, arm, steps=40, batch=16):
    torch.manual_seed(1)
    model = ResNet18().double().train()
    twin = rotate_kernels(model)
    x = torch.randn(160, 3, side, side, dtype=torch.float64)
    y = torch.randint(0, 10, (160,))
    a = train_losses(model, x, y, 0, arm, steps, batch)
    b = train_losses(twin, x, y, 1, arm, steps, batch)
    d = (a - b).abs()
    return d[0].item(), d.max().item(), a[0].item(), a[-1].item()


def main():
    torch.set_num_threads(8)
    print("schedule: k for t = 0..%d in steps of %d: %s" % (
        P + HOLD, HOLD // 2, [rotation_k(t) for t in range(0, P + HOLD + 1, HOLD // 2)]))
    mod = [lr_at(t, "C", 1.0, 1) for t in range(P)]
    print("arm C multiplier over one period: min %.3f max %.3f mean %.6f (depth %.1f)" % (
        min(mod), max(mod), sum(mod) / P, LR_MOD))
    print()
    print("1. network output, kernel-rotated weights on rotated input vs original")
    for side in (32, 33):
        diff, scale = function_check(side)
        print("   side %d: max |difference| = %.3e   (logit std %.3f)" % (side, diff, scale))
    print()
    print("2. 40 training steps, schedule shifted by one rotation from kernel-rotated weights")
    for side in (32, 33):
        for arm in ("A", "C"):
            first, worst, start, end = dynamics_check(side, arm)
            print("   side %d arm %s: |loss difference| first step %.3e, max %.3e   (loss %.3f -> %.3f)" % (
                side, arm, first, worst, start, end))


if __name__ == "__main__":
    main()
