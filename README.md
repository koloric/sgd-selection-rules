# sgd-selection-rules

Does a symmetry of the training schedule forbid frequencies in the training loss?

## The experiment

CIFAR-10, CIFAR-style ResNet-18, SGD with momentum 0.9, batch 512, linear
warmup over 2 epochs and then a constant learning rate. Rotations by multiples
of 90 degrees are the only augmentation. Three arms share seeds: for a given
seed they start from the same weights and see the images in the same order.

| arm | what happens |
|---|---|
| A, symmetric | the whole batch is rotated by k x 90 degrees; k goes 0, 1, 2, 3 and advances every 16 steps, so one period P is 64 steps |
| B, baseline | every image is rotated by its own random multiple of 90 degrees |
| C, broken | as A, and the learning rate is multiplied by 1 + 0.3 cos(2 pi t / P) |

In arm A, moving 16 steps ahead and rotating every kernel of the network by 90
degrees leaves the training procedure unchanged. The seed-averaged loss should
then repeat every 16 steps, so of the harmonics of 1/P only multiples of 4 are
allowed. Arm C breaks this with a learning-rate wave of period 64. Arm B has no
period at all and shows what the analysis returns when there is nothing to find.

## Why the input is 33 x 33

On 32 x 32 inputs the standard ResNet-18 does not have the symmetry arm A
needs. A stride-2 layer on an even-sized map reads rows 0, 2, 4, ..., and a
90 degree rotation moves that grid onto the odd rows. Each image is therefore
placed in a 33 x 33 frame (one extra row and column of zeros), which makes every
stride-2 layer see an odd-sized map (33, 17, 9). The network is unchanged.

`check_symmetry.py` measures this in float64. Largest difference between the
network on an input and the kernel-rotated network on the rotated input:

| input side | output difference | loss difference over 40 training steps |
|---|---|---|
| 32 | 0.51 (logit spread 0.30) | 0.12 |
| 33 | 4e-15 | 1e-15 |

`--canvas 32` runs the plain 32 x 32 version.

## Settings the task did not fix

Learning rate 0.1, weight decay 5e-4 on all parameters, Kaiming-normal initial
weights, per-channel mean/std normalisation. The last partial batch of each
epoch is kept, so an epoch is 98 steps. The arm C wave is also applied during
warmup. In arm B the logged k is -1, because k differs per image.

## Files

| file | purpose |
|---|---|
| `prepare_data.py` | download CIFAR-10 (binary release, md5 checked) into `data/cifar10.npz` |
| `experiment.py` | model, the three arms, logging, resumable sweep |
| `check_symmetry.py` | numerical check of the symmetry at input side 32 and 33 |
| `analyze.py` | loss spectrum, forbidden/allowed ratio, accuracy tables, paired bootstrap |

## Setup and checks

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -I prepare_data.py --out data     # 163 MB download
python check_symmetry.py                 # about 1.5 minutes on a CPU
python analyze.py --selftest             # synthetic losses with a known answer
```

A tiny end-to-end run (a few minutes at most) to confirm the machine works:

```bash
python experiment.py --seeds 0-2 --epochs 6 --batch 32 --train-subset 1024 --test-subset 500 --out runs_smoke
python analyze.py --runs runs_smoke --out results_smoke
```

Time one full-size epoch before starting a sweep:

```bash
python experiment.py --arms A --seeds 0 --epochs 1 --out runs_timing --verbose
```

## The sweep

```bash
python experiment.py --seeds 0-19 --arms ABC --epochs 30 --out runs
python analyze.py --runs runs --out results
```

Each (arm, seed) is written to its own file in `runs/` and finished files are
skipped, so the sweep can be stopped and restarted with the same command. Seeds
are the outer loop: a stopped sweep still holds complete A/B/C triples, and
`analyze.py` uses the seeds that are finished in every arm. With several GPUs,
give each process its own seeds:

```bash
CUDA_VISIBLE_DEVICES=0 python experiment.py --seeds 0-9 --out runs &
CUDA_VISIBLE_DEVICES=1 python experiment.py --seeds 10-19 --out runs &
```

## The analysis

Per arm: drop the first 30 percent of steps, subtract a moving average of
length P from each run, average over seeds, FFT over a whole number of periods,
and report the power at harmonics 1 to 12 of 1/P with the ratio of forbidden to
allowed power. Final test accuracy is reported per arm as mean and standard
deviation over seeds, with a paired bootstrap 95 percent interval for A minus B.

Two additions help to read the ratio, which can never be exactly zero because
power is never negative:

- a p-value per harmonic: is the seed-mean distinguishable from seed-to-seed noise;
- the ratio that noise alone would give, next to the measured one.

If the analysed stretch can also be a whole number of epochs, `analyze.py`
chooses it that way. Anything in the loss that repeats every epoch then cannot
leak into the harmonics of 1/P. With 98 steps per epoch this needs at least 47
epochs; with 30 epochs it is not possible and the report says so.
