"""Analysis of the rotation-schedule runs.

Loss spectrum, per arm:
  1. drop the first 30 percent of steps
  2. subtract a moving average of length P from each run
  3. average over seeds
  4. FFT over a whole number of periods
  5. power at harmonics 1..12 of 1/P, and the ratio of forbidden power
     (harmonic not a multiple of 4) to allowed power (harmonics 4, 8, 12)

Arm B has no period-P schedule, so its numbers show what the same pipeline
returns when there is nothing to find.

Test accuracy at the final epoch: mean and standard deviation over seeds per
arm, and a paired bootstrap 95 percent interval for A minus B.

    python analyze.py --runs runs --out results
    python analyze.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HARMONICS = np.arange(1, 13)
FORBIDDEN = HARMONICS % 4 != 0
DROP = 0.3
N_BOOT = 10000


# ----------------------------------------------------------------------------
# spectrum
# ----------------------------------------------------------------------------
def detrend(loss, period):
    """Drop the first 30 percent of steps, then subtract a centred moving average.

    loss is [seeds, steps]. Only steps with a full averaging window are kept.
    A moving average of length P is exactly zero at every harmonic of 1/P, so
    the subtraction removes the slow trend and leaves those harmonics untouched.
    """
    start = int(math.ceil(DROP * loss.shape[1] - 1e-9))
    x = loss[:, start:].astype(np.float64)
    c = np.cumsum(np.concatenate([np.zeros((x.shape[0], 1)), x], axis=1), axis=1)
    avg = (c[:, period:] - c[:, :-period]) / period         # avg[:, j] = mean of x[:, j : j + period]
    half = period // 2
    return x[:, half:half + avg.shape[1]] - avg


def window_length(n, period, steps_per_epoch):
    """Longest usable stretch: a whole number of periods, and of epochs too if it fits.

    When the stretch is also a whole number of epochs, anything that repeats
    every epoch falls on its own FFT bins and cannot leak into the harmonics of 1/P.
    """
    both = period * steps_per_epoch // math.gcd(period, steps_per_epoch)
    if n >= both:
        return (n // both) * both, True
    return (n // period) * period, False


def line_pvalue(amps):
    """Is the seed-mean of a complex amplitude different from zero? (Hotelling T^2, 2 dimensions)"""
    n = len(amps)
    z = np.stack([amps.real, amps.imag], axis=1)
    m = z.mean(axis=0)
    try:
        t2 = n * float(m @ np.linalg.solve(np.cov(z.T, ddof=1), m))
    except np.linalg.LinAlgError:
        return float("nan")
    return (1.0 + t2 / (n - 1)) ** (-(n - 2) / 2.0)


def spectrum(loss, period, steps_per_epoch):
    resid = detrend(loss, period)
    n, whole_epochs = window_length(resid.shape[1], period, steps_per_epoch)
    if n < period:
        raise SystemExit("too few steps: %d left after detrending, need at least %d" % (resid.shape[1], period))
    # Complex amplitude per seed: a cosine of amplitude a at a harmonic gives |amp| = a.
    spec = np.fft.rfft(resid[:, -n:], axis=1) * (2.0 / n)
    amps = spec[:, HARMONICS * (n // period)]
    seeds = amps.shape[0]
    # FFT is linear, so the mean of the amplitudes is the amplitude of the seed-averaged loss.
    power = np.abs(amps.mean(axis=0)) ** 2 / 2.0
    if seeds >= 3:
        # Power that seed-to-seed noise alone puts on each harmonic of the seed average.
        noise = (amps.real.var(axis=0, ddof=1) + amps.imag.var(axis=0, ddof=1)) / (2.0 * seeds)
        pvalue = np.array([line_pvalue(amps[:, i]) for i in range(len(HARMONICS))])
    else:
        noise = np.full(len(HARMONICS), np.nan)
        pvalue = np.full(len(HARMONICS), np.nan)
    allowed = power[~FORBIDDEN].sum()
    return dict(power=power, noise=noise, pvalue=pvalue, steps=n, periods=n // period,
                whole_epochs=whole_epochs, ratio=power[FORBIDDEN].sum() / allowed,
                ratio_noise_only=noise[FORBIDDEN].sum() / allowed)


# ----------------------------------------------------------------------------
# accuracy
# ----------------------------------------------------------------------------
def paired_bootstrap(diff, rng):
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


# ----------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------
def load_runs(folder):
    runs = {}
    for path in sorted(Path(folder).glob("*_seed*.npz")):
        with np.load(path) as d:
            runs.setdefault(str(d["arm"]), {})[int(d["seed"])] = dict(
                loss=d["loss"].astype(np.float64), test_acc=d["test_acc"],
                steps_per_epoch=int(d["steps_per_epoch"]), config=json.loads(str(d["config"])))
    return runs


def analyse(runs, arms, period):
    seeds = sorted(set.intersection(*[set(runs[a]) for a in arms]))
    if not seeds:
        raise SystemExit("no seed has finished in all of arms %s" % arms)
    first = runs[arms[0]][seeds[0]]
    for a in arms:
        for s in seeds:
            if runs[a][s]["config"] != first["config"]:
                raise SystemExit("runs were made with different settings: %s seed %d" % (a, s))
    out = dict(seeds=seeds, config=first["config"], spectrum={}, accuracy={}, difference={})
    for a in arms:
        loss = np.stack([runs[a][s]["loss"] for s in seeds])
        out["spectrum"][a] = spectrum(loss, period, first["steps_per_epoch"])
        final = np.stack([runs[a][s]["test_acc"][-1] for s in seeds])        # [seeds, 4 rotations]
        out["accuracy"][a] = dict(unrotated=final[:, 0], four_rotations=final.mean(axis=1),
                                  by_rotation=final.mean(axis=0))
    if "A" in arms and "B" in arms and len(seeds) >= 2:
        rng = np.random.default_rng(0)
        for key in ("unrotated", "four_rotations"):
            out["difference"][key] = paired_bootstrap(
                out["accuracy"]["A"][key] - out["accuracy"]["B"][key], rng)
    return out


def render(res, arms):
    L = []
    sp = res["spectrum"]
    one = sp[arms[0]]
    L.append("# Results")
    L.append("")
    L.append("%d seeds per arm (seeds %s). Settings: `%s`" % (
        len(res["seeds"]), ", ".join(str(s) for s in res["seeds"]), json.dumps(res["config"])))
    L.append("")
    L.append("## Loss spectrum")
    L.append("")
    L.append("FFT over %d steps = %d periods%s." % (
        one["steps"], one["periods"],
        ", also a whole number of epochs" if one["whole_epochs"]
        else "; this is NOT a whole number of epochs, so an epoch rhythm in the loss can leak into nearby harmonics (compare with arm B)"))
    L.append("Power is in loss squared: a cosine of amplitude a has power a^2 / 2.")
    L.append("p is the probability of a seed-mean this far from zero if the harmonic were pure noise.")
    L.append("")
    L.append("| harmonic | rule | " + " | ".join("%s power | %s p" % (a, a) for a in arms) + " |")
    L.append("|---|---|" + "---|---|" * len(arms))
    for i, h in enumerate(HARMONICS):
        cells = " | ".join("%.3e | %.2g" % (sp[a]["power"][i], sp[a]["pvalue"][i]) for a in arms)
        L.append("| %d | %s | %s |" % (h, "forbidden" if FORBIDDEN[i] else "allowed", cells))
    L.append("")
    L.append("| arm | forbidden power | allowed power | forbidden / allowed | same ratio if forbidden harmonics were only noise |")
    L.append("|---|---|---|---|---|")
    for a in arms:
        L.append("| %s | %.3e | %.3e | %.4g | %.4g |" % (
            a, sp[a]["power"][FORBIDDEN].sum(), sp[a]["power"][~FORBIDDEN].sum(),
            sp[a]["ratio"], sp[a]["ratio_noise_only"]))
    L.append("")
    L.append("## Final test accuracy")
    L.append("")
    L.append("Mean and standard deviation over seeds, in percent.")
    L.append("")
    L.append("| arm | unrotated | mean of four rotations | 0 deg | 90 deg | 180 deg | 270 deg |")
    L.append("|---|---|---|---|---|---|---|")
    for a in arms:
        acc = res["accuracy"][a]
        sd = lambda v: v.std(ddof=1) if len(v) > 1 else float("nan")
        L.append("| %s | %.2f +/- %.2f | %.2f +/- %.2f | %s |" % (
            a, 100 * acc["unrotated"].mean(), 100 * sd(acc["unrotated"]),
            100 * acc["four_rotations"].mean(), 100 * sd(acc["four_rotations"]),
            " | ".join("%.2f" % (100 * v) for v in acc["by_rotation"])))
    if res["difference"]:
        L.append("")
        L.append("A minus B, paired by seed, bootstrap 95 percent interval (%d resamples), in percentage points:" % N_BOOT)
        L.append("")
        for key, label in (("unrotated", "unrotated"), ("four_rotations", "mean of four rotations")):
            mean, lo, hi = res["difference"][key]
            L.append("- %s: %+.2f  [%+.2f, %+.2f]" % (label, 100 * mean, 100 * lo, 100 * hi))
    return "\n".join(L) + "\n"


def to_json(obj):
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    return obj


# ----------------------------------------------------------------------------
# self-test on synthetic losses with a known answer
# ----------------------------------------------------------------------------
def synthetic(arm, seeds, steps, steps_per_epoch, rng, epoch_amp=0.0, noise=0.03):
    t = np.arange(steps)
    loss = 0.3 + 1.7 * np.exp(-t / 600.0)                     # falling trend
    if arm in "AC":
        loss = loss + 0.05 * (1.0 - (t % 16) / 16.0)          # jump at each switch, recovery over 16 steps
    if arm == "C":
        loss = loss + 0.01 * np.cos(2 * np.pi * t / 64.0)     # a forbidden line at harmonic 1
    loss = loss + epoch_amp * (t % steps_per_epoch) / steps_per_epoch     # epoch rhythm
    return loss[None, :] + noise * rng.standard_normal((seeds, steps))


def selftest():
    rng = np.random.default_rng(1)
    spe, period = 98, 64
    # 1. Without noise the planted lines must come back exactly, despite the falling trend.
    clean = {a: spectrum(synthetic(a, 3, 30 * spe, spe, rng, noise=0.0), period, spe) for a in "AC"}
    for m, i in ((1, 3), (2, 7), (3, 11)):      # sawtooth: amplitude 0.05 / (16 sin(pi m / 16)) at harmonic 4m
        want = (0.05 / (16 * math.sin(math.pi * m / 16))) ** 2 / 2
        assert abs(clean["A"]["power"][i] / want - 1) < 1e-3, (m, clean["A"]["power"][i], want)
    assert abs(clean["C"]["power"][0] / 5e-5 - 1) < 1e-3, clean["C"]["power"][0]
    assert clean["A"]["ratio"] < 1e-6, clean["A"]["ratio"]
    print("no noise: allowed lines and the planted forbidden line recovered to 0.1%%; ratio in A %.1e" % clean["A"]["ratio"])
    # 2. With noise: forbidden harmonics in A look like noise, the planted line in C does not.
    sp = {a: spectrum(synthetic(a, 20, 30 * spe, spe, rng), period, spe) for a in "ABC"}
    assert abs(sp["C"]["power"][0] / 5e-5 - 1) < 0.2, sp["C"]["power"][0]
    assert sp["C"]["pvalue"][0] < 1e-6 and sp["A"]["pvalue"][0] > 1e-3
    assert sp["A"]["ratio"] < 5 * sp["A"]["ratio_noise_only"]
    assert sp["C"]["ratio"] > 20 * sp["C"]["ratio_noise_only"]
    print("with noise:")
    print("  ratio forbidden/allowed   A %.4f (noise only %.4f)   C %.4f (noise only %.4f)" % (
        sp["A"]["ratio"], sp["A"]["ratio_noise_only"], sp["C"]["ratio"], sp["C"]["ratio_noise_only"]))
    print()
    print("effect of an epoch rhythm (ramp of height 0.05 repeating every %d steps), arm A:" % spe)
    for epochs in (30, 100):
        s = spectrum(synthetic("A", 20, epochs * spe, spe, rng, epoch_amp=0.05), period, spe)
        print("  %3d epochs: window %5d steps, whole epochs %-5s  harmonic 2 power %.2e (p %.2g)  ratio %.4f (noise only %.4f)" % (
            epochs, s["steps"], s["whole_epochs"], s["power"][1], s["pvalue"][1], s["ratio"], s["ratio_noise_only"]))
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--arms", default="ACB", help="arms to report, in column order")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    runs = load_runs(args.runs)
    arms = [a for a in args.arms if a in runs]
    if not arms:
        raise SystemExit("no runs found in %s" % args.runs)
    res = analyse(runs, arms, runs[arms[0]][min(runs[arms[0]])]["config"]["period"])
    text = render(res, arms)
    print(text)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(text)
    (out / "analysis.json").write_text(json.dumps(to_json(res), indent=1))
    print("wrote %s and %s" % (out / "report.md", out / "analysis.json"))


if __name__ == "__main__":
    main()
