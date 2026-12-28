"""Tread life loss from grouped tyre pressure readings.

Reproduces the numbers of the paper "Data-Driven Assessment of Tyre Pressure
Deviations and Estimated Tread Life Loss in Mining Haul Trucks".

Input : table1_counts.csv, life_curves.csv (same folder)
Usage : python tyre_pressure_model.py > results.txt
Needs : Python 3.10+, NumPy

Every section starts its own PCG64 generator with SEED, so a section can be
run or changed without affecting the others.
"""
import csv
from math import comb, sqrt
from pathlib import Path

import numpy as np

SEED = 2026
N_BOOT = 20_000
N_PERM = 20_000
N_SIM = 1_000_000

P_NORM = 7.0      # cold pressure norm, bar (gauge)
P_ATM = 1.013     # atmospheric pressure, bar
T_REF = 293.0     # reference temperature, K
SD_GAUGE = 1.0    # gauge error, % of the norm
SD_TEMP = 3.0     # error of the tyre air temperature, K
HOT_LIMIT = 15.0  # hot radial tyre, % above the cold norm (tyre manual)
LIMITS = (3, 5, 8, 10, 12, 15)

HERE = Path(__file__).resolve().parent


def read_csv(name):
    with open(HERE / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


ROWS = read_csv("table1_counts.csv")
NAMES = [r["class"] for r in ROWS]
LOW = np.array([float(r["lower_pct"]) for r in ROWS])
HIGH = np.array([float(r["upper_pct"]) for r in ROWS])
MID = (LOW + HIGH) / 2
CONTROL = np.array([int(r["control"]) for r in ROWS])
ROUTINE = np.array([int(r["routine"]) for r in ROWS])
POOLED = CONTROL + ROUTINE
N = int(POOLED.sum())

ON_NORM = (LOW == 0) & (HIGH == 0)

# Classes widened by 0.5 points on each side, as if the journal rounded to whole
# per cent. "None" then covers -0.5 to +0.5, and no gaps are left.
LOW_W = LOW - 0.5
HIGH_W = HIGH + 0.5


def curve(name):
    pts = [(float(r["deviation_pct"]), float(r["life_loss_pct"]))
           for r in read_csv("life_curves.csv") if r["curve"] == name]
    x, y = zip(*sorted(pts))
    return lambda d: np.interp(d, x, y)


guide = curve("guide")
mine_chart = curve("mine_chart")


def severe(d):
    return np.where(np.asarray(d) < 0, 2.7, 1.0) * guide(d)


def rng():
    return np.random.default_rng(SEED)


def title(text):
    print(f"\n== {text}")


def mean_loss(counts, loss=guide, mid=MID):
    """Equation (1)."""
    return float((counts * loss(mid)).sum() / counts.sum())


def bootstrap(gen, counts, loss=guide, low=LOW, high=HIGH):
    """Resample readings; draw each value uniformly within its class."""
    labels = np.repeat(np.arange(len(counts)), counts)
    pick = gen.choice(labels, (N_BOOT, len(labels)))
    return loss(gen.uniform(low[pick], high[pick])).mean(axis=1)


def interval(sample):
    return np.percentile(sample, [2.5, 97.5])


def wilson(k, n, z=1.96):
    p, q = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / q
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / q
    return 100 * p, 100 * (centre - half), 100 * (centre + half)


def table_1():
    title("Table 1: counts, shares and 95% Wilson intervals, %")
    for i, name in enumerate(NAMES):
        print(f"{name:12s} {CONTROL[i]:3d} {ROUTINE[i]:3d} {POOLED[i]:3d}   "
              "%5.1f  %5.1f-%.1f" % wilson(int(POOLED[i]), N))
    big = int(POOLED[np.abs(MID) >= 5].sum())
    off = int(POOLED[~ON_NORM].sum())
    print("off the norm  %5.1f  %5.1f-%.1f" % wilson(off, N))
    print("5%% and more   %5.1f  %5.1f-%.1f" % wilson(big, N))


def compare_sources():
    title("Section 3.1: comparison of the two sources")
    size = np.abs(MID)
    group = np.select([size == 0, size < 5, size < 12], [0, 1, 2], 3)
    obs = np.array([[c[group == g].sum() for g in range(4)]
                    for c in (CONTROL, ROUTINE)])
    exp = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    chi = ((obs - exp) ** 2 / exp).sum()
    gen = rng()
    pool = np.repeat(np.arange(4), obs.sum(0))
    hits = 0
    for _ in range(N_PERM):
        first = np.bincount(gen.permutation(pool)[:obs[0].sum()], minlength=4)
        sim = np.array([first, obs.sum(0) - first])
        hits += ((sim - exp) ** 2 / exp).sum() >= chi - 1e-9
    print(f"chi-square {chi:.2f}, permutation p = {hits / N_PERM:.2f}")

    low_c, low_r = CONTROL[MID < 0].sum(), ROUTINE[MID < 0].sum()
    off_c, off_r = CONTROL[MID != 0].sum(), ROUTINE[MID != 0].sum()
    low, high = int(low_c + low_r), int(off_c + off_r - low_c - low_r)

    def prob(k):
        return comb(low, k) * comb(high, int(off_c) - k) / comb(low + high, int(off_c))
    p = sum(prob(k) for k in range(int(off_c) + 1)
            if prob(k) <= prob(int(low_c)) + 1e-12)
    print(f"low readings {low_c}/{off_c} and {low_r}/{off_r}, Fisher p = {p:.3f}")


def loss_model():
    title("Section 3.2: modelled loss, % of tread life, and conditional 95% interval")
    gen = rng()
    boot = {}
    for name, counts in (("control", CONTROL), ("routine", ROUTINE), ("pooled", POOLED)):
        boot[name] = bootstrap(gen, counts)
        print(f"{name:8s} {mean_loss(counts):.2f}  %.3f-%.3f" % tuple(interval(boot[name])))
    print("control minus routine %.2f  %.2f to %.2f" % (
        mean_loss(CONTROL) - mean_loss(ROUTINE), *interval(boot["control"] - boot["routine"])))

    values = np.concatenate([np.repeat(guide(MID), CONTROL), np.repeat(guide(MID), ROUTINE)])
    n_c = CONTROL.sum()
    diff = abs(values[:n_c].mean() - values[n_c:].mean())
    hits = 0
    for _ in range(N_PERM):
        v = gen.permutation(values)
        hits += abs(v[:n_c].mean() - v[n_c:].mean()) >= diff - 1e-12
    print(f"permutation test of the difference p = {hits / N_PERM:.2f}")

    title("Interval if readings of one truck are correlated, groups of six")
    centre = mean_loss(POOLED)
    lo, hi = interval(boot["pooled"])
    for rho in (0.0, 0.1, 0.2, 0.4):
        k = sqrt(1 + (6 - 1) * rho)
        print(f"correlation {rho:.1f}: factor {k:.2f}, "
              f"{centre - (centre - lo) * k:.2f}-{centre + (hi - centre) * k:.2f}")

    title("Table 1: contribution of classes to the loss")
    part = POOLED * guide(MID)
    for i, name in enumerate(NAMES):
        print(f"{name:12s} {MID[i]:6.1f} {POOLED[i]:3d} {float(guide(MID[i])):6.2f} "
              f"{100 * part[i] / part.sum():5.1f}")
    print(f"underinflation {100 * part[MID < 0].sum() / part.sum():.1f}")

    title("Sensitivity to the curve and to the classes")
    for name, loss in (("mine chart", mine_chart), ("severe", severe)):
        p = POOLED * loss(MID)
        print(f"{name}: {mean_loss(POOLED, loss):.2f}  %.2f-%.2f" % tuple(
            interval(bootstrap(gen, POOLED, loss))),
            f" underinflation {100 * p[MID < 0].sum() / p.sum():.0f}")
    wide = bootstrap(gen, POOLED, guide, LOW_W, HIGH_W)
    print(f"widened classes: {wide.mean():.2f}  %.2f-%.2f" % tuple(interval(wide)))


def demand():
    title("Section 3.3: annual tyre demand and effect of control")
    km = 126.9e6 * 12 / 8 * 2 * 6 / 76.9
    print(f"tyre-kilometres {km / 1e6:.2f} million; tyres {km / 83e3:.1f} "
          f"(83 thousand km) to {km / 61e3:.1f} (61 thousand km)")
    base = mean_loss(POOLED)
    part = POOLED * guide(MID) / N
    for name, keep in (("12% and more to the norm", np.abs(MID) < 12),
                       ("5% and more to the norm", np.abs(MID) < 5),
                       ("all to the norm", ON_NORM)):
        rest = part[keep].sum()
        gain = 1 - (1 - base / 100) / (1 - rest / 100)
        print(f"{name}: loss {base:.2f} -> {rest:.2f}, tyres "
              f"{km / 83e3 * gain:.1f}-{km / 61e3 * gain:.1f}")
    edge = np.clip(MID, -5, 5)
    print(f"5% and more only to the edge of the band: loss {mean_loss(POOLED, mid=edge):.2f}")


def draw(gen, low=LOW, high=HIGH):
    """True cold deviations of N_SIM simulated tyres, %."""
    labels = np.repeat(np.arange(len(POOLED)), POOLED)
    pick = gen.choice(labels, N_SIM)
    return gen.uniform(low[pick], high[pick])


def measure(gen, d, dt, sd_gauge=SD_GAUGE, sd_temp=SD_TEMP):
    """Raw and compensated deviation shown for a true deviation d, equation (3)."""
    p = ((P_NORM * (1 + d / 100) + P_ATM) * (T_REF + dt) / T_REF - P_ATM
         + gen.normal(0, sd_gauge / 100 * P_NORM, d.size))
    t = T_REF + dt + gen.normal(0, sd_temp, d.size)
    p0 = (p + P_ATM) * T_REF / t - P_ATM
    return 100 * (p / P_NORM - 1), 100 * (p0 / P_NORM - 1)


def row(true, flag, loss):
    """Shares in % for a condition on the true value and on the reading."""
    return (100 * true.mean(), 100 * loss[true].sum() / loss.sum(),
            100 * flag.mean(), 100 * loss[flag].sum() / loss.sum(),
            100 * (~flag[true]).mean(), 100 * flag[~true].mean())


def action_limits():
    head = ("true cases", "their loss", "detected", "their loss", "missed", "unjustified")
    gen = rng()
    d = draw(gen, LOW_W, HIGH_W)
    loss = guide(d)
    _, comp = measure(gen, d, 20)
    title("Table 2: symmetric limits, compensated reading at +20 K, %")
    print("limit", *head, sep=" | ")
    for lim in LIMITS:
        print(f"{lim:5d}", *("%5.1f" % v for v in
                             row(np.abs(d) >= lim, np.abs(comp) >= lim, loss)), sep=" | ")
    title("Table 2, lower part: rules by direction, same sample, %")
    print("rule", *head, sep=" | ")
    for name, rule in (("d <= -12", lambda x: x <= -12),
                       ("d >= 12", lambda x: x >= 12),
                       ("5 <= |d| < 12", lambda x: (np.abs(x) >= 5) & (np.abs(x) < 12))):
        print(f"{name:14s}", *("%5.2f" % v for v in row(rule(d), rule(comp), loss)), sep=" | ")


def temperature():
    title("Figure 2 and Section 3.4: stop limit of -12%, share of cases, %")
    gen = rng()
    d = draw(gen)
    deep = d <= -12
    print("dT, K | raw: found, looks normal (> -5%), unjustified | compensated: found, unjustified")
    for dt in range(-20, 41, 2):
        raw, comp = measure(gen, d, dt)
        print(f"{dt:4d} | {100 * (raw[deep] <= -12).mean():5.1f} {100 * (raw[deep] > -5).mean():5.1f} "
              f"{100 * (raw[~deep] <= -12).mean():5.2f} | "
              f"{100 * (comp[deep] <= -12).mean():5.1f} {100 * (comp[~deep] <= -12).mean():5.2f}")
    _, comp = measure(gen, d, 30, 2, 5)
    print(f"larger errors (2%, 5 K) at +30 K: {100 * (comp[deep] <= -12).mean():.0f} found, "
          f"{100 * (comp[~deep] <= -12).mean():.1f} unjustified")

    u = gen.random(N_SIM)
    for name, x in (("near 12%", -12 - 6 * (1 - np.sqrt(1 - u))),
                    ("near 18%", -12 - 6 * np.sqrt(u))):
        raw, comp = measure(gen, x, 20)
        print(f"cases gathered {name}, +20 K: raw {100 * (raw <= -12).mean():.1f}, "
              f"compensated {100 * (comp <= -12).mean():.0f}")

    title("Section 4.2: screening of the raw reading, which needs no temperature")
    rise = HOT_LIMIT / 100 * P_NORM / (P_NORM + P_ATM) * T_REF
    print(f"a tyre on the norm reaches +{HOT_LIMIT:.0f}% at {rise:.0f} K above the reference")
    print("dT, K | raw > 15% | raw <= -12% | among true over 12% : raw > 15%, %")
    for dt in (-20, -10, 0, 10, 20, 30, 40):
        raw, _ = measure(gen, d, dt)
        print(f"{dt:4d} | {100 * (raw > HOT_LIMIT).mean():5.2f} | {100 * (raw <= -12).mean():5.2f} | "
              f"{100 * (raw[d >= 12] > HOT_LIMIT).mean():5.1f}")
    pair = sqrt(2 * (SD_GAUGE ** 2 + (SD_TEMP / T_REF * (P_NORM + P_ATM) / P_NORM * 100) ** 2))
    print(f"standard deviation of the difference of two compensated readings {pair:.1f}%")


if __name__ == "__main__":
    print(f"NumPy {np.__version__}, PCG64, seed {SEED}, {N} readings")
    table_1()
    compare_sources()
    loss_model()
    demand()
    action_limits()
    temperature()
