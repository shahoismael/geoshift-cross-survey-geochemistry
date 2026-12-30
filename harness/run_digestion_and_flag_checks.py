"""Digestion-matched Task 1 and corrected-flag Task 2 (added after review).

PART A  Task 1 on 17 elements that GEMAS reports by both aqua regia and XRF.
        Same samples, folds, model, seed, predictors and targets in both arms:
          aqua_regia  GEMAS aqua-regia values (as in the main runs)
          xrf_total   GEMAS XRF total values, comparable with NGSA and NASGL
        The change in the LOSO gap is the part due to the digestion mismatch.
        Each fit also stores a training-mean baseline, a ridge baseline, bias, and
        RMSE for every test survey.
PART B  Task 2 without the 5 empty GEMAS rows, with GEMAS flags
          as_released   the mask used in the paper
          floor_flagged GEMAS values equal to a rounded floor (0.001, 0.0015, ...)
                        are half-limit substitutes, so they are flagged as censored

    python run_digestion_and_flag_checks.py --check    load data, one fit, no saving
    python run_digestion_and_flag_checks.py            full run

Resumable: every fit is written to disk at once; rerun the same command after a stop.
Output: results\\digestion_and_flag_checks\\summary.txt
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geoshift.config import SURVEYS, INTERIM                               # noqa: E402
from geoshift.data import (load_observational, core_elements,              # noqa: E402
                           environmental_covariates)
from geoshift.folds import folds                                           # noqa: E402
from geoshift.metrics import regression_metrics, balanced_accuracy         # noqa: E402
from geoshift.model import (regressors, classifiers, fit_nested,           # noqa: E402
                            categorical_design)
from geoshift.nulls import all_nulls                                       # noqa: E402
from geoshift.tasks import _design                                         # noqa: E402

MATCHED = ["Al", "Ba", "Ca", "Cr", "K", "Mg", "Mn", "Na", "Nb", "P", "Pb",
           "Rb", "Sr", "Ti", "V", "Y", "Zn"]
XRF_FLOOR = {"Nb": 1.0, "Pb": 1.5, "Rb": 1.0, "V": 2.5, "Zn": 1.5}   # half the XRF limit
T1_PROTOCOLS = ["random_k3", "environmental_k3", "spatial_k3", "loso"]
T2_PROTOCOLS = ["random_k3", "random_k10", "environmental_k3", "spatial_k3"]
GEMAS_CSV = os.environ.get("GEOSHIFT_GEMAS_CSV", os.path.join(
    INTERIM, "..", "GEMAS", "GEMAS_Ap_AquaRegia_XRF.csv"))
OUT = os.path.join(HERE, "..", "results", "digestion_and_flag_checks")
CHECKPOINT = os.path.join(OUT, "checkpoint.jsonl")


def load_checkpoint():
    if not os.path.exists(CHECKPOINT):
        return []
    with open(CHECKPOINT, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    rows, good = [], []
    for ln in lines:
        try:
            rows.append(json.loads(ln))
            good.append(ln)
        except json.JSONDecodeError:
            print("  dropped one incomplete line from an interrupted run")
    if len(good) != len(lines):
        with open(CHECKPOINT + ".tmp", "w", encoding="utf-8") as fh:
            fh.write("".join(g + "\n" for g in good))
        os.replace(CHECKPOINT + ".tmp", CHECKPOINT)
    return rows


def save_row(row):
    with open(CHECKPOINT, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=float) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def digestion_arms():
    meta, conc, mask, lod = load_observational(MATCHED)
    g = np.flatnonzero((meta["survey"] == "GEMAS").to_numpy())
    src = pd.read_csv(GEMAS_CSV, low_memory=False)
    src = src[src["ID"].notna()].set_index(
        pd.to_numeric(src.loc[src["ID"].notna(), "ID"]))
    if src.index.duplicated().any():
        raise ValueError("duplicate GEMAS IDs in the source file")
    src = src.reindex(pd.to_numeric(meta["sample_id"].iloc[g], errors="coerce"))
    c2, m2, l2 = conc.copy(), mask.copy(), lod.copy()
    ratio = {}
    for e in MATCHED:
        v = pd.to_numeric(src[f"{e.upper()}_XRF"], errors="coerce").to_numpy(float).copy()
        ar = conc[e].to_numpy(float)[g]
        ratio[e] = float(np.nanmedian(v / ar))
        floor = v == XRF_FLOOR[e] if e in XRF_FLOOR else np.zeros(len(v), bool)
        limit = np.where(floor, 2.0 * v, np.nan)
        v[floor] = np.nan
        for frame, new in ((c2, v), (m2, floor.astype(np.int8)), (l2, limit)):
            col = frame[e].to_numpy(copy=True).astype(new.dtype)
            col[g] = new
            frame[e] = col
    return meta, {"aqua_regia": (conc, mask, lod), "xrf_total": (c2, m2, l2)}, ratio


def fit_task1(meta, arm_data, Z, arm, protocol, fid, train_idx, test_idx, target):
    conc, mask, lod = arm_data
    Xe, _ = _design(conc, lod, MATCHED, target, "half_lld", train_idx, mask)
    X = np.hstack([Xe, Z])
    y_raw = conc[target].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log10(np.where(y_raw > 0, y_raw, np.nan))
    ok = np.isfinite(y)
    tr, te = train_idx[ok[train_idx]], test_idx[ok[test_idx]]
    row = dict(part="A", arm=arm, protocol=protocol, fold=int(fid), element=target,
               n_train=len(tr), n_test=len(te))
    pipe, grid = regressors()["hist_gbr"]
    est, best, _ = fit_nested(pipe, grid, X[tr], y[tr], kind="reg")
    pred = est.predict(X[te])
    row.update(best_params=str(best), **regression_metrics(y[te], pred))
    row["rmse_mean_baseline"] = float(np.sqrt(np.mean((y[te] - y[tr].mean()) ** 2)))
    pipe, grid = regressors()["ridge"]
    ridge, _, _ = fit_nested(pipe, grid, X[tr], y[tr], kind="reg")
    row["rmse_ridge"] = float(np.sqrt(np.mean((y[te] - ridge.predict(X[te])) ** 2)))
    sv = meta["survey"].to_numpy()[te]
    for s in SURVEYS:
        k = sv == s
        if k.sum() >= 10:
            r = pred[k] - y[te][k]
            row[f"rmse_{s}"] = float(np.sqrt(np.mean(r ** 2)))
            row[f"bias_{s}"] = float(r.mean())
    return row


def part_a(done):
    meta, arms, ratio = digestion_arms()
    print("GEMAS median XRF / aqua-regia ratio:",
          ", ".join(f"{e} {r:.1f}" for e, r in ratio.items()))
    cov = environmental_covariates(meta)
    total, n = 2 * len(T1_PROTOCOLS) * 3 * len(MATCHED), 0
    for protocol in T1_PROTOCOLS:
        for fid, train_idx, test_idx in folds(protocol, meta):
            Z, _ = categorical_design(cov, train_idx)
            for target in MATCHED:
                for arm, data in arms.items():
                    n += 1
                    if ("A", arm, protocol, int(fid), target) in done:
                        continue
                    t0 = time.time()
                    row = fit_task1(meta, data, Z, arm, protocol, fid,
                                    train_idx, test_idx, target)
                    if "--check" in sys.argv:
                        print("one fit OK:", row)
                        return ratio
                    save_row(row)
                    print(f"  A [{n:3d}/{total}] {protocol:16s} fold {fid} {target:2s} "
                          f"{arm:10s} RMSE {row['rmse_log10']:.4f} "
                          f"({time.time() - t0:.1f} s)", flush=True)
    return ratio


def part_b(done):
    els = core_elements()
    meta, conc, mask, _ = load_observational(els)
    keep = meta["sample_id"].notna().to_numpy()
    gem = (meta["survey"] == "GEMAS").to_numpy()
    flagged, n_floor = mask.copy(), {}
    for e in els:
        v = conc[e].to_numpy(float)
        lo = np.nanmin(v[gem])
        if abs(round(lo, 4) - lo) < 1e-9:
            hit = gem & (v == lo)
            col = flagged[e].to_numpy(copy=True)
            col[hit] = 1
            flagged[e] = col
            n_floor[e] = int(hit.sum())
    print(f"rows kept: {keep.sum()} of {len(keep)}; GEMAS floor cells: "
          f"{sum(n_floor.values())} {n_floor}")
    y = meta["survey"].to_numpy()
    if "--check" in sys.argv:
        return keep, n_floor
    for name, frame in (("as_released", mask), ("floor_flagged", flagged)):
        M = frame.to_numpy(np.int8)
        for protocol in T2_PROTOCOLS:
            for fid, train_idx, test_idx in folds(protocol, meta):
                if ("B", name, protocol, int(fid), "") in done:
                    continue
                tr, te = train_idx[keep[train_idx]], test_idx[keep[test_idx]]
                pipe, grid = classifiers()["random_forest"]
                est, best, _ = fit_nested(pipe, grid, M[tr], y[tr], kind="clf")
                nl = all_nulls(M[tr], y[tr], M[te], y[te], els)
                row = dict(part="B", arm=name, protocol=protocol, fold=int(fid), element="",
                           n_train=len(tr), n_test=len(te),
                           balanced_accuracy=balanced_accuracy(y[te], est.predict(M[te])),
                           binding_null=str(nl["binding_null"]),
                           binding_null_value=nl["binding_null_value"],
                           best_single=nl["null_best_single_element"])
                save_row(row)
                print(f"  B {name:13s} {protocol:16s} fold {fid} "
                      f"BA {row['balanced_accuracy']:.4f}", flush=True)
    return keep, n_floor


def summarise(ratio, keep, n_floor):
    d = pd.DataFrame(load_checkpoint())
    a, b = d[d.part == "A"], d[d.part == "B"]
    out = [f"rows kept in Task 2: {int(keep.sum())}",
           f"GEMAS floor cells: {sum(n_floor.values())} {n_floor}",
           "GEMAS XRF/aqua-regia median ratio: "
           + ", ".join(f"{e} {r:.2f}" for e, r in ratio.items()), ""]
    for arm in ("aqua_regia", "xrf_total"):
        x = a[a.arm == arm]
        t = x.pivot_table(index="element", columns="protocol", values="rmse_log10")
        m, med = t[T1_PROTOCOLS].mean(), t[T1_PROTOCOLS].median()
        gap = m["loso"] - m["random_k3"]
        out += [f"TASK 1, GEMAS {arm}",
                "  mean RMSE  : " + ", ".join(f"{p} {m[p]:.4f}" for p in T1_PROTOCOLS),
                "  median RMSE: " + ", ".join(f"{p} {med[p]:.4f}" for p in T1_PROTOCOLS),
                f"  LOSO/random {m['loso'] / m['random_k3']:.3f}, gap {gap:+.4f}, worse in "
                f"{int((t.loso > t.random_k3).sum())} of {len(t)}",
                f"  share of gap: spatial {(m['spatial_k3'] - m['random_k3']) / gap:.3f}, "
                f"environmental {(m['environmental_k3'] - m['random_k3']) / gap:.3f}"]
        for p in ("random_k3", "loso"):
            y = x[x.protocol == p]
            bias = (y.bias_log10 ** 2).mean() / (y.rmse_log10 ** 2).mean()
            out += [f"  {p}: mean-baseline {y.rmse_mean_baseline.mean():.4f}, ridge "
                    f"{y.rmse_ridge.mean():.4f}, median R2 {y.r2_log10.median():.3f}, "
                    f"bias^2 share of MSE {bias:.3f}",
                    "    by survey: " + ", ".join(
                        f"{s} {y['rmse_' + s].mean():.4f}" for s in SURVEYS)]
        t.to_csv(os.path.join(OUT, f"task1_{arm}_per_element.csv"))
        out.append("")
    for (arm, p), x in b.groupby(["arm", "protocol"]):
        out.append(f"TASK 2 {arm:13s} {p:16s} BA {x.balanced_accuracy.min():.4f}-"
                   f"{x.balanced_accuracy.max():.4f}, binding null "
                   f"{x.binding_null_value.min():.4f}-{x.binding_null_value.max():.4f}")
    a.to_csv(os.path.join(OUT, "task1_all_fits.csv"), index=False)
    b.to_csv(os.path.join(OUT, "task2_all_fits.csv"), index=False)
    with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    print("\n" + "\n".join(out))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    finished = {(r["part"], r["arm"], r["protocol"], int(r["fold"]), r["element"])
                for r in load_checkpoint()}
    print(f"already finished: {len(finished)} fits")
    flags = part_b(finished)
    ratios = part_a(finished)
    if "--check" not in sys.argv:
        summarise(ratios, *flags)
