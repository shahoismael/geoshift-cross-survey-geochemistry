"""Paired agreement of the Tellus censoring indicators, one 2 x 2 table per element.

XRFS and aqua-regia ICP indicators are compared on samples where both routes
report a value. A cell with no reported value has no indicator and is left out;
it is not counted as uncensored.

Run:  python build_tellus_route_agreement.py <data-release-folder> <output.csv>
"""
import os
import sys

import pandas as pd
from scipy.stats import binomtest


def agreement(folder):
    tellus = pd.read_csv(os.path.join(folder, "controlled", "tellus_paired_routes.csv"), low_memory=False)
    accredited = pd.read_csv(os.path.join(folder, "controlled", "tellus_limit_provenance.csv"))
    rows = []
    for element, headline in zip(accredited["element"], accredited["both_accredited"]):
        pair = tellus[[f"{element}_XRFS_left_censored", f"{element}_ICPar_left_censored"]].dropna().astype(int)
        x, i = pair.iloc[:, 0], pair.iloc[:, 1]
        n = len(pair)
        both, only_x, only_i = int((x & i).sum()), int((x & (1 - i)).sum()), int(((1 - x) & i).sum())
        neither = n - both - only_x - only_i
        observed = (both + neither) / n
        p_x, p_i = (both + only_x) / n, (both + only_i) / n
        expected = p_x * p_i + (1 - p_x) * (1 - p_i)
        discordant = only_x + only_i
        rows.append({
            "element": element, "headline": bool(headline), "n": n,
            "both_censored": both, "only_XRFS": only_x, "only_ICPar": only_i, "neither": neither,
            "disagreement": 1 - observed,
            "kappa": (observed - expected) / (1 - expected) if expected < 1 else float("nan"),
            "mcnemar_p": binomtest(only_x, discordant, 0.5).pvalue if discordant else 1.0,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    table = agreement(sys.argv[1])
    table.to_csv(sys.argv[2], index=False, lineterminator="\n")
    h = table[table["headline"]]
    print(f"headline {len(h)}: median disagreement {100 * h.disagreement.median():.1f}%, "
          f">5% for {(h.disagreement > 0.05).sum()}, median kappa {h.kappa.median():.3f}, "
          f"kappa <0.20 for {(h.kappa < 0.20).sum()}, Bonferroni p<0.05 for {(h.mcnemar_p * len(h) < 0.05).sum()}")
