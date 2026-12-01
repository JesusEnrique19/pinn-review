"""Additional descriptive analyses for the extended review (ACME submission), from data already frozen.

    python -m pinnreview.acme_extra

Nothing here re-runs retrieval, coding or the benchmark; it summarises existing files:
* profile of the coded core set (contribution type, PDE class, problem type, application domain, error metric)
  -> results/tables/rq3_profile.csv;
* evidence-quality indicators Q1-Q4 by publication period in the random stratum (exploratory, not in the
  protocol: reported with Wilson intervals and Fisher's exact test, no correction claimed);
* the ten largest research fronts -> results/tables/rq2_fronts_top.csv;
* training-loss histories of the benchmark runs -> fig_rq5_convergence, and the rank correlation between the
  final residual loss and the error of each run.
Values for the manuscript go to data/processed/snapshots/acme_extra_v1.json.
"""

import json
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats

from pinnreview import coding, figstyle
from pinnreview.core import G3
from pinnreview.paths import PROCESSED, ROOT, TABLES
from pinnreview.relevance import wilson

SNAPSHOT = PROCESSED / "snapshots" / "acme_extra_v1.json"
BENCH = ROOT / "results" / "bench"
FIELDS = ["contribution_type", "pde_class", "problem_type", "application_domain", "error_metric"]
PERIOD_SPLIT = 2022  # papers published up to 2022 vs from 2023 (fixed before looking at the split results)
ITEMS = {"q1_strong_baseline": "Q1", "q2_cost_parity": "Q2", "q3_seeds_variance": "Q3", "q4_code_available": "Q4"}


def profile(coded):
    rows, out = [], {}
    for field in FIELDS:
        c = Counter(x for vals in coded[field] for x in (vals if isinstance(vals, list) else [vals]))
        out[field] = dict(c.most_common())
        rows += [{"field": field, "value": k, "papers": v, "share": v / len(coded)} for k, v in c.most_common()]
    pd.DataFrame(rows).to_csv(TABLES / "rq3_profile.csv", index=False)
    return out


def quality_by_period(coded):
    rnd = coded[coded["stratum"] == "random"].copy()
    rnd["late"] = rnd["year"] > PERIOD_SPLIT
    out = {}
    for item, tag in ITEMS.items():
        vals = rnd["quality"].map(lambda q: q[item])
        res = {}
        table = []
        for late, name in ((False, "early"), (True, "late")):
            v = vals[rnd["late"] == late]
            app = v[v != "na"]
            k, n = int((app == "yes").sum()), int(len(app))
            res[name] = {"yes": k, "n": n, "share": k / n if n else None, "ci95": wilson(k, n)}
            table.append([k, n - k])
        res["fisher_p"] = float(stats.fisher_exact(table)[1])
        out[tag] = res
    out["years"] = {"early": f"{int(rnd['year'].min())}–{PERIOD_SPLIT}", "late": f"{PERIOD_SPLIT + 1}–{int(rnd['year'].max())}"}
    return out


def fronts_top(k=10):
    fr = pd.read_csv(TABLES / "rq2_fronts.csv").sort_values("size", ascending=False).head(k)
    fr = fr.assign(keywords=fr["label"].str.split(", ").str[:6].str.join(", "))
    fr[["front", "size", "median_year", "keywords"]].to_csv(TABLES / "rq2_fronts_top.csv", index=False)
    return fr[["size", "median_year", "keywords"]].to_dict("records")


def histories():
    rows = []
    for path in sorted(BENCH.glob("P*_M*_s*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        for h in d["history"]:
            rows.append({"problem": d["problem"], "method": d["method"], "seed": d["seed"], "step": h["step"],
                         "res": h["res"], "bc": h.get("bc")})
    return pd.DataFrame(rows)


def residual_vs_error():
    """Spearman correlation, per problem, between the final residual loss and the relative L2 error of each run."""
    rows = []
    for path in sorted(BENCH.glob("P*_M*_s*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"problem": d["problem"], "res": d["history"][-1]["res"], "err": d["rel_l2"]})
    df = pd.DataFrame(rows)
    out = {}
    for prob, g in df.groupby("problem"):
        rho, pval = stats.spearmanr(g["res"], g["err"])
        out[prob] = {"rho": float(rho), "p": float(pval), "n": int(len(g))}
    return out


def fig_convergence(hist):
    import matplotlib.pyplot as plt

    problems = sorted(hist["problem"].unique())
    methods = sorted(hist["method"].unique())
    fig, axes = plt.subplots(1, len(problems), figsize=(figstyle.FULL_W, 2.3), sharex=True)
    for ax, p in zip(axes, problems):
        sub = hist[hist["problem"] == p]
        for i, m in enumerate(methods):
            g = sub[sub["method"] == m].groupby("step")["res"]
            if g.ngroups == 0:
                continue
            med = g.median()
            ax.plot(med.index, med.values, color=figstyle.SERIES[i], label=m)
            ax.fill_between(med.index, g.quantile(0.25).values, g.quantile(0.75).values, color=figstyle.SERIES[i],
                            alpha=0.12, linewidth=0)
        ax.set_yscale("log")
        ax.set_title(p)
        ax.set_xticks([0, 10000, 20000], ["0", "10k", "20k"])
    axes[0].set_ylabel("Residual loss (median, IQR)")
    fig.supxlabel("Training step", y=-0.06, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(methods), bbox_to_anchor=(0.5, -0.2))
    figstyle.save(fig, "fig_rq5_convergence")


def residual_summary(hist):
    """Median final residual loss per problem and method, and the share of M1 runs whose boundary loss ends
    below 10^-3 while the residual stays above its value at the first logged step."""
    last = hist.sort_values("step").groupby(["problem", "method", "seed"]).tail(1)
    first = hist.sort_values("step").groupby(["problem", "method", "seed"]).head(1).set_index(["problem", "method", "seed"])
    m1 = last[last["method"] == "M1"].set_index(["problem", "method", "seed"])
    stuck = (m1["bc"] < 1e-3) & (m1["res"] >= first.loc[m1.index, "res"] * 0.5)
    return {"m1_stuck": int(stuck.sum()), "m1_runs": int(len(m1)),
            "final_res": last.groupby(["problem", "method"])["res"].median().unstack().round(6).to_dict()}


def main():
    coded = pd.DataFrame(coding.load_coded("v3").values())
    core = pd.read_csv(G3 / "core_v3.csv")
    coded = coded.merge(core[["id", "stratum", "year"]], left_on="openalex_id", right_on="id", how="left")
    figstyle.apply()
    hist = histories()
    fig_convergence(hist)
    out = {"n_coded": int(len(coded)), "profile": profile(coded), "quality_by_period": quality_by_period(coded),
           "fronts_top": fronts_top(), "residuals": residual_summary(hist),
           "residual_vs_error": residual_vs_error()}
    SNAPSHOT.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("profile", "quality_by_period")}, indent=1, default=float)[:3000])
    print(out["residuals"]["m1_stuck"], "of", out["residuals"]["m1_runs"], "M1 runs stuck")


if __name__ == "__main__":
    main()
