"""analysis.py: compare human data with the fitted models.

    python analysis.py                      # uses DATA_FILE below
    python analysis.py path/to/long.csv     # or an explicit file

Reads results/ (written by src/fit.jl) and the long-format data, then saves
figures to results/figures/ and the model comparison to results/model_comparison.csv.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"

# Long-format data written by src/reshape_long.py (same file as src/fit.jl).
DATA_FILE = ROOT / "data" / "processed" / "long.csv"
COL = dict(participant="participant_id", case="case", treat="treated",
           diagnosis="diag_slider", confidence="confidence")

HUMAN, MODEL = "#257de0", "#f47230"   # blue = people, orange = model
INK, MUTED = "#191919", "#666666"
MODEL_ORDER = ["full", "ignore_urgency", "ignore_reversibility", "unequal_prior"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10})


def save(fig, name, synthetic):
    if synthetic:
        fig.suptitle("SYNTHETIC DATA (pipeline test only)", color="#dc3c3d", fontweight="bold")
    fig.savefig(FIGS / name, dpi=200)
    plt.close(fig)
    print("saved", FIGS / name)


def identity_axes(ax, lo, hi):
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--", zorder=0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
data_file = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_FILE
data = (pd.read_csv(data_file)[list(COL.values())]
        .rename(columns={v: k for k, v in COL.items()}))
data["treat"] = data.treat.astype(int)
synthetic = "SYNTHETIC" in data_file.name or bool(data.get("synthetic", pd.Series([False])).any())
cases = pd.read_csv(ROOT / "data" / "cases.csv").rename(columns={"id": "case"})
preds = pd.read_csv(RESULTS / "predictions.csv").rename(columns={"case_id": "case"})
fits = pd.read_csv(RESULTS / "fitted_beta.csv")
FIGS.mkdir(parents=True, exist_ok=True)

observed = (data.groupby("case")["treat"].agg(treat_rate="mean", n="size")
            .reset_index().merge(cases, on="case"))

# ---------------------------------------------------------------------------
# 1. Observed treat rate vs. model p(treat), one panel per variant
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, len(MODEL_ORDER), figsize=(13, 4), layout="constrained")
for ax, model in zip(axes, MODEL_ORDER):
    m = preds[preds.model == model].merge(observed, on="case")
    beta = m.beta.iloc[0]
    for drug, marker, fill in [("steroids", "o", HUMAN), ("control", "s", "white")]:
        d = m[m.drug == drug]
        ax.scatter(d.p_treat, d.treat_rate, marker=marker, s=50, facecolor=fill,
                   edgecolor=HUMAN, lw=1.5, label=drug, zorder=2)
    # Label each point with its case id; points that coincide share one label.
    labelled = []
    for _, r in m.iterrows():
        near = [l for l in labelled if abs(l[0] - r.p_treat) < 0.03 and abs(l[1] - r.treat_rate) < 0.03]
        if near:
            near[0][2].append(str(r.case))
        else:
            labelled.append((r.p_treat, r.treat_rate, [str(r.case)]))
    for px, py, ids in labelled:
        ax.annotate(",".join(ids), (px, py), xytext=(-6, -4), ha="right",
                    textcoords="offset points", fontsize=8, color=MUTED)
    identity_axes(ax, 0, 1.02)
    r = np.corrcoef(m.p_treat, m.treat_rate)[0, 1]
    ax.set_title(f"{model}\nβ = {beta:g}, r = {r:.2f}", fontsize=10, color=INK)
    ax.set_xlabel("model p(treat)")
axes[0].set_ylabel("observed treat rate")
axes[0].legend(frameon=False, loc="upper left", fontsize=8)
save(fig, "1_treat_rate_by_model.png", synthetic)

# ---------------------------------------------------------------------------
# 2. Steroid − control difference by urgency × reversibility
# ---------------------------------------------------------------------------
full = preds[preds.model == "full"].merge(observed, on="case")
conds = [(True, True), (False, True), (True, False), (False, False)]
labels = [f"{'urgent' if u else 'nonurgent'}\n{'reversible' if r else 'irreversible'}"
          for u, r in conds]


def steroid_minus_control(df, col):
    out = []
    for u, r in conds:
        cell = df[(df.urgent == u) & (df.reversible == r)].set_index("drug")[col]
        out.append(cell["steroids"] - cell["control"])
    return np.array(out)


human_diff = steroid_minus_control(full, "treat_rate")
model_diff = steroid_minus_control(full, "p_treat")
x = np.arange(len(conds))
w = 0.36
fig, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
ax.bar(x - w / 2 - 0.01, human_diff, w, color=HUMAN, label="humans")
ax.bar(x + w / 2 + 0.01, model_diff, w, color=MODEL,
       label=f"full model (β = {full.beta.iloc[0]:g})")
ax.axhline(0, color=MUTED, lw=1)
if np.allclose(model_diff, 0):  # zero-height bars are invisible; say so
    ax.set_title("full model predicts no steroid − control difference at this β",
                 color=MUTED, fontsize=9)
ax.set_xticks(x, labels)
ax.set_ylabel("treat rate: steroids − control")
ax.legend(frameon=False)
save(fig, "2_steroid_minus_control.png", synthetic)

# ---------------------------------------------------------------------------
# 3. Observed vs. predicted diagnosis rating and diagnosis certainty
#    The model's prediction depends on which outcome the participant saw
#    (treated -> outcome_T, not treated -> outcome_N). Participants' certainty
#    is read off their diagnosis rating: 1 + 2·|rating − 4| (1 = equally likely,
#    7 = certain), the same formula the model applies to its posterior.
# ---------------------------------------------------------------------------
data["certainty"] = 1 + 2 * (data.diagnosis - 4).abs()
obs_rt = (data.groupby(["case", "treat"])[["diagnosis", "certainty"]].mean()
          .reset_index().merge(full, on="case"))
treated = obs_rt.treat == 1
obs_rt["pred_diagnosis"] = np.where(treated, obs_rt.rating_T, obs_rt.rating_N)
obs_rt["pred_certainty"] = np.where(treated, obs_rt.cert_T, obs_rt.cert_N)

fig, axes = plt.subplots(1, 2, figsize=(8, 4.4), layout="constrained")
panels = [(axes[0], "diagnosis", "diagnosis (1 = autoimmune … 7 = infection)"),
          (axes[1], "certainty", "diagnosis certainty (1 = 50/50 … 7 = certain)")]
for ax, what, title in panels:
    for t, marker, fill, lab in [(1, "o", HUMAN, "treated"), (0, "s", "white", "not treated")]:
        d = obs_rt[obs_rt.treat == t]
        ax.scatter(d[f"pred_{what}"], d[what], marker=marker, s=50, facecolor=fill,
                   edgecolor=HUMAN, lw=1.5, label=lab, zorder=2)
    identity_axes(ax, 0.8, 7.2)
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_xlabel(f"full model {what}")
    ax.set_ylabel(f"observed mean {what}")
axes[0].legend(frameon=False, loc="upper left", fontsize=8)
save(fig, "3_diagnosis_and_certainty.png", synthetic)

# ---------------------------------------------------------------------------
# 4. Per-participant β (full model)
# ---------------------------------------------------------------------------
pp = fits[(fits.model == "full") & (fits.level == "participant")]
pooled_beta = fits[(fits.model == "full") & (fits.level == "pooled")].beta.iloc[0]
fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
ax.hist(pp.beta, bins=np.arange(0, 31, 1.5), color=HUMAN, edgecolor="white", lw=2)
ax.axvline(pooled_beta, color=MODEL, lw=2)
ax.text(0.98, 0.95, f"orange line: pooled β = {pooled_beta:g}", transform=ax.transAxes,
        ha="right", va="top", color=INK, fontsize=9)
ax.set_xlabel("fitted β (grid 0–30; values at 0 or 30 are at the grid edge)")
ax.set_ylabel("participants")
save(fig, "4_participant_beta.png", synthetic)

# ---------------------------------------------------------------------------
# 5. Model comparison table
# ---------------------------------------------------------------------------
table = (fits[fits.level == "pooled"][["model", "beta", "loglik", "n_obs", "aic", "bic"]]
         .sort_values("aic").reset_index(drop=True))
table["delta_aic"] = table.aic - table.aic.min()
table["delta_bic"] = table.bic - table.bic.min()
table.to_csv(RESULTS / "model_comparison.csv", index=False)
print("\nModel comparison (pooled fits; lower AIC/BIC is better)")
if synthetic:
    print("*** SYNTHETIC DATA: pipeline test only ***")
print(table.round(2).to_string(index=False))

# ---------------------------------------------------------------------------
# 6. Confidence check
#    The confidence question has no analog in the model, so it is ignored
#    unless it diverges significantly from the certainty implied by the
#    diagnosis rating. Test: Wilcoxon signed-rank over participants' mean
#    (confidence − diagnosis certainty), both on the 1–7 scale.
# ---------------------------------------------------------------------------
diff = (data.confidence - data.certainty).groupby(data.participant).mean()
test = stats.wilcoxon(diff)
rho = stats.spearmanr(data.confidence, data.certainty).statistic
diverges = test.pvalue < 0.05
pd.DataFrame([dict(mean_diff=diff.mean(), n_participants=len(diff),
                   n_positive=int((diff > 0).sum()), wilcoxon_p=test.pvalue,
                   spearman_rho=rho, diverges=diverges)]).to_csv(
    RESULTS / "confidence_check.csv", index=False)
print(f"\nConfidence vs. diagnosis certainty: mean difference {diff.mean():+.2f} "
      f"({(diff > 0).sum()}/{len(diff)} participants > 0), Wilcoxon p = {test.pvalue:.4f}, "
      f"Spearman rho = {rho:.2f}")
print("-> confidence DIVERGES from diagnosis certainty; it cannot simply be ignored."
      if diverges else "-> no significant divergence; confidence is ignored.")
