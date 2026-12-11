"""analysis.py: figures and statistics for the treat-as-test study.

    python analysis.py                      # uses DATA_FILE below
    python analysis.py path/to/long.csv     # or an explicit file

Reads results/ (written by src/fit.jl) and the long-format data, then saves
  results/figures/fig1_task.png             task and setup (one example case)
  results/figures/fig2_model.png            model diagram
  results/figures/fig3_human.png            human results
  results/figures/fig4_model_vs_human.png   model vs. human p(treat)
plus results/human_stats.csv and results/model_comparison.csv.
"""
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy import stats

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"

# Long-format data written by src/reshape_long.py (same file as src/fit.jl).
# The survey's confidence response is not analyzed: when the diagnosis is
# "both equally likely", confidence in it is ill-defined (as participants noted).
DATA_FILE = ROOT / "data" / "processed" / "long.csv"
COL = dict(participant="participant_id", case="case", treat="treated",
           diagnosis="diag_slider")

# Colors follow the entity in every figure: drug (steroids / control) and model.
STEROIDS, CONTROL, MODEL = "#257de0", "#00b894", "#f47230"
NEUTRAL, INK, MUTED, CARD = "#9c9c9c", "#191919", "#666666", "#f9f9f9"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10})
rng = np.random.default_rng(0)

# The four urgency × reversibility conditions, in plotting order.
CONDS = [(False, True), (False, False), (True, True), (True, False)]
COND_LABELS = ["nonurgent\nreversible", "nonurgent\nirreversible",
               "urgent\nreversible", "urgent\nirreversible"]


def save(fig, name, synthetic):
    if synthetic:
        fig.suptitle("SYNTHETIC DATA (pipeline test only)", color="#dc3c3d", fontweight="bold")
    fig.savefig(FIGS / name, dpi=200)
    plt.close(fig)
    print("saved", FIGS / name)


def panel_label(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=13, fontweight="bold",
            color=INK, va="bottom", ha="left")


def boot_ci(x, n=5000):
    """95% bootstrap CI of the mean of x."""
    x = np.asarray(x, dtype=float)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def identity_axes(ax, lo, hi):
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--", zorder=0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
data_file = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_FILE
raw = pd.read_csv(data_file)
synthetic = "SYNTHETIC" in data_file.name or bool(raw.get("synthetic", pd.Series([False])).any())
data = raw[list(COL.values())].rename(columns={v: k for k, v in COL.items()})
data["treat"] = data.treat.astype(int)
cases = pd.read_csv(ROOT / "data" / "cases.csv").rename(columns={"id": "case"})
data = data.merge(cases, on="case")
data["outcome_seen"] = np.where(data.treat == 1, data.outcome_T, data.outcome_N)

preds = pd.read_csv(RESULTS / "predictions.csv").rename(columns={"case_id": "case"})
fits = pd.read_csv(RESULTS / "fitted_beta.csv")
sweep = pd.read_csv(RESULTS / "beta_sweep.csv").rename(columns={"case_id": "case"})
FIGS.mkdir(parents=True, exist_ok=True)

# Main model: β and the outcome values V(o) fitted jointly ("fitted_values").
# The hand-set-values model ("full") is kept as a comparison in Fig 4.
MAIN, HAND = "fitted_values", "full"
main = preds[preds.model == MAIN].merge(cases, on="case")
hand = preds[preds.model == HAND].merge(cases, on="case")
beta_main, beta_hand = main.beta.iloc[0], hand.beta.iloc[0]
vals = pd.read_csv(RESULTS / "fitted_values.csv").set_index("outcome").fitted
def fmt_v(o):
    v = vals[o]
    return f"+{v:g}" if v > 0 else ("0" if v == 0 else f"−{-v:g}")
# Model's predicted diagnosis rating for each response, given the outcome seen.
# (The diagnosis does not depend on V(o) or β, so all models agree here.)
data = data.merge(main[["case", "rating_T", "rating_N"]], on="case")
data["model_rating"] = np.where(data.treat == 1, data.rating_T, data.rating_N)

# Per-case observed treat rate with a bootstrap CI over participants.
per_case = (data.groupby("case").treat
            .agg(rate="mean", lo=lambda x: boot_ci(x)[0], hi=lambda x: boot_ci(x)[1])
            .reset_index().merge(cases, on="case"))

# ---------------------------------------------------------------------------
# Figure 1: task and setup (case 1: steroids, urgent, reversible; treated)
# ---------------------------------------------------------------------------
def card(ax, title):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.025",
                                fc=CARD, ec="#dddddd", lw=1, transform=ax.transAxes))
    ax.text(0.05, 0.95, title, fontsize=11, fontweight="bold", color=INK, va="top")


def wrapped(ax, x, y, text, width, **kw):
    ax.text(x, y, textwrap.fill(text, width), va="top", ha="left", linespacing=1.4, **kw)


def rich_wrapped(ax, x, y, segments, right, fontsize=10, linespacing=1.4):
    """Word-wrapped text from (text, bold) segments, placed word by word
    between x and `right` (axes data coordinates), starting at top y."""
    renderer = ax.figure.canvas.get_renderer()
    to_data = ax.transData.inverted()

    def width(t):
        bb = t.get_window_extent(renderer)
        (x0, y0), (x1, y1) = to_data.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        return x1 - x0, y1 - y0

    probe = ax.text(0, 0, "Ag", fontsize=fontsize)
    line_h = width(probe)[1] * linespacing
    probe.set_text("a a")
    w_aa = width(probe)[0]
    probe.set_text("aa")
    space = w_aa - width(probe)[0]
    probe.remove()
    cx, cy = x, y
    for text, bold in segments:
        for word in text.split():
            if word[0] in ",.;:" and cx > x:  # punctuation attaches to the previous word
                cx -= space
            t = ax.text(cx, cy, word, fontsize=fontsize, color=INK, va="top", ha="left",
                        fontweight="bold" if bold else "normal")
            w = width(t)[0]
            if cx > x and cx + w > right:  # wrap to the next line
                cx, cy = x, cy - line_h
                t.set_position((cx, cy))
            cx += w + space


fig = plt.figure(figsize=(12, 5.6))
ax = fig.add_axes([0.03, 0.04, 0.455, 0.86])
card(ax, "Case scenario and treatment choice")
ax.text(0.05, 0.885, "urgent  ·  reversible  ·  steroids", fontsize=9, color=MUTED, va="top")
# Case story with the survey's bolding (from survey/treat_as_test.qsf, case 1).
rich_wrapped(ax, 0.05, 0.82,
             [("The patient presents with a fever that", False), ("doesn’t respond", True),
              ("to over-the-counter medications. You have access to", False), ("steroids", True),
              (", which are known to treat autoimmune disease but worsen infection. The effect "
               "of the steroids is", False), ("reversible", True), (".", False)],
             right=0.95)
img = ax.inset_axes([0.22, 0.24, 0.56, 0.42])
img.imshow(plt.imread(ROOT / "survey" / "diagrams" / "diagram_steroids.png"))
img.axis("off")
ax.add_patch(FancyBboxPatch((0.05, 0.12), 0.9, 0.075, boxstyle="round,pad=0,rounding_size=0.015",
                            fc="#e1eefc", ec=STEROIDS, lw=1))
for y, label, chosen in [(0.157, "Yes, administer the steroids", True),
                         (0.07, "No, don't administer the steroids", False)]:
    ax.plot(0.09, y, "o", ms=9, mfc=STEROIDS if chosen else "white", mec=STEROIDS if chosen else MUTED)
    ax.text(0.13, y, label, va="center", fontsize=10, color=INK,
            fontweight="bold" if chosen else "normal")
panel_label(ax, "a", x=-0.03, y=1.02)

ax = fig.add_axes([0.515, 0.04, 0.455, 0.86])
card(ax, "Observed outcome and diagnosis")
ax.text(0.05, 0.885, "shown after choosing to treat", fontsize=9, color=MUTED, va="top")
ax.add_patch(FancyBboxPatch((0.05, 0.70), 0.9, 0.12, boxstyle="round,pad=0,rounding_size=0.015",
                            fc="white", ec="#dddddd", lw=1))
ax.text(0.08, 0.76, "After receiving the steroids, the patient's condition improved.",
        va="center", fontsize=10, color=INK)
wrapped(ax, 0.05, 0.62,
        "On a scale of 1 to 7, please rate how likely you think the patient has an infection "
        "or autoimmune disease (1 = extremely likely that the patient has an autoimmune "
        "disease, 4 = both diseases are equally likely, 7 = extremely likely that the "
        "patient has an infection)", 72, fontsize=10, color=INK)
# Slider as displayed by Qualtrics: anchor labels spread evenly (over 2, 4, 6).
x0, x1, ys = 0.1, 0.9, 0.2
xs = np.linspace(x0, x1, 7)
ax.plot([x0, x1], [ys, ys], color=NEUTRAL, lw=4, solid_capstyle="round")
for i, x in enumerate(xs):
    ax.text(x, ys + 0.05, str(i + 1), ha="center", fontsize=9, color=MUTED)
for x, label in zip(xs[[1, 3, 5]], ["extremely likely\nautoimmune disease",
                                    "both diseases are\nequally likely",
                                    "extremely likely\ninfection"]):
    ax.text(x, ys + 0.1, label, ha="center", va="bottom", fontsize=8.5, color=MUTED)
ax.add_patch(FancyBboxPatch((xs[3] - 0.008, ys - 0.035), 0.016, 0.07,
                            boxstyle="round,pad=0,rounding_size=0.006", fc="#cccccc", ec=MUTED))
panel_label(ax, "b", x=-0.03, y=1.02)
save(fig, "fig1_task.png", synthetic)

# ---------------------------------------------------------------------------
# Figure 2: model diagram
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(15.5, 6.2))
ax.set_xlim(-0.1, 20.4)
ax.set_ylim(0, 8.4)
ax.axis("off")


# Urgency and reversibility are highlighted wherever they enter the model.
# (Violet vs. yellow: normal-vision ΔE 44, worst color-blind ΔE 32.)
URG, REV = "#f8b4ad", "#fbdc8c"


def rich_line(ax, x, y, segments, fontsize=10, color=INK, ha="left", va="top"):
    """One line of text from (text, highlight) segments; a leading space in a
    segment's text means "put a space before it". Highlighted segments get a
    tinted background."""
    renderer = ax.figure.canvas.get_renderer()
    to_data = ax.transData.inverted()

    def width(t):
        bb = t.get_window_extent(renderer)
        return to_data.transform([bb.x1, bb.y0])[0] - to_data.transform([bb.x0, bb.y0])[0]

    probe = ax.text(0, 0, "a a", fontsize=fontsize)
    space = width(probe)
    probe.set_text("aa")
    space -= width(probe)
    probe.remove()
    texts, cx = [], x
    for txt, hl in segments:
        if txt.startswith(" "):
            cx += space
            txt = txt.lstrip()
        t = ax.text(cx, y, txt, fontsize=fontsize, color=color, va=va, ha="left",
                    bbox=dict(boxstyle="round,pad=0.12", fc=hl, ec="none") if hl else None)
        texts.append(t)
        cx += width(t)
    if ha == "center":
        for t in texts:
            t.set_x(t.get_position()[0] - (cx - x) / 2)


def box(x, y, w, h, title, lines, fc="white", ec=INK, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.15",
                                fc=fc, ec=ec, lw=1.3, ls=ls))
    ax.text(x + 0.2, y + h - 0.25, title, fontsize=11, fontweight="bold", color=INK, va="top")
    for i, (txt, kw) in enumerate(lines):
        segs = txt if isinstance(txt, list) else [(txt, None)]
        rich_line(ax, x + 0.2, y + h - 0.85 - 0.48 * i, segs, fontsize=kw.get("size", 10),
                  color=kw.get("color", INK))
    return dict(l=x, r=x + w, b=y, t=y + h, cx=x + w / 2, cy=y + h / 2)


def arrow(p, q, label=None, rad=0.0, lpos=0.5, loff=(0, 0.18)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=INK, lw=1.2,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if label:
        mx = p[0] + lpos * (q[0] - p[0]) + loff[0]
        my = p[1] + lpos * (q[1] - p[1]) + loff[1]
        ax.text(mx, my, label, ha="center", va="bottom", fontsize=9, color=MUTED,
                bbox=dict(fc="white", ec="none", pad=1))


plain, small = {}, {"size": 9, "color": MUTED}
TOP, H = 2.6, 4.1
case = box(0.0, TOP, 3.4, H, "1  Case (observed)",
           [("drug: steroids or control", plain),
            ([("urgent $u$", URG), (": yes / no", None)], plain),
            ([("reversible $r$", REV), (": yes / no", None)], plain)])
decide = box(4.2, TOP, 5.0, H, "2  Decide whether to treat",
             [(r"$U(a) = \mathrm{E}_{d\sim P(d)}[\,V(o)\mid a\,] + \beta\,\mathrm{IG}(a)$", plain),
              (r"$\mathrm{IG}(a) = H[P(d)] - \mathrm{E}_{o\mid a}\,H[P(d\mid a,o)]$", plain),
              (r"$P(a) = \mathrm{softmax}(\tau\,U(a)),\ \ \tau = 0.3$", plain),
              (r"$a \in$ {treat, no treat};  $\beta$, $V(o)$ fitted", small),
              ([(rf"$V(o)$: improve {fmt_v('improve')},", None), (f" same {fmt_v('same')}", URG), (",", None),
                (f" full recovery {fmt_v('full_recovery')}", REV), (",", None)], small),
               ([(f"partial recovery {fmt_v('partial_recovery')}", REV), (",", None),
                 (f" organ failure {fmt_v('organ_failure')}", URG)], small)])
outcome = box(10.0, TOP, 5.4, H, "3  Observe outcome",
              [([(r"$o \sim P(o \mid a, d, \mathrm{drug},$", None), (r" $u$", URG), (r"$,$", None),
                 (r" $r$", REV), (r"$)$", None)], plain),
               ("steroids: improve if autoimmune,", small),
               ("     worsen if infection", small),
               ("control drug: 50/50 improve / worsen", small),
               ([("worsen:", None), (" full recovery if reversible,", REV)], small),
               ([("     ", None), (" else partial recovery", REV)], small),
               ([("no treatment:", None), (" organ failure if urgent, else same", URG)], small)])
diagnose = box(16.2, TOP, 4.2, H, "4  Diagnose",
               [(r"$P(d\mid a,o) \propto P(o\mid a,d)\,P(d)$", plain),
                ("exact: enumerate both diseases", small),
                (r"rating $= 1 + 6\,P(\mathrm{inf.}\mid a,o)$", plain),
                ("(1 = autoimmune … 7 = infection)", small)])
prior = box(6.0, 0.2, 7.0, 1.45, "Disease $d$ (hidden)",
            [(r"$P(d)$:  autoimmune 0.5,  infection 0.5", plain)],
            fc=CARD, ec=MUTED, ls="--")

arrow((case["r"], case["cy"]), (decide["l"], decide["cy"]))
arrow((decide["r"], decide["cy"]), (outcome["l"], outcome["cy"]), "a", loff=(0, 0.1))
arrow((outcome["r"], outcome["cy"]), (diagnose["l"], diagnose["cy"]), "o", loff=(0, 0.1))
arrow((case["cx"], case["t"]), (outcome["cx"], outcome["t"]), rad=-0.22)
mid_x = (case["cx"] + outcome["cx"]) / 2
rich_line(ax, mid_x, 8.15, [("drug,", None), (" u", URG), (",", None), (" r", REV),
                            (" (case determines outcomes)", None)],
          fontsize=9, color=MUTED, ha="center", va="center")
arrow((prior["l"] + 1.0, prior["t"]), (decide["cx"], decide["b"]), "belief P(d)",
      lpos=0.5, loff=(-0.9, -0.15))
arrow((prior["r"] - 1.0, prior["t"]), (outcome["cx"], outcome["b"]), "true d",
      lpos=0.5, loff=(0.6, -0.15))
arrow((prior["r"], prior["cy"]), (diagnose["cx"], diagnose["b"]), "prior P(d)", rad=0.25,
      lpos=0.6, loff=(0.5, -0.5))
rich_line(ax, 0.0, 0.5, [("highlighted:", None), (" urgency", URG), (" reversibility", REV)],
          fontsize=9, color=MUTED, va="center")
save(fig, "fig2_model.png", synthetic)

# ---------------------------------------------------------------------------
# Figure 3: human results
# ---------------------------------------------------------------------------
def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def sig_bracket(ax, x0, x1, y, p, fontsize=9):
    """Horizontal bar from x0 to x1 at height y with the significance mark just above it."""
    ax.plot([x0, x1], [y, y], color=INK, lw=0.9, solid_capstyle="butt", zorder=3)
    ax.text((x0 + x1) / 2, y + 0.005, stars(p), ha="center", va="bottom", fontsize=fontsize,
            color=INK, zorder=4)


fig = plt.figure(figsize=(17, 5.4), layout="constrained")
axes = fig.subplots(1, 3, width_ratios=[1.15, 1.5, 1])

# (a) p(treat) per scenario: steroids vs. control side by side in each condition
ax = axes[0]
x = np.arange(len(CONDS))
w = 0.38
for dx, drug, color in [(-w / 2 - 0.01, "steroids", STEROIDS), (w / 2 + 0.01, "control", CONTROL)]:
    d = per_case[per_case.drug == drug].set_index(["urgent", "reversible"]).loc[CONDS]
    ax.bar(x + dx, d.rate, w, color=color, label=drug)
    ax.errorbar(x + dx, d.rate, yerr=[d.rate - d.lo, d.hi - d.rate], fmt="none",
                ecolor=INK, elinewidth=1, capsize=3)
# Paired test per condition: exact McNemar on participants who chose
# differently for the steroid and control case.
wide = data.pivot_table(index="participant", columns=["urgent", "reversible", "drug"],
                        values="treat", aggfunc="first")
mcnemar_rows = []
for xi, (u, r_), label in zip(x, CONDS, COND_LABELS):
    s_, c_ = wide[(u, r_, "steroids")].astype(bool), wide[(u, r_, "control")].astype(bool)
    n_s, n_c = int((s_ & ~c_).sum()), int((~s_ & c_).sum())
    p = stats.binomtest(n_s, n_s + n_c, 0.5).pvalue if n_s + n_c else 1.0
    mcnemar_rows.append(dict(factor="drug | " + label.replace("\n", " "), level0="control",
                             level1="steroids", p_treat_level0=c_.mean(), p_treat_level1=s_.mean(),
                             mean_diff=s_.mean() - c_.mean(), n_participants=len(s_),
                             test="McNemar exact", p_value=p))
    sig_bracket(ax, xi - w - 0.01, xi + w + 0.01, 1.07, p)
ax.set_xticks(x, COND_LABELS)
ax.set_ylim(0, 1.15)
ax.set_yticks(np.linspace(0, 1, 6))
ax.set_ylabel("p(treat)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9, ncol=2)
panel_label(ax, "a", x=-0.14)

# (b) diagnosis ratings, grouped by the outcome participants saw
DIAG_GROUPS = [  # (label, selector, color)
    ("steroids\n→ improved", (data.drug == "steroids") & (data.treat == 1) & (data.outcome_seen == "improve"), STEROIDS),
    ("steroids\n→ worsened", (data.drug == "steroids") & (data.treat == 1) & (data.outcome_seen != "improve"), STEROIDS),
    ("control\n→ improved", (data.drug == "control") & (data.treat == 1) & (data.outcome_seen == "improve"), CONTROL),
    ("control\n→ worsened", (data.drug == "control") & (data.treat == 1) & (data.outcome_seen != "improve"), CONTROL),
    ("no treatment\n→ organ fail.", (data.treat == 0) & (data.outcome_seen == "organ_failure"), NEUTRAL),
    ("no treatment\n→ same", (data.treat == 0) & (data.outcome_seen == "same"), NEUTRAL),
]
ax = axes[1]
labels = []
for i, (label, sel, color) in enumerate(DIAG_GROUPS):
    d = data[sel]
    labels.append(f"{label}\nn = {len(d)}")
    if d.empty:
        continue
    jitter = rng.uniform(-0.18, 0.18, len(d))
    ax.scatter(i + jitter, d.diagnosis + rng.uniform(-0.12, 0.12, len(d)), s=14,
               color=color, alpha=0.55, lw=0, zorder=2,
               label="participant ratings" if i == 0 else None)
    lo, hi = boot_ci(d.diagnosis) if len(d) > 1 else (d.diagnosis.mean(),) * 2
    ax.errorbar(i + 0.32, d.diagnosis.mean(), yerr=[[d.diagnosis.mean() - lo], [hi - d.diagnosis.mean()]],
                fmt="o", color=INK, ms=5, capsize=3, elinewidth=1, zorder=3,
                label="mean ± 95% CI" if i == 0 else None)
    ax.plot([i - 0.28, i + 0.28], [d.model_rating.mean()] * 2, color=MODEL, lw=2.5, zorder=4,
            label="Bayesian observer" if i == 0 else None)
ax.set_xticks(range(len(DIAG_GROUPS)), labels, fontsize=8.5)
ax.set_ylim(0.5, 7.5)
ax.set_yticks(range(1, 8), ["1  autoimmune", "2", "3", "4  equally likely", "5", "6", "7  infection"])
ax.set_ylabel("diagnosis rating")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9)
panel_label(ax, "b", x=-0.2)

# (c) main effects: p(treat) by each factor, per-participant marginal rates
FACTORS = [("urgency", "urgent", ["nonurgent", "urgent"]),
           ("reversibility", "reversible", ["irreversible", "reversible"]),
           ("drug", "is_steroids", ["control", "steroids"])]
data["is_steroids"] = data.drug == "steroids"
ax = axes[2]
stat_rows = []
for g, (name, col, levels) in enumerate(FACTORS):
    rates = data.groupby(["participant", col]).treat.mean().unstack().reindex(columns=[False, True])
    diff = rates[True] - rates[False]
    p = stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
    stat_rows.append(dict(factor=name, level0=levels[0], level1=levels[1],
                          p_treat_level0=rates[False].mean(), p_treat_level1=rates[True].mean(),
                          mean_diff=diff.mean(), n_participants=len(diff),
                          test="Wilcoxon signed-rank", p_value=p))
    colors = [CONTROL, STEROIDS] if name == "drug" else [NEUTRAL, NEUTRAL]
    for k, (lvl, level_name) in enumerate([(False, levels[0]), (True, levels[1])]):
        xi = g * 2.6 + k
        m = rates[lvl].mean()
        lo, hi = boot_ci(rates[lvl])
        ax.bar(xi, m, 0.85, color=colors[k])
        ax.errorbar(xi, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    sig_bracket(ax, g * 2.6 - 0.42, g * 2.6 + 1.42, 1.04, p)
    ax.text(g * 2.6 + 0.5, 1.12, f"Δ = {diff.mean():+.2f}\n" + ("p < 0.001" if p < 0.001 else f"p = {p:.3f}"),
            ha="center", va="bottom", fontsize=8.5, color=INK)
ax.set_xticks([g * 2.6 + k for g in range(3) for k in range(2)],
              [lvl for _, _, levels in FACTORS for lvl in levels], fontsize=8.5, rotation=30, ha="right")
ax.set_ylim(0, 1.28)
ax.set_yticks(np.linspace(0, 1, 6))
ax.set_ylabel("p(treat)")
panel_label(ax, "c", x=-0.16)
save(fig, "fig3_human.png", synthetic)
# Urgency × reversibility: the reversibility effect within urgent and within
# non-urgent cases (per participant, averaged over drug), and their difference.
cell = data.groupby(["participant", "urgent", "reversible"]).treat.mean().unstack(["urgent", "reversible"])
rev_effect = {u: cell[(u, True)] - cell[(u, False)] for u in (True, False)}
interaction_rows = []
for name, diff, l0, l1, r0, r1 in [
        ("reversibility | urgent", rev_effect[True], "irreversible", "reversible",
         cell[(True, False)], cell[(True, True)]),
        ("reversibility | nonurgent", rev_effect[False], "irreversible", "reversible",
         cell[(False, False)], cell[(False, True)]),
        ("urgency × reversibility", rev_effect[True] - rev_effect[False],
         "rev. effect | nonurgent", "rev. effect | urgent", rev_effect[False], rev_effect[True])]:
    p = stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
    interaction_rows.append(dict(factor=name, level0=l0, level1=l1, p_treat_level0=r0.mean(),
                                 p_treat_level1=r1.mean(), mean_diff=diff.mean(),
                                 n_participants=len(diff), test="Wilcoxon signed-rank", p_value=p))
pd.DataFrame(stat_rows + mcnemar_rows + interaction_rows).to_csv(RESULTS / "human_stats.csv", index=False)

# ---------------------------------------------------------------------------
# Figure 4: model vs. humans
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(11.5, 5.0), layout="constrained")
left, right = fig.subfigures(1, 2, width_ratios=[1, 1.25])

# (a) human vs. model p(treat) at the fitted β
ax = left.subplots()
m = main.merge(per_case[["case", "rate", "lo", "hi"]], on="case")
mh = hand.merge(per_case[["case", "rate"]], on="case").set_index("case").loc[m.case]
for (_, r), ph in zip(m.iterrows(), mh.p_treat):
    ax.plot([ph, r.p_treat], [r.rate, r.rate], color=NEUTRAL, lw=0.8, zorder=1)
ax.scatter(mh.p_treat, mh.rate, marker="o", s=40, facecolor="white", edgecolor=NEUTRAL,
           lw=1.2, label=f"hand-set values (β = {beta_hand:g})", zorder=1.5)
for drug, marker, color in [("steroids", "o", STEROIDS), ("control", "s", CONTROL)]:
    d = m[m.drug == drug]
    ax.scatter(d.p_treat, d.rate, marker=marker, s=60, color=color, edgecolor="white",
               lw=1.5, label=drug, zorder=2)
identity_axes(ax, 0, 1.02)
r_fit = np.corrcoef(m.p_treat, m.rate)[0, 1]
r_hand = np.corrcoef(mh.p_treat, mh.rate)[0, 1]
ax.text(0.97, 0.10, f"r = {r_fit:.2f}", transform=ax.transAxes, ha="right", fontsize=11, color=INK)
ax.text(0.97, 0.04, f"hand-set values: r = {r_hand:.2f}", transform=ax.transAxes, ha="right",
        fontsize=8.5, color=MUTED)
ax.set_xlabel(f"model p(treat)  (fitted values, β = {beta_main:g})")
ax.set_ylabel("human p(treat)")
ax.legend(frameon=False, loc="upper left", fontsize=9)
panel_label(ax, "a", x=-0.18)

# (b) agreement vs. β: correlation across the 8 scenarios, and log-likelihood
y = data.treat.to_numpy()
def sweep_curve(model):
    rows = []
    for b, g in sweep[sweep.model == model].groupby("beta"):
        p = g.set_index("case").p_treat
        p_resp = p.loc[data.case].to_numpy()
        rows.append(dict(beta=b, r=np.corrcoef(p.loc[per_case.case], per_case.rate)[0, 1],
                         loglik=np.sum(np.where(y == 1, np.log(p_resp), np.log(1 - p_resp)))))
    return pd.DataFrame(rows)
curve, curve_hand = sweep_curve(MAIN), sweep_curve(HAND)
best = curve.loc[curve.loglik.idxmax()]
ax_r, ax_ll = right.subplots(2, 1, sharex=True)
for a_, col, ylabel in [(ax_r, "r", "r (human, model)\nacross 8 scenarios"),
                        (ax_ll, "loglik", "log-likelihood\nof choices")]:
    a_.axvspan(curve.beta.min(), 0, color="#efefef", zorder=0)
    a_.plot(curve_hand.beta, curve_hand[col], color=NEUTRAL, lw=1.5, label="hand-set values")
    a_.plot(curve.beta, curve[col], color=MODEL, lw=2, label="fitted values")
    a_.axvline(beta_main, color=INK, lw=1, ls="--")
    a_.set_ylabel(ylabel)
ax_r.text(curve.beta.min() + 0.6, ax_r.get_ylim()[0] + 0.01, "β < 0:\naverse to treat-as-test action",
          fontsize=8.5, color=MUTED, va="bottom")
ax_ll.plot(best.beta, best.loglik, "o", color=INK, ms=6)
lo, hi = ax_ll.get_ylim()
ax_ll.annotate(f"fitted β = {beta_main:g}", (best.beta, best.loglik),
               xytext=(best.beta + 2, lo + 0.3 * (hi - lo)), fontsize=8.5, color=INK,
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax_r.legend(frameon=False, loc="upper right", fontsize=8.5)
ax_ll.set_xlabel("β (weight on information gain)")
panel_label(ax_r, "b", x=-0.2, y=1.08)
save(fig, "fig4_model_vs_human.png", synthetic)

# ---------------------------------------------------------------------------
# Figure S1: per-participant β (outcome values fixed at the pooled fit)
# ---------------------------------------------------------------------------
# With the values fixed, every steroid case carries the same information gain
# and control cases carry none, so a participant's β depends only on how many
# of the 4 steroid cases they treated.
pp = fits[(fits.model == MAIN) & (fits.level == "participant")]
n_ster = (data[data.drug == "steroids"].groupby("participant").treat.sum()
          .rename("n_steroids").reset_index())
pp = pp.merge(n_ster, left_on="participant_id", right_on="participant")
counts = pp.groupby("beta").agg(n=("participant_id", "size"), k=("n_steroids", "first")).reset_index()
grid_max = sweep.beta.max()
fig, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
xpos = np.arange(len(counts))
ax.bar(xpos, counts.n, 0.7, color=MODEL)
for xi, r in zip(xpos, counts.itertuples()):
    ax.text(xi, r.n + 0.15, f"{r.n}", ha="center", fontsize=9, color=INK)
labels = [(f"≥ {b:g}" if b >= grid_max else f"{b:g}") + f"\ntreated {k}/4" for b, k in zip(counts.beta, counts.k)]
ax.set_xticks(xpos, labels, fontsize=9)
ax.text(0.98, 0.95, f"pooled fit: β = {beta_main:g}", transform=ax.transAxes, ha="right",
        va="top", fontsize=8.5, color=MUTED)
ax.set_ylim(0, counts.n.max() + 1.5)
ax.set_xlabel("per-participant β  (steroid cases treated)")
ax.set_ylabel("participants")
save(fig, "figS1_beta_participants.png", synthetic)

# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
print("\nHuman effects on p(treat)")
print(pd.DataFrame(stat_rows + mcnemar_rows + interaction_rows).round(3).to_string(index=False))

table = (fits[fits.level == "pooled"][["model", "beta", "loglik", "n_obs", "aic", "bic"]]
         .sort_values("aic").reset_index(drop=True))
table["delta_aic"] = table.aic - table.aic.min()
table["delta_bic"] = table.bic - table.bic.min()
table.to_csv(RESULTS / "model_comparison.csv", index=False)
print("\nModel comparison (pooled fits; lower AIC/BIC is better)")
if synthetic:
    print("*** SYNTHETIC DATA: pipeline test only ***")
print(table.round(2).to_string(index=False))
