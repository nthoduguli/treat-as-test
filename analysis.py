r"""analysis.py: figures and statistics for the treat-as-test study.

    python analysis.py                      # uses DATA_FILE below
    python analysis.py path/to/long.csv     # or an explicit file

Reads results/ (written by src/fit.jl) and the long-format data, then saves
figures (.pdf for LaTeX, .png for previewing) to results/figures/, each drawn
at its final printed size for a two-column paper (text width 7.0 in, column
width 3.35 in), so include them at natural size, e.g. \includegraphics{fig3_choices.pdf}:
  fig1_task          text width    task and setup (one example case)
  fig2_model         text width    model diagram
  fig3_choices       column width  p(treat) per scenario, steroids vs. control, with model
  fig4_beta          column width  log-likelihood as a function of β
  fig5_fit           column width  human vs. held-out model p(treat)
  fig6_comparison    column width  ablations of the main model (ΔBIC)
  fig7_diagnosis     column width  diagnosis ratings vs. the Bayesian observer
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
# Sizes are in inches at print size; fonts are 6.5–8 pt as printed.
TEXT_W, COL_W = 7.0, 3.35
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED,
                     "font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "lines.linewidth": 1.2, "pdf.fonttype": 42,
                     "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02})
rng = np.random.default_rng(0)

# The four urgency × reversibility conditions, in plotting order.
CONDS = [(False, True), (False, False), (True, True), (True, False)]
COND_LABELS = ["nonurgent\nreversible", "nonurgent\nirreversible",
               "urgent\nreversible", "urgent\nirreversible"]


def save(fig, name, synthetic):
    """Save `name`.pdf and `name`.png at the figure's own (print) size."""
    if synthetic:
        fig.suptitle("SYNTHETIC DATA (pipeline test only)", color="#dc3c3d", fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("saved", FIGS / f"{name}.pdf", "(+ .png)")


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

# Main model: prespecified outcome values V(o) with β fitted ("full"). The model
# with V(o) fitted jointly ("fitted_values") is kept as a comparison in Fig 4.
MAIN, FIT = "full", "fitted_values"
main = preds[preds.model == MAIN].merge(cases, on="case")
fitv = preds[preds.model == FIT].merge(cases, on="case")
beta_main = main.beta.iloc[0]
vals = pd.read_csv(RESULTS / "fitted_values.csv").set_index("outcome").hand_set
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
                                fc=CARD, ec="#dddddd", lw=0.8, transform=ax.transAxes))
    ax.text(0.05, 0.955, title, fontsize=8, fontweight="bold", color=INK, va="top")


def rich_wrapped(ax, x, y, segments, right, fontsize=7, linespacing=1.4):
    """Word-wrapped text from (text, bold) segments, placed word by word
    between x and `right` (axes data coordinates), starting at top y.
    Returns the y of the bottom of the last line."""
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
            if cx > x and cx + w > right and word[0] not in ",.;:":  # wrap to the next line
                cx, cy = x, cy - line_h
                t.set_position((cx, cy))
            cx += w + space
    return cy - line_h / linespacing


fig = plt.figure(figsize=(TEXT_W, 3.3))
fig.canvas.draw()
ax = fig.add_axes([0.025, 0.02, 0.465, 0.9])
card(ax, "Case scenario and treatment choice")
ax.text(0.05, 0.885, "urgent  ·  reversible  ·  steroids", fontsize=6.5, color=MUTED, va="top")
# Case story with the survey's bolding (from survey/treat_as_test.qsf, case 1).
rich_wrapped(ax, 0.05, 0.815,
             [("The patient presents with a fever that", False), ("doesn’t respond", True),
              ("to over-the-counter medications. You have access to", False), ("steroids", True),
              (", which are known to treat autoimmune disease but worsen infection. The effect "
               "of the steroids is", False), ("reversible", True), (".", False)],
             right=0.95)
img = ax.inset_axes([0.2, 0.25, 0.6, 0.4])
img.imshow(plt.imread(ROOT / "survey" / "diagrams" / "diagram_steroids.png"))
img.axis("off")
ax.add_patch(FancyBboxPatch((0.05, 0.125), 0.9, 0.075, boxstyle="round,pad=0,rounding_size=0.015",
                            fc="#e1eefc", ec=STEROIDS, lw=0.8))
for y, label, chosen in [(0.162, "Yes, administer the steroids", True),
                         (0.07, "No, don't administer the steroids", False)]:
    ax.plot(0.09, y, "o", ms=5, mew=0.8, mfc=STEROIDS if chosen else "white",
            mec=STEROIDS if chosen else MUTED)
    ax.text(0.13, y, label, va="center", fontsize=7, color=INK,
            fontweight="bold" if chosen else "normal")

ax = fig.add_axes([0.51, 0.02, 0.465, 0.9])
card(ax, "Observed outcome and diagnosis")
ax.text(0.05, 0.885, "shown after choosing to treat", fontsize=6.5, color=MUTED, va="top")
ax.add_patch(FancyBboxPatch((0.05, 0.70), 0.9, 0.13, boxstyle="round,pad=0,rounding_size=0.015",
                            fc="white", ec="#dddddd", lw=0.8))
rich_wrapped(ax, 0.08, 0.80, [("After receiving the steroids, the patient's condition improved.", False)],
             right=0.92)
rich_wrapped(ax, 0.05, 0.64,
             [("On a scale of 1 to 7, please rate how likely you think the patient has an infection "
               "or autoimmune disease (1 = extremely likely that the patient has an autoimmune "
               "disease, 4 = both diseases are equally likely, 7 = extremely likely that the "
               "patient has an infection)", False)], right=0.95)
# Slider as displayed by Qualtrics: anchor labels spread evenly (over 2, 4, 6).
x0, x1, ys = 0.1, 0.9, 0.17
xs = np.linspace(x0, x1, 7)
ax.plot([x0, x1], [ys, ys], color=NEUTRAL, lw=2.5, solid_capstyle="round")
for i, x in enumerate(xs):
    ax.text(x, ys + 0.045, str(i + 1), ha="center", fontsize=6.5, color=MUTED)
for x, label in zip(xs[[1, 3, 5]], ["extremely likely\nautoimmune disease",
                                    "both diseases are\nequally likely",
                                    "extremely likely\ninfection"]):
    ax.text(x, ys + 0.105, label, ha="center", va="bottom", fontsize=6, color=MUTED)
ax.add_patch(FancyBboxPatch((xs[3] - 0.008, ys - 0.035), 0.016, 0.07,
                            boxstyle="round,pad=0,rounding_size=0.006", fc="#cccccc", ec=MUTED, lw=0.6))
save(fig, "fig1_task", synthetic)

# ---------------------------------------------------------------------------
# Figure 2: model diagram
# ---------------------------------------------------------------------------
# Laid out in inches at print size (axes data units = inches). Three rows: the
# observed case on top, the three steps of a trial in the middle, and the
# hidden disease at the bottom, so every arrow is straight and none cross.
FIG2_H = 3.3
fig = plt.figure(figsize=(TEXT_W, FIG2_H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, TEXT_W)
ax.set_ylim(0, FIG2_H)
ax.axis("off")
fig.canvas.draw()

# Urgency and reversibility are highlighted wherever they enter the model.
URG, REV = "#f8b4ad", "#fbdc8c"
LINE = 0.175          # line spacing inside boxes (in)
PAD = 0.08            # inner padding of boxes (in)


def rich_line(ax, x, y, segments, fontsize=7, color=INK, ha="left", va="top", weight="normal"):
    """One line of text from (text, highlight) segments; a leading space in a
    segment's text means "put a space before it". Highlighted segments get a
    tinted background. Returns the x where the line ends."""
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
        t = ax.text(cx, y, txt, fontsize=fontsize, color=color, va=va, ha="left", fontweight=weight,
                    bbox=dict(boxstyle="round,pad=0.1", fc=hl, ec="none") if hl else None)
        texts.append(t)
        cx += width(t)
    shift = {"center": (cx - x) / 2, "right": cx - x}.get(ha, 0)
    for t in texts:
        t.set_x(t.get_position()[0] - shift)
    return cx - shift


def frame(x, y, w, h, fc="white", ec=INK, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fc, ec=ec, lw=0.9, ls=ls))
    return dict(l=x, r=x + w, b=y, t=y + h, cx=x + w / 2, cy=y + h / 2)


def box(x, y, w, h, title, lines):
    """Box with a bold title and lines of (segments-or-text, style) below it."""
    b = frame(x, y, w, h)
    ax.text(x + PAD, y + h - PAD, title, fontsize=7.5, fontweight="bold", color=INK, va="top")
    for i, (txt, kw) in enumerate(lines):
        segs = txt if isinstance(txt, list) else [(txt, None)]
        rich_line(ax, x + PAD, y + h - PAD - 0.25 - LINE * i, segs,
                  fontsize=kw.get("size", 7), color=kw.get("color", INK))
    return b


def arrow(p, q, label=None, side="right", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=INK, lw=0.9,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))
    if label:
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        if p[1] == q[1]:   # horizontal: label above
            rich_line(ax, mx, my + 0.04, label, fontsize=6.5, color=MUTED, ha="center", va="bottom")
        else:              # vertical: label beside
            dx = 0.05 if side == "right" else -0.05
            if side == "right":
                rich_line(ax, mx + dx, my, label, fontsize=6.5, color=MUTED, va="center")
            else:
                ax.text(mx + dx, my, "".join(t for t, _ in label), fontsize=6.5, color=MUTED,
                        va="center", ha="right")


plain, small = {}, {"size": 6.5, "color": MUTED}
ROW_H = 0.32                        # height of the one-line top and bottom boxes
MID_B, MID_H = 0.73, 1.8           # middle row
GAP = 0.33
cols = [(0.02, 2.2), (2.22 + GAP, 2.0), (4.22 + 2 * GAP, TEXT_W - 0.02 - (4.22 + 2 * GAP))]

decide = box(cols[0][0], MID_B, cols[0][1], MID_H, "2  Decide whether to treat",
             [(r"$U(a) = \mathrm{E}_{d\sim P(d)}[\,V(o)\mid a\,] + \beta\,\mathrm{IG}(a)$", plain),
              (r"$\mathrm{IG}(a) = H[P(d)] - \mathrm{E}_{o\mid a}\,H[P(d\mid a,o)]$", plain),
              (r"$P(a) = \mathrm{softmax}(\tau\,U(a)),\ \ \tau = 0.3$", plain),
              (r"$a \in$ {treat, no treat};  $\beta$ fitted", small),
              ([(rf"$V(o)$: improve {fmt_v('improve')},", None), (f" same {fmt_v('same')}", URG), (",", None)], small),
              ([(f"full recovery {fmt_v('full_recovery')}", REV), (",", None),
                (f" partial recovery {fmt_v('partial_recovery')}", REV), (",", None)], small),
              ([(f"organ failure {fmt_v('organ_failure')}", URG)], small)])
outcome = box(cols[1][0], MID_B, cols[1][1], MID_H, "3  Observe outcome",
              [([(r"$o \sim P(o \mid a, d, \mathrm{drug},$", None), (r" $u$", URG), (r"$,$", None),
                 (r" $r$", REV), (r"$)$", None)], plain),
               ("steroids: improve if autoimmune,", small),
               ("    worsen if infection", small),
               ("control drug: 50/50 improve / worsen", small),
               ([("worsen:", None), (" full recovery if reversible,", REV)], small),
               ([("   ", None), (" else partial recovery", REV)], small),
               ([("no treatment:", None), (" organ failure if urgent,", URG)], small),
               ([("   ", None), (" else same", URG)], small)])
diagnose = box(cols[2][0], MID_B, cols[2][1], MID_H, "4  Diagnose",
               [(r"$P(d\mid a,o) \propto P(o\mid a,d)\,P(d)$", plain),
                ("exact: enumerate both diseases", small),
                (r"rating $= 1 + 6\,P(\mathrm{inf.}\mid a,o)$", plain),
                ("(1 = autoimmune … 7 = infection)", small)])

# Top: the observed case, one line.
top_b = MID_B + MID_H + GAP + 0.05
case = frame(cols[0][0], top_b, TEXT_W - 0.04, ROW_H)
yc = case["cy"]
xe = rich_line(ax, case["l"] + PAD, yc, [("1  Case (observed)", None)], fontsize=7.5, va="center", weight="bold")
rich_line(ax, xe + 0.15, yc, [("drug: steroids or control", None), ("  ·  ", None),
                              ("urgent $u$", URG), (": yes / no", None), ("  ·  ", None),
                              ("reversible $r$", REV), (": yes / no", None)], va="center")
# Bottom: the hidden disease, one line.
prior = frame(cols[0][0], 0.02, TEXT_W - 0.04, ROW_H, fc=CARD, ec=MUTED, ls="--")
xe = rich_line(ax, prior["l"] + PAD, prior["cy"], [("Disease $d$ (hidden)", None)], fontsize=7.5,
               va="center", weight="bold")
rich_line(ax, xe + 0.15, prior["cy"], [(r"$P(d)$:  autoimmune 0.5,  infection 0.5", None)], va="center")

arrow((decide["cx"], case["b"]), (decide["cx"], decide["t"]))
arrow((outcome["cx"], case["b"]), (outcome["cx"], outcome["t"]),
      [("drug,", None), (" $u$", URG), (",", None), (" $r$", REV), (" (determine outcomes)", None)])
arrow((decide["r"], decide["cy"]), (outcome["l"], outcome["cy"]), [("$a$", None)])
arrow((outcome["r"], outcome["cy"]), (diagnose["l"], diagnose["cy"]), [("$o$", None)])
for b, lab in [(decide, "belief $P(d)$"), (outcome, "true $d$"), (diagnose, "prior $P(d)$")]:
    arrow((b["cx"], prior["t"]), (b["cx"], b["b"]), [(lab, None)])
save(fig, "fig2_model", synthetic)

# ---------------------------------------------------------------------------
# Human results: Figure 3 (choices) and Figure 7 (diagnosis ratings)
# ---------------------------------------------------------------------------
def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def sig_bracket(ax, x0, x1, y, p, fontsize=7, tick=0.0):
    """Horizontal bar from x0 to x1 at height y with the significance mark just above it.
    `tick` > 0 adds short downward ends (for brackets spanning groups)."""
    ax.plot([x0, x0, x1, x1], [y - tick, y, y, y - tick], color=INK, lw=0.7,
            solid_capstyle="butt", zorder=3)
    ax.text((x0 + x1) / 2, y + 0.005, stars(p), ha="center", va="bottom", fontsize=fontsize,
            color=INK, zorder=4)


ERR = dict(ecolor=INK, elinewidth=0.7, capsize=2, capthick=0.7)

# Figure 3: p(treat) per scenario: steroids vs. control side by side in each condition
fig, ax = plt.subplots(figsize=(COL_W, 2.65), layout="constrained")
x = np.arange(len(CONDS))
w = 0.38
model_p = main.set_index("case").p_treat
for k, (dx, drug, color) in enumerate([(-w / 2 - 0.01, "steroids", STEROIDS), (w / 2 + 0.01, "control", CONTROL)]):
    d = per_case[per_case.drug == drug].set_index(["urgent", "reversible"]).loc[CONDS]
    ax.bar(x + dx, d.rate, w, color=color, label=drug)
    ax.errorbar(x + dx, d.rate, yerr=[d.rate - d.lo, d.hi - d.rate], fmt="none", **ERR)
    ax.scatter(x + dx, model_p.loc[d.case], marker="D", s=16, color=MODEL, edgecolor="white",
               lw=0.7, zorder=5, label=r"model (prespecified $V(o)$)" if k == 0 else None)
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
    sig_bracket(ax, xi - w - 0.01, xi + w + 0.01, 1.32, p)
# Between-condition brackets (both drugs pooled): per participant, the treat
# rate in each condition (mean of its steroid and control case), compared with
# a Wilcoxon signed-rank test on the paired differences.
cond_rate = data.groupby(["participant", "urgent", "reversible"]).treat.mean().unstack(["urgent", "reversible"])
condition_rows = []
for (ca, cb), y, factor in [(((False, True), (False, False)), 1.06, "reversibility | nonurgent"),
                            (((False, True), (True, True)), 1.18, "urgency | reversible")]:
    diff = cond_rate[ca] - cond_rate[cb]
    p = stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
    ia, ib = CONDS.index(ca), CONDS.index(cb)
    sig_bracket(ax, x[ia], x[ib], y, p, tick=0.025)
    condition_rows.append(dict(factor=factor, level0=COND_LABELS[ib].replace("\n", " "),
                               level1=COND_LABELS[ia].replace("\n", " "),
                               p_treat_level0=cond_rate[cb].mean(), p_treat_level1=cond_rate[ca].mean(),
                               mean_diff=diff.mean(), n_participants=len(diff),
                               test="Wilcoxon signed-rank", p_value=p))
ax.set_xticks(x, COND_LABELS)
ax.set_ylim(0, 1.43)
ax.set_yticks(np.linspace(0, 1, 6))
ax.set_ylabel("p(treat)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3,
          handlelength=1.2, columnspacing=1.2, handletextpad=0.4)
save(fig, "fig3_choices", synthetic)

# Figure 7: diagnosis ratings, grouped by the outcome participants saw. Horizontal so
# the group labels fit a single column.
DIAG_GROUPS = [  # (label, selector, color)
    ("steroids → improved", (data.drug == "steroids") & (data.treat == 1) & (data.outcome_seen == "improve"), STEROIDS),
    ("steroids → worsened", (data.drug == "steroids") & (data.treat == 1) & (data.outcome_seen != "improve"), STEROIDS),
    ("control → improved", (data.drug == "control") & (data.treat == 1) & (data.outcome_seen == "improve"), CONTROL),
    ("control → worsened", (data.drug == "control") & (data.treat == 1) & (data.outcome_seen != "improve"), CONTROL),
    ("no treatment → organ failure", (data.treat == 0) & (data.outcome_seen == "organ_failure"), NEUTRAL),
    ("no treatment → same", (data.treat == 0) & (data.outcome_seen == "same"), NEUTRAL),
]
fig, ax = plt.subplots(figsize=(COL_W, 2.9), layout="constrained")
labels = []
for i, (label, sel, color) in enumerate(DIAG_GROUPS):
    d = data[sel]
    labels.append(f"{label}\n(n = {len(d)})")
    if d.empty:
        continue
    jitter = rng.uniform(-0.17, 0.17, len(d))
    ax.scatter(d.diagnosis + rng.uniform(-0.12, 0.12, len(d)), i + jitter, s=5,
               color=color, alpha=0.55, lw=0, zorder=2,
               label="participant ratings" if i == 0 else None)
    lo, hi = boot_ci(d.diagnosis) if len(d) > 1 else (d.diagnosis.mean(),) * 2
    ax.errorbar(d.diagnosis.mean(), i + 0.3, xerr=[[d.diagnosis.mean() - lo], [hi - d.diagnosis.mean()]],
                fmt="o", color=INK, ms=3, zorder=3, elinewidth=0.7, capsize=2, capthick=0.7,
                label="mean ± 95% CI" if i == 0 else None)
    ax.plot([d.model_rating.mean()] * 2, [i - 0.27, i + 0.27], color=MODEL, lw=1.8, zorder=4,
            label="Bayesian observer" if i == 0 else None)
ax.set_yticks(range(len(DIAG_GROUPS)), labels, fontsize=6.5)
ax.invert_yaxis()
ax.set_xlim(0.5, 7.5)
ax.set_xticks(range(1, 8), ["1\nautoimmune", "2", "3", "4\nequally likely", "5", "6", "7\ninfection"])
ax.set_xlabel("diagnosis rating")
fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="outside lower center", ncol=3,
           handlelength=1.0, columnspacing=0.9, handletextpad=0.35, fontsize=6.3)
save(fig, "fig7_diagnosis", synthetic)

# Main effects on p(treat), per-participant marginal rates (reported in human_stats.csv).
FACTORS = [("urgency", "urgent", ["nonurgent", "urgent"]),
           ("reversibility", "reversible", ["irreversible", "reversible"]),
           ("drug", "is_steroids", ["control", "steroids"])]
data["is_steroids"] = data.drug == "steroids"
stat_rows = []
for name, col, levels in FACTORS:
    rates = data.groupby(["participant", col]).treat.mean().unstack().reindex(columns=[False, True])
    diff = rates[True] - rates[False]
    p = stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
    stat_rows.append(dict(factor=name, level0=levels[0], level1=levels[1],
                          p_treat_level0=rates[False].mean(), p_treat_level1=rates[True].mean(),
                          mean_diff=diff.mean(), n_participants=len(diff),
                          test="Wilcoxon signed-rank", p_value=p))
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
pd.DataFrame(stat_rows + mcnemar_rows + interaction_rows + condition_rows[1:]).to_csv(RESULTS / "human_stats.csv", index=False)

# ---------------------------------------------------------------------------
# Figures 4–6: model vs. humans (treatment choices)
# ---------------------------------------------------------------------------
V_HAND, V_FIT = r"prespecified $V(o)$", r"fitted $V(o)$"

# Figure 5: human vs. held-out model p(treat) for all four combinations of
# β (fitted / 0) × V(o) (fitted / prespecified). Each case is predicted by the
# model refit to the other 7 cases (leave-one-case-out); β = 0 with
# prespecified V(o) has no free parameters, so its held-out predictions are
# just its predictions. Points: the combination with the highest held-out r.
cv = pd.read_csv(RESULTS / "cv_leave_one_case_out.csv").rename(columns={"case_id": "case"})
hand_b0 = sweep[(sweep.model == MAIN) & (sweep.beta == 0)][["case", "p_treat"]]
m = (cv.merge(per_case[["case", "rate", "drug", "urgent", "reversible"]], on="case")
       .merge(hand_b0.rename(columns={"p_treat": "p_hand_beta0"}), on="case"))
COMBOS = {"p_fitted_values": rf"fitted $\beta$, {V_FIT}",
          "p_beta0":         rf"$\beta = 0$, {V_FIT}",
          "p_hand_set":      rf"fitted $\beta$, {V_HAND}",
          "p_hand_beta0":    rf"$\beta = 0$, {V_HAND}"}
r_cv = {k: np.corrcoef(m[k], m.rate)[0, 1] for k in COMBOS}
best_key = max(r_cv, key=r_cv.get)
fig, ax = plt.subplots(figsize=(COL_W, 3.15), layout="constrained")
for drug, marker, color in [("steroids", "o", STEROIDS), ("control", "s", CONTROL)]:
    d = m[m.drug == drug]
    ax.scatter(d[best_key], d.rate, marker=marker, s=24, color=color, edgecolor="white",
               lw=0.8, label=drug, zorder=2)
# Condition code beside each point (U/NU = urgent/nonurgent, R/IR =
# reversible/irreversible); drug is shown by color and marker. Offsets in
# points avoid overlaps.
CASE_OFFSET = {3: (-5, 0), 5: (-5, 0), 8: (-5, 0)}   # left of the point, off the diagonal
for _, r in m.iterrows():
    dx, dy = CASE_OFFSET.get(r.case, (5, 0))
    code = ("U" if r.urgent else "NU") + "·" + ("R" if r.reversible else "IR")
    ax.annotate(code, (r[best_key], r.rate), xytext=(dx, dy), textcoords="offset points",
                fontsize=6.5, color=MUTED, ha="center" if dx == 0 else ("left" if dx > 0 else "right"),
                va="bottom" if dy > 0 else ("top" if dy < 0 else "center"))
identity_axes(ax, 0, 1.02)
ax.lines[-1].set_linewidth(0.7)
for k, (key, lab) in enumerate(COMBOS.items()):
    ax.text(0.97, 0.04 + 0.065 * (len(COMBOS) - 1 - k), f"{lab}:  r = {r_cv[key]:.2f}",
            transform=ax.transAxes, ha="right", fontsize=6.5,
            color=INK if key == best_key else MUTED, fontweight="bold" if key == best_key else "normal")
ax.text(0.97, 0.04 + 0.065 * len(COMBOS), "held-out r", transform=ax.transAxes, ha="right",
        fontsize=6.5, color=INK, fontweight="bold")
ax.set_xlabel(f"model p(treat), held out ({COMBOS[best_key]})")
ax.set_ylabel("human p(treat)")
leg = ax.legend(frameon=False, loc="upper left", handletextpad=0.3)
ax.text(0.03, 0.83, "U/NU = urgent/nonurgent\nR/IR = reversible/irreversible", transform=ax.transAxes,
        fontsize=6.5, color=MUTED, va="top", ha="left", linespacing=1.4)
save(fig, "fig5_fit", synthetic)

# Figure 4: log-likelihood of the choices as a function of β, outcome values held
# at their fitted (or prespecified) values
y = data.treat.to_numpy()
def sweep_curve(model):
    rows = []
    for b, g in sweep[sweep.model == model].groupby("beta"):
        p_resp = g.set_index("case").p_treat.loc[data.case].to_numpy()
        rows.append(dict(beta=b, loglik=np.sum(np.where(y == 1, np.log(p_resp), np.log(1 - p_resp)))))
    return pd.DataFrame(rows)
curve, curve_fit = sweep_curve(MAIN), sweep_curve(FIT)
best = curve.loc[curve.loglik.idxmax()]
fig, ax = plt.subplots(figsize=(COL_W, 2.2), layout="constrained")
ax.axvspan(curve.beta.min(), 0, color="#efefef", zorder=0, lw=0)
ax.plot(curve_fit.beta, curve_fit.loglik, color=NEUTRAL, lw=1.0, label=V_FIT)
ax.plot(curve.beta, curve.loglik, color=MODEL, lw=1.5, label=V_HAND)
ax.axvline(beta_main, color=INK, lw=0.7, ls="--")
ax.plot(best.beta, best.loglik, "o", color=INK, ms=3.5)
lo, hi = ax.get_ylim()
ax.text(curve.beta.min() + 0.8, lo + 0.03 * (hi - lo), "β < 0:\naverse to treat-as-test action",
        fontsize=6.5, color=MUTED, va="bottom")
# 95% profile-likelihood CIs for β (horizontal bars through each peak).
# Prespecified V(o): β is the only free parameter, so the curve is its own
# profile; the CI is every β within χ²₁(0.95)/2 = 1.92 of the maximum.
# Fitted V(o): the gray curve holds the values fixed, so use the joint profile
# (values re-optimized at each β) from fit.jl.
inside = curve.beta[curve.loglik >= best.loglik - stats.chi2.ppf(0.95, 1) / 2]
ci_main = (inside.min(), inside.max())
ci_fit = pd.read_csv(RESULTS / "parameter_ci.csv").set_index("parameter").loc["beta", ["ci_low", "ci_high"]]
def fmt_ci(b, ci):
    # CI shown as the bar only; the interval values are in the caption/text.
    return rf"fitted $\beta$ = {b:g}".replace("-", "−")
ax.errorbar(best.beta, best.loglik, xerr=[[best.beta - ci_main[0]], [ci_main[1] - best.beta]],
            fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, capthick=0.8, zorder=4)
ax.annotate(fmt_ci(beta_main, ci_main), (best.beta, best.loglik),
            xytext=(best.beta + 2.5, lo + 0.45 * (hi - lo)), fontsize=6.5, color=INK, va="top",
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
# Fitted β under the fitted V(o) (peak of the gray curve).
best_fit = curve_fit.loc[curve_fit.loglik.idxmax()]
ax.errorbar(best_fit.beta, best_fit.loglik, xerr=[[best_fit.beta - ci_fit.ci_low], [ci_fit.ci_high - best_fit.beta]],
            fmt="none", ecolor=NEUTRAL, elinewidth=0.8, capsize=2, capthick=0.8, zorder=3)
ax.plot(best_fit.beta, best_fit.loglik, "o", color=NEUTRAL, ms=3.5, zorder=3)
ax.annotate(fmt_ci(best_fit.beta, (ci_fit.ci_low, ci_fit.ci_high)), (best_fit.beta, best_fit.loglik),
            xytext=(-13, best_fit.loglik + 0.02 * (hi - lo)), ha="right", va="center",
            fontsize=6.5, color=MUTED, arrowprops=dict(arrowstyle="-", color=NEUTRAL, lw=0.6))
ax.set_ylim(lo, hi + 0.1 * (hi - lo))   # headroom for the fitted-V(o) label
ax.set_xlabel("β (weight on information gain)")
ax.set_ylabel("log-likelihood of choices")
ax.legend(frameon=False, loc="upper right", handlelength=1.5)
save(fig, "fig4_beta", synthetic)

# Figure 6: ablations of the fitted-V(o) model (β and V(o) fitted): ΔBIC of each
# ablation relative to it. Each ablation refits β and the outcome values (fit.jl),
# so every model gets the same freedom. Positive = the ablation fits worse, so
# the removed component helps explain the choices.
# Thematic order: case features (urgency, reversibility), beliefs about the
# disease (prior), then the value of information (β).
ABLATIONS = {"fitted_values_ignore_urgency": "ignore urgency",
             "fitted_values_ignore_reversibility": "ignore reversibility",
             "fitted_values_prior_infection": "P(infection) = 0.7",
             "fitted_values_prior_autoimmune": "P(autoimmune) = 0.7",
             "fitted_values_beta0": r"$\beta = 0$"}
cmp_ = fits[fits.level == "pooled"].set_index("model")
dbic = (cmp_.bic.loc[list(ABLATIONS)] - cmp_.bic.loc[FIT])
fig, ax = plt.subplots(figsize=(COL_W, 2.1), layout="constrained")
yy = np.arange(len(dbic))
ax.barh(yy, dbic.values, 0.6, color=MODEL)
ax.axvline(0, color=INK, lw=0.7)
pad = 0.02 * (dbic.max() - min(dbic.min(), 0))
for yi, v in zip(yy, dbic.values):
    ax.text(v + (pad if v >= 0 else -pad), yi, f"{v:+.1f}".replace("-", "−"), va="center",
            ha="left" if v >= 0 else "right", fontsize=6.5, color=INK)
ax.set_yticks(yy, [ABLATIONS[k] for k in dbic.index])
ax.invert_yaxis()
lo = min(dbic.min(), 0)
ax.set_xlim(lo - 0.2 * (dbic.max() - lo), dbic.max() * 1.22)
ax.set_xlabel(rf"ΔBIC vs. fitted $\beta$, {V_FIT}" + "\n(positive = ablation fits worse)")
save(fig, "fig6_comparison", synthetic)

# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
print("\nHuman effects on p(treat)")
print(pd.DataFrame(stat_rows + mcnemar_rows + interaction_rows + condition_rows[1:]).round(3).to_string(index=False))

table = (fits[fits.level == "pooled"][["model", "beta", "loglik", "n_obs", "aic", "bic"]]
         .sort_values("aic").reset_index(drop=True))
table["delta_aic"] = table.aic - table.aic.min()
table["delta_bic"] = table.bic - table.bic.min()
table.to_csv(RESULTS / "model_comparison.csv", index=False)
print("\nModel comparison (pooled fits; lower AIC/BIC is better)")
if synthetic:
    print("*** SYNTHETIC DATA: pipeline test only ***")
print(table.round(2).to_string(index=False))
