# treat-as-test

MIT 9.660 (Computational Cognitive Science) final project on **treat-as-test** decisions. In these decisions, a treatment helps under one hypothesis (autoimmune disease) and harms under another (infection), so giving it is also a diagnostic probe. Participants in a Qualtrics survey saw 8 cases that cross three factors: urgency (urgent / nonurgent), reversibility (reversible / irreversible), and drug (steroids, which are diagnostic, vs. a 50/50 control drug, which is not). For each case they chose whether to treat, saw an outcome, and then rated the diagnosis (1 = autoimmune … 7 = infection) and their confidence (1–7). The confidence reports are not analyzed: confidence in a "both equally likely" diagnosis is ill-defined, as participants pointed out. The model's diagnosis, P(infection), is put on the same 1–7 scale as the diagnosis slider (`1 + 6·P(infection)`) and compared with participants' ratings directly.

We model them as a Bayesian observer written in [Gen.jl](https://www.gen.dev/):

- **Diagnosis.** The model computes the exact posterior over the disease by enumerating both diseases and conditioning on the observed outcome.
- **Decision.** Each action is scored as `U(a) = E[outcome value | a] + β · InfoGain(a)`, and `p(treat) = softmax(0.3 · U)`.

β, the weight on information, is fitted to the treat choices. The outcome values V(o) are either prespecified (model `full`) or fitted jointly with β (model `fitted_values`, with V(improve) = +4 and V(same) = 0 fixed). Four ablations are compared with each: one ignores urgency, one ignores reversibility, two use an unequal prior (0.7 on infection, or 0.7 on autoimmune disease), and one fixes β = 0. The fitted-V(o) ablations (`fitted_values_*`) refit β and the values; an outcome the ablated agent never expects (organ failure when ignoring urgency, partial recovery when ignoring reversibility) is unidentified and not counted as a parameter.

## Structure

```
README.md
Project.toml / Manifest.toml   # Julia deps (Gen, CSV, DataFrames, LogExpFunctions)
requirements.txt               # Python deps
survey/
  treat_as_test.qsf            # Qualtrics survey (import via Create project -> From file)
  diagrams/                    # diagram_practice.png, diagram_steroids.png, diagram_drug.png
data/
  cases.csv                    # the 8 scenarios: drug, urgency, reversibility, outcome if treated / not
  raw/                         # Qualtrics CSV export goes here (gitignored)
  processed/long.csv           # de-identified long format: one row per participant × case
src/
  model.jl                     # model definitions + ablation configs (+ sanity checks)
  fit.jl                       # fits β per model variant, writes results/
results/
  fitted_beta.csv              # pooled and per-participant β (grid −30…30), log-likelihood, AIC, BIC
  predictions.csv              # per model × case at the fitted β: p(treat), predicted diagnosis rating (1–7)
  beta_sweep.csv               # per model × case: p(treat) at every β on the grid
  fitted_values.csv            # prespecified (hand_set) vs. fitted outcome values, incl. each fitted-V(o) ablation
  parameter_ci.csv             # profile-likelihood 95% CIs for β and the fitted values
  profile_likelihood.csv       # the profile log-likelihood curves behind those CIs
  beta0_test.csv               # likelihood-ratio test of β = 0 (values fitted)
  cv_leave_one_case_out.csv    # held-out predictions: fitted β, V(o); β = 0, fitted V(o); hand-set V(o)
  model_comparison.csv         # AIC/BIC per model variant
  human_stats.csv              # effects on p(treat): main effects, steroid vs. control per condition,
                               #   reversibility within urgent / nonurgent and their difference
  figures/                     # .pdf (for LaTeX) + .png (preview), drawn at print size
    fig1_task                  # text width   task and setup (example case)
    fig2_model                 # text width   model diagram
    fig3_choices               # column width p(treat) per scenario, steroids vs. control, with model
    fig4_beta                  # column width log-likelihood as a function of β
    fig5_fit                   # column width human vs. held-out model p(treat); r for all four β × V(o) combinations
    fig6_comparison            # column width ΔBIC of each ablation vs. fitted β, fitted V(o)
    fig7_diagnosis             # column width diagnosis ratings vs. the Bayesian observer
```

## Figures in LaTeX

Figures are drawn at their final size for a two-column layout (text width 7.0 in,
column width 3.35 in) with 6.5–8 pt text, so include them at natural size rather
than scaling them:

```latex
\begin{figure*}[t] \centering \includegraphics{figures/fig2_model.pdf}
  \caption{...} \end{figure*}

\begin{figure}[t] \centering \includegraphics{figures/fig3_choices.pdf}
  \caption{...} \end{figure}
```

Each file is one numbered figure (no panel letters). To change the target
widths, edit `TEXT_W` and `COL_W` in `analysis.py`.

## How to run

```bash
julia --project -e 'using Pkg; Pkg.instantiate()'
pip install -r requirements.txt

julia --project src/model.jl     # optional: runs the sanity checks
python src/reshape_long.py       # newest CSV in data/raw/ -> data/processed/long.csv
julia --project src/fit.jl
python analysis.py
```

`reshape_long.py` keeps only finished responses and drops survey-preview (test) responses. It replaces the Qualtrics `ResponseId` with anonymous IDs (`P01`, `P02`, …) and adds each case's conditions and the outcome the participant saw (`outcome_seen`). If the export includes the randomized viewing order ("Export randomized viewing order" in Qualtrics), it also records each case's position.

`fit.jl` and `analysis.py` read `data/processed/long.csv` by default. You can also pass a path as the first argument. The columns they use (`participant_id`, `case`, `treated`, `diag_slider`) are named in one place at the top of each script.

## Data privacy

The raw Qualtrics data are **not committed**. Qualtrics exports can contain IP addresses and location (this survey was set to anonymize responses), and they always include response IDs, timestamps, and free-text feedback. Put the export in `data/raw/`, which is gitignored. Only the de-identified long-format data in `data/processed/` are committed.
