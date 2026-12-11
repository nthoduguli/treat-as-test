# treat-as-test

MIT 9.660 (Computational Cognitive Science) final project on **treat-as-test** decisions. In these decisions, a treatment helps under one hypothesis (autoimmune disease) and harms under another (infection), so giving it is also a diagnostic probe. Participants in a Qualtrics survey saw 8 cases that cross three factors: urgency (urgent / nonurgent), reversibility (reversible / irreversible), and drug (steroids, which are diagnostic, vs. a 50/50 control drug, which is not). For each case they chose whether to treat, saw an outcome, and then rated the diagnosis (1 = autoimmune … 7 = infection) and their confidence (1–7).

We model them as a Bayesian observer written in [Gen.jl](https://www.gen.dev/):

- **Diagnosis.** The model computes the exact posterior over the disease by enumerating both diseases and conditioning on the observed outcome.
- **Decision.** Each action is scored as `U(a) = E[outcome value | a] + β · InfoGain(a)`, and `p(treat) = softmax(0.3 · U)`.

β, the weight on information, is fitted to the treat choices. Three ablations are compared with the full model: one ignores urgency, one ignores reversibility, and one uses an unequal prior.

## Structure

```
README.md
Project.toml / Manifest.toml   # Julia deps (Gen, CSV, DataFrames, LogExpFunctions)
requirements.txt               # Python deps
survey/
  treat_as_test.qsf            # TODO: not yet added (source: treat_as_test_survey_v3_diagrams_dynamic.qsf)
  diagrams/                    # diagram_practice.png, diagram_steroids.png, diagram_drug.png
  SETUP.md                     # TODO: not yet added (Qualtrics setup notes)
data/
  cases.csv                    # the 8 scenarios, in the format model.jl expects
  case_conditions.csv          # TODO: not yet added (original condition table, for reference)
  raw/                         # Qualtrics export goes here (gitignored)
  processed/                   # de-identified long-format data
src/
  model.jl                     # model definitions + ablation configs (+ sanity checks)
  fit.jl                       # fits β per model variant, writes results/
  reshape_long.py              # TODO: not yet added (raw Qualtrics export -> data/processed/)
analysis.py                    # stats and figures from results/ + data/processed/
results/
  predictions.csv              # per model × case: p(treat), predicted ratings and confidence
  fitted_beta.csv              # pooled and per-participant β, log-likelihood, AIC, BIC
  model_comparison.csv
  figures/
```

## How to run

```bash
julia --project -e 'using Pkg; Pkg.instantiate()'
pip install -r requirements.txt

julia --project src/model.jl     # optional: runs the sanity checks
python src/reshape_long.py       # raw Qualtrics export -> data/processed/
julia --project src/fit.jl
python analysis.py
```

`fit.jl` and `analysis.py` read `data/processed/long.csv` by default. You can also pass a path as the first argument. The expected column names (`participant_id`, `case_id`, `treat`, `diagnosis`, `confidence`) are set in one place at the top of each script.

> **TODO:** Check `DATA_FILE` and `COL` at the top of `src/fit.jl` and `analysis.py` against the actual output of `reshape_long.py`. That script was not available when this repo was set up.

## Data privacy

The raw Qualtrics data are **not committed** because they contain IP addresses and location. Put the export in `data/raw/` (gitignored). Only the de-identified long-format data in `data/processed/` belong in the repo.
