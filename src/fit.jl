# fit.jl — fit β for each model variant by grid search and write results/.
#
#     julia --project src/fit.jl                     # uses DATA_FILE below
#     julia --project src/fit.jl path/to/long.csv    # or an explicit file
#
# Writes results/fitted_beta.csv and results/predictions.csv.

include("model.jl")
using CSV, DataFrames

const ROOT = dirname(@__DIR__)

# TODO: check these against the actual output of src/reshape_long.py.
# The long-format file has one row per participant × case.
const DATA_FILE = joinpath(ROOT, "data", "processed", "long.csv")
const COL = (participant = :participant_id,   # participant identifier
             case        = :case_id,          # 1–8, matches data/cases.csv `id`
             treat       = :treat)            # 1 = treated, 0 = did not treat

const BETA_GRID = 0:0.25:30

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

cases_df = CSV.read(joinpath(ROOT, "data", "cases.csv"), DataFrame)
const CASES = [(id = r.id, drug = Symbol(r.drug), urgent = r.urgent, reversible = r.reversible,
                outcome_T = Symbol(r.outcome_T), outcome_N = Symbol(r.outcome_N))
               for r in eachrow(cases_df)]

data_file = isempty(ARGS) ? DATA_FILE : ARGS[1]
println("Reading choices from ", data_file)
data = CSV.read(data_file, DataFrame)
data = dropmissing(data, [COL.participant, COL.case, COL.treat])
participant = string.(data[!, COL.participant])
case_idx    = [findfirst(c -> c.id == id, CASES) for id in data[!, COL.case]]
treated     = Bool.(data[!, COL.treat])

# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

# Log-likelihood of a set of observations (rows of `data`) at every β on the
# grid. p(treat) depends only on (case, β), so we precompute it as an
# 8 × length(BETA_GRID) table and look it up per observation.
function loglik_grid(P, rows)
    return [sum(treated[i] ? log(P[case_idx[i], j]) : log(1 - P[case_idx[i], j]) for i in rows)
            for j in eachindex(BETA_GRID)]
end

# Best β on the grid, plus model-comparison stats (one free parameter, β).
function best_fit(P, rows)
    ll = loglik_grid(P, rows)
    j = argmax(ll)
    n = length(rows)
    k = 1
    return (beta = BETA_GRID[j], loglik = ll[j], n_obs = n,
            aic = 2k - 2ll[j], bic = k * log(n) - 2ll[j])
end

fits = DataFrame()
preds = DataFrame()
for name in sort(collect(keys(VARIANTS)))
    cfg = VARIANTS[name]
    P = [p_treat(cfg, c, b) for c in CASES, b in BETA_GRID]

    pooled = best_fit(P, eachindex(treated))
    push!(fits, (model = String(name), level = "pooled", participant_id = "", pooled...))
    println(rpad(name, 22), " β = ", pooled.beta, "   loglik = ", round(pooled.loglik, digits=2))

    for pid in unique(participant)
        f = best_fit(P, findall(==(pid), participant))
        push!(fits, (model = String(name), level = "participant", participant_id = pid, f...))
    end

    for c in CASES
        push!(preds, (model = String(name), predict(cfg, c, pooled.beta)...))
    end
end

mkpath(joinpath(ROOT, "results"))
CSV.write(joinpath(ROOT, "results", "fitted_beta.csv"), fits)
CSV.write(joinpath(ROOT, "results", "predictions.csv"), preds)
println("Wrote results/fitted_beta.csv and results/predictions.csv")
