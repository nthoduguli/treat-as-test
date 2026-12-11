# fit.jl — fit β for each model variant by grid search and write results/.
#
#     julia --project src/fit.jl                     # uses DATA_FILE below
#     julia --project src/fit.jl path/to/long.csv    # or an explicit file
#
# Writes results/fitted_beta.csv and results/predictions.csv.

include("model.jl")
using CSV, DataFrames

const ROOT = dirname(@__DIR__)

# Long-format data written by src/reshape_long.py: one row per participant × case.
const DATA_FILE = joinpath(ROOT, "data", "processed", "long.csv")
const COL = (participant = :participant_id,   # anonymous participant id (P01, P02, …)
             case        = :case,             # 1–8, matches data/cases.csv `id`
             treat       = :treated)          # true = treated, false = did not treat

# β may be negative (information aversion). It is identified by the steroid vs.
# control contrast: control cases have zero information gain, so their
# likelihood does not depend on β.
const BETA_GRID = -30:0.25:30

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

# ---------------------------------------------------------------------------
# Fitting the outcome values (full model)
# ---------------------------------------------------------------------------
# The hand-set OUTCOME_VALUEs are replaced by values fitted jointly with β.
# V(improve) = +4 and V(same) = 0 stay fixed as reference points (τ is fixed,
# so they set the scale); the three costs are fitted by grid search.
#
# Speed-up: E[V | a] is linear in the values, E[V | a] = Σ_o q_a(o) V(o) with
# q_a(o) = Σ_d P(d) P(o | a, d), and information gain does not depend on the
# values. So per case we precompute Δq = q_treat − q_no_treat and
# ΔIG = IG(treat) − IG(no_treat); then U(treat) − U(no_treat) = Δq·V + β ΔIG.
using LogExpFunctions: log1pexp

# Full recovery may exceed "same" (the patient ends up cured) but not "improve".
const VALUE_GRID = Dict(:full_recovery    => -20.0:1.0:4.0,
                        :partial_recovery => -30.0:1.0:0.0,
                        :organ_failure    => -30.0:1.0:0.0)

full_cfg = VARIANTS[:full]
q(a, c) = sum(full_cfg.prior[i] .* outcome_probs(full_cfg, a, c.drug, c.urgent, c.reversible, d)
              for (i, d) in enumerate(DISEASES))
Δq  = [q(:treat, c)[k] - q(:no_treat, c)[k] for c in CASES, k in eachindex(OUTCOMES)]
ΔIG = [info_gain(full_cfg, :treat, c.drug, c.urgent, c.reversible) -
       info_gain(full_cfg, :no_treat, c.drug, c.urgent, c.reversible) for c in CASES]
n_case = [count(==(j), case_idx) for j in eachindex(CASES)]
k_case = [count(i -> case_idx[i] == j && treated[i], eachindex(treated)) for j in eachindex(CASES)]

best = (loglik = -Inf, values = OUTCOME_VALUE, beta = 0.0)
for vf in VALUE_GRID[:full_recovery], vp in VALUE_GRID[:partial_recovery], vo in VALUE_GRID[:organ_failure]
    V = [OUTCOME_VALUE[:improve], OUTCOME_VALUE[:same], vf, vp, vo]   # order of OUTCOMES
    ΔEV = Δq * V
    for b in BETA_GRID
        ll = 0.0
        for j in eachindex(CASES)
            x = TAU * (ΔEV[j] + b * ΔIG[j])   # log-odds of treating
            ll -= k_case[j] * log1pexp(-x) + (n_case[j] - k_case[j]) * log1pexp(x)
        end
        if ll > best.loglik
            global best = (loglik = ll, beta = b,
                           values = Dict(zip(OUTCOMES, V)))
        end
    end
end
fitted_cfg = ModelConfig(values = best.values)
# Check the fast computation against the model itself.
@assert all(isapprox(p_treat(fitted_cfg, c, best.beta),
                     1 / (1 + exp(-TAU * (Δq[j, :]' * [best.values[o] for o in OUTCOMES] + best.beta * ΔIG[j]))))
            for (j, c) in enumerate(CASES))

k, n = 4, length(treated)   # β + three outcome values
push!(fits, (model = "fitted_values", level = "pooled", participant_id = "", beta = best.beta,
             loglik = best.loglik, n_obs = n, aic = 2k - 2best.loglik, bic = k * log(n) - 2best.loglik))
for c in CASES
    push!(preds, (model = "fitted_values", predict(fitted_cfg, c, best.beta)...))
end
values_df = DataFrame(outcome = String.(OUTCOMES),
                      hand_set = [OUTCOME_VALUE[o] for o in OUTCOMES],
                      fitted = [best.values[o] for o in OUTCOMES],
                      fixed = [o in (:improve, :same) for o in OUTCOMES])
println(rpad("fitted_values", 22), " β = ", best.beta, "   loglik = ", round(best.loglik, digits=2),
        "   values: ", join(["$(o) = $(best.values[o])" for o in OUTCOMES], ", "))
for (o, g) in VALUE_GRID
    best.values[o] in (first(g), last(g)) && println("  note: $(o) is at the edge of its grid")
end

# Model p(treat) for every case at every β on the grid, for plotting how
# model–human agreement depends on β.
sweep = DataFrame()
all_cfgs = merge(Dict(String(k) => v for (k, v) in VARIANTS), Dict("fitted_values" => fitted_cfg))
for name in sort(collect(keys(all_cfgs))), b in BETA_GRID, c in CASES
    push!(sweep, (model = name, beta = b, case_id = c.id, p_treat = p_treat(all_cfgs[name], c, b)))
end

mkpath(joinpath(ROOT, "results"))
CSV.write(joinpath(ROOT, "results", "fitted_beta.csv"), fits)
CSV.write(joinpath(ROOT, "results", "predictions.csv"), preds)
CSV.write(joinpath(ROOT, "results", "beta_sweep.csv"), sweep)
CSV.write(joinpath(ROOT, "results", "fitted_values.csv"), values_df)
println("Wrote results/fitted_beta.csv, predictions.csv, beta_sweep.csv, fitted_values.csv")
