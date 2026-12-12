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

# β ablation of the main model: hand-set values with β fixed at 0 (no free
# parameters, so k = 0).
let P = [p_treat(VARIANTS[:full], c, b) for c in CASES, b in BETA_GRID]
    j0 = findfirst(==(0), BETA_GRID)
    ll0 = loglik_grid(P, eachindex(treated))[j0]
    push!(fits, (model = "full_beta0", level = "pooled", participant_id = "", beta = 0.0,
                 loglik = ll0, n_obs = length(treated), aic = -2ll0, bic = -2ll0))
    for c in CASES
        push!(preds, (model = "full_beta0", predict(VARIANTS[:full], c, 0.0)...))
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

# Per-case Δq (8 × outcomes) and ΔIG (8) under a model config, using the
# agent's *believed* urgency/reversibility (where the ablations act, as in
# `utility`).
function case_terms(cfg)
    u(c) = believed_urgent(cfg, c.urgent)
    r(c) = believed_reversible(cfg, c.reversible)
    q(a, c) = sum(cfg.prior[i] .* outcome_probs(cfg, a, c.drug, u(c), r(c), d)
                  for (i, d) in enumerate(DISEASES))
    dq  = [q(:treat, c)[k] - q(:no_treat, c)[k] for c in CASES, k in eachindex(OUTCOMES)]
    dig = [info_gain(cfg, :treat, c.drug, u(c), r(c)) - info_gain(cfg, :no_treat, c.drug, u(c), r(c))
           for c in CASES]
    return dq, dig
end
full_cfg = VARIANTS[:full]
Δq, ΔIG = case_terms(full_cfg)
n_case = [count(==(j), case_idx) for j in eachindex(CASES)]
k_case = [count(i -> case_idx[i] == j && treated[i], eachindex(treated)) for j in eachindex(CASES)]

const VF, VP, VO = VALUE_GRID[:full_recovery], VALUE_GRID[:partial_recovery], VALUE_GRID[:organ_failure]
values_vec(vf, vp, vo) = [OUTCOME_VALUE[:improve], OUTCOME_VALUE[:same], vf, vp, vo]   # order of OUTCOMES

# Log-likelihood at every (V_full, V_partial, V_organ, β) on the grid, given
# per-case treat counts k out of n. Cases with n = 0 drop out (used for CV).
function value_grid_ll(k, n; Δq = Δq, ΔIG = ΔIG)
    LL = Array{Float64}(undef, length(VF), length(VP), length(VO), length(BETA_GRID))
    Threads.@threads for i1 in eachindex(VF)
        for i2 in eachindex(VP), i3 in eachindex(VO)
            ΔEV = Δq * values_vec(VF[i1], VP[i2], VO[i3])
            for (ib, b) in enumerate(BETA_GRID)
                ll = 0.0
                for j in eachindex(CASES)
                    n[j] == 0 && continue
                    x = TAU * (ΔEV[j] + b * ΔIG[j])   # log-odds of treating
                    ll -= k[j] * log1pexp(-x) + (n[j] - k[j]) * log1pexp(x)
                end
                LL[i1, i2, i3, ib] = ll
            end
        end
    end
    return LL
end

function grid_best(LL)
    I = argmax(LL)
    V = values_vec(VF[I[1]], VP[I[2]], VO[I[3]])
    return (loglik = LL[I], beta = BETA_GRID[I[4]], values = Dict(zip(OUTCOMES, V)))
end

LL = value_grid_ll(k_case, n_case)
best = grid_best(LL)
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

# Ablations with the outcome values refit: each ablation gets the same freedom
# as the fitted-values model (β + three values), so the comparison is fair.
# (The β = 0 ablation, "fitted_values_beta0", is added below.)
for name in (:ignore_urgency, :ignore_reversibility, :prior_infection, :prior_autoimmune)
    base = VARIANTS[name]
    dq, dig = case_terms(base)
    b = grid_best(value_grid_ll(k_case, n_case; Δq = dq, ΔIG = dig))
    cfg = ModelConfig(use_urgency = base.use_urgency, use_reversibility = base.use_reversibility,
                      prior = base.prior, values = b.values)
    @assert all(isapprox(p_treat(cfg, c, b.beta),
                         1 / (1 + exp(-TAU * (dq[j, :]' * [b.values[o] for o in OUTCOMES] + b.beta * dig[j]))))
                for (j, c) in enumerate(CASES))
    model = "fitted_values_$(name)"
    # An outcome the ablated agent never believes can happen (organ failure when
    # ignoring urgency, partial recovery when ignoring reversibility) does not
    # affect its choices, so its value is unidentified and not counted in k.
    unused = [o for (o, used) in ((:organ_failure, base.use_urgency),
                                  (:partial_recovery, base.use_reversibility)) if !used]
    ka = k - length(unused)
    push!(fits, (model = model, level = "pooled", participant_id = "", beta = b.beta,
                 loglik = b.loglik, n_obs = n, aic = 2ka - 2b.loglik, bic = ka * log(n) - 2b.loglik))
    for c in CASES
        push!(preds, (model = model, predict(cfg, c, b.beta)...))
    end
    values_df[!, "fitted_$(name)"] = [o in unused ? missing : b.values[o] for o in OUTCOMES]
    println(rpad(model, 36), " β = ", b.beta, "   loglik = ", round(b.loglik, digits = 2),
            "   values: ", join(["$(o) = $(o in unused ? "unused" : b.values[o])" for o in OUTCOMES[3:end]], ", "))
end

# ---------------------------------------------------------------------------
# Uncertainty in the fitted parameters: profile likelihood
# ---------------------------------------------------------------------------
# For each parameter, maximize the log-likelihood over the other three at each
# grid value. The 95% CI is where the profile is within χ²₁(0.95)/2 = 1.92 of
# the maximum. The likelihood-ratio test of β = 0 compares the best fit with β
# fixed at 0 (values still fitted) against the unrestricted fit.
using Distributions: Chisq, cdf
const CRIT = 3.841458820694124 / 2
profiles = DataFrame()
profile_ci = DataFrame()
for (param, dim, grid) in [("beta", 4, BETA_GRID), ("full_recovery", 1, VF),
                           ("partial_recovery", 2, VP), ("organ_failure", 3, VO)]
    prof = vec(maximum(LL; dims = setdiff(1:4, dim)))
    inside = grid[prof .>= best.loglik - CRIT]
    for (g, l) in zip(grid, prof)
        push!(profiles, (parameter = param, value = g, profile_loglik = l))
    end
    est = param == "beta" ? best.beta : best.values[Symbol(param)]
    push!(profile_ci, (parameter = param, estimate = est, ci_low = minimum(inside), ci_high = maximum(inside),
                       ci_at_grid_edge = minimum(inside) == first(grid) || maximum(inside) == last(grid)))
end
ib0 = findfirst(==(0), BETA_GRID)
ll_beta0 = maximum(LL[:, :, :, ib0])
lrt = 2 * (best.loglik - ll_beta0)
p_beta0 = 1 - cdf(Chisq(1), lrt)
println("\nProfile-likelihood 95% CIs (fitted_values):")
show(profile_ci; allrows = true); println()
println("LRT β = 0 vs. fitted β: χ²(1) = ", round(lrt, digits = 2), ", p = ", round(p_beta0, sigdigits = 3))
k3 = 3
push!(fits, (model = "fitted_values_beta0", level = "pooled", participant_id = "", beta = 0.0,
             loglik = ll_beta0, n_obs = n, aic = 2k3 - 2ll_beta0, bic = k3 * log(n) - 2ll_beta0))
# Predictions of the β = 0 model (outcome values refit with β fixed at 0).
b0 = grid_best(LL[:, :, :, ib0:ib0])
beta0_cfg = ModelConfig(values = b0.values)
for c in CASES
    push!(preds, (model = "fitted_values_beta0", predict(beta0_cfg, c, 0.0)...))
end
values_df.fitted_beta0 = [b0.values[o] for o in OUTCOMES]

# ---------------------------------------------------------------------------
# Leave-one-case-out cross-validation
# ---------------------------------------------------------------------------
# Refit on 7 cases, predict p(treat) for the held-out case, and score the
# held-out choices. Compares fitted values (β + 3 values) with hand-set values
# (β only). Ties on the training grid (a held-out case can leave a value
# unconstrained) are broken by argmax order; the held-out score reflects that.
P_hand = [p_treat(full_cfg, c, b) for c in CASES, b in BETA_GRID]
cv = DataFrame()
for j in eachindex(CASES)
    k_tr, n_tr = copy(k_case), copy(n_case)
    k_tr[j] = n_tr[j] = 0
    LL_tr = value_grid_ll(k_tr, n_tr)
    f = grid_best(LL_tr)
    x = TAU * (Δq[j, :]' * [f.values[o] for o in OUTCOMES] + f.beta * ΔIG[j])
    p_fit = 1 / (1 + exp(-x))
    f0 = grid_best(LL_tr[:, :, :, ib0:ib0])     # β fixed at 0, values refit
    p_b0 = 1 / (1 + exp(-TAU * (Δq[j, :]' * [f0.values[o] for o in OUTCOMES])))
    ll_h = [sum(k_tr[i] * log(P_hand[i, jb]) + (n_tr[i] - k_tr[i]) * log(1 - P_hand[i, jb])
                for i in eachindex(CASES)) for jb in eachindex(BETA_GRID)]
    jb = argmax(ll_h)
    p_hand = P_hand[j, jb]
    score(p) = k_case[j] * log(p) + (n_case[j] - k_case[j]) * log(1 - p)
    push!(cv, (case_id = CASES[j].id, human_rate = k_case[j] / n_case[j],
               p_fitted_values = p_fit, beta_fitted_values = f.beta,
               v_full = f.values[:full_recovery], v_partial = f.values[:partial_recovery],
               v_organ = f.values[:organ_failure],
               p_beta0 = p_b0, p_hand_set = p_hand, beta_hand_set = BETA_GRID[jb],
               heldout_ll_fitted_values = score(p_fit), heldout_ll_beta0 = score(p_b0),
               heldout_ll_hand_set = score(p_hand)))
end
println("\nLeave-one-case-out CV: held-out log-likelihood  fitted values = ",
        round(sum(cv.heldout_ll_fitted_values), digits = 2), ",  β = 0 = ",
        round(sum(cv.heldout_ll_beta0), digits = 2), ",  hand-set = ",
        round(sum(cv.heldout_ll_hand_set), digits = 2))

# ---------------------------------------------------------------------------
# Per-participant β with outcome values fixed at the pooled fit
# ---------------------------------------------------------------------------
P_fit = [p_treat(fitted_cfg, c, b) for c in CASES, b in BETA_GRID]
for pid in unique(participant)
    f = best_fit(P_fit, findall(==(pid), participant))
    push!(fits, (model = "fitted_values", level = "participant", participant_id = pid, f...))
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
CSV.write(joinpath(ROOT, "results", "profile_likelihood.csv"), profiles)
CSV.write(joinpath(ROOT, "results", "parameter_ci.csv"), profile_ci)
CSV.write(joinpath(ROOT, "results", "beta0_test.csv"),
          DataFrame(test = "LRT beta = 0 (values fitted)", loglik_full = best.loglik,
                    loglik_beta0 = ll_beta0, chi2 = lrt, df = 1, p_value = p_beta0))
CSV.write(joinpath(ROOT, "results", "cv_leave_one_case_out.csv"), cv)
println("Wrote results/fitted_beta.csv, predictions.csv, beta_sweep.csv, fitted_values.csv,")
println("      profile_likelihood.csv, parameter_ci.csv, beta0_test.csv, cv_leave_one_case_out.csv")
