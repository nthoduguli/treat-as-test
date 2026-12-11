# model.jl — Bayesian observer for treat-as-test decisions.
#
# Model definitions only (no file I/O, no fitting). `include` this file from
# fit.jl, or run it directly to execute the sanity checks at the bottom:
#     julia --project src/model.jl
#
# Julia notes for non-Julia readers:
#   - `:improve` is a Symbol, i.e. a lightweight named constant (like an enum).
#   - `.*`, `.-`, `.==` are elementwise ("broadcast") versions of operators.
#   - `cond && return x` means "if cond, return x".

using Gen
using LogExpFunctions: softmax, logsumexp

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Softmax inverse temperature for the treat / no-treat choice (fixed, not fitted).
const TAU = 0.3

const DISEASES = [:autoimmune, :infection]
const ACTIONS  = [:treat, :no_treat]
const OUTCOMES = [:improve, :same, :full_recovery, :partial_recovery, :organ_failure]

# Subjective value of each outcome. Only the relative magnitudes matter; they
# were set by hand based on people's willingness to treat with the control drug.
const OUTCOME_VALUE = Dict(
    :improve          =>   4.0,  # autoimmune, treated with steroids
    :same             =>   0.0,  # nonurgent, not treated
    :full_recovery    =>  -3.0,  # wrong treatment, reversible -> worsens, then recovers
    :partial_recovery => -12.0,  # wrong treatment, irreversible -> lasting damage
    :organ_failure    => -15.0)  # urgent, not treated

# Outcome values as a vector aligned with OUTCOMES (for dot products below).
const VALUE_VEC = [OUTCOME_VALUE[o] for o in OUTCOMES]

# ---------------------------------------------------------------------------
# Model variants (ablations)
# ---------------------------------------------------------------------------

# A ModelConfig says what the agent *believes* when it makes the decision.
# `use_urgency=false`:       agent treats every case as nonurgent when valuing no-treat.
# `use_reversibility=false`: agent treats every case as reversible when valuing a bad outcome.
# `prior`:                   [P(autoimmune), P(infection)] used everywhere.
# The diagnosis always conditions on the outcome actually shown, so the
# urgency/reversibility ablations affect only p(treat).
Base.@kwdef struct ModelConfig
    use_urgency::Bool = true
    use_reversibility::Bool = true
    prior::Vector{Float64} = [0.5, 0.5]
end

const VARIANTS = Dict(
    :full                 => ModelConfig(),
    :ignore_urgency       => ModelConfig(use_urgency=false),
    :ignore_reversibility => ModelConfig(use_reversibility=false),
    :unequal_prior        => ModelConfig(prior=[0.7, 0.3]))

# The case features the agent uses when it computes utilities (after ablation).
believed_urgent(cfg, urgent)         = cfg.use_urgency ? urgent : false
believed_reversible(cfg, reversible) = cfg.use_reversibility ? reversible : true

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Categorical distribution over a vector of labels (Symbols) instead of 1..K.
@dist labeled_cat(labels, probs) = labels[categorical(probs)]

# Probability 1 on outcome o, 0 elsewhere.
onehot(o) = Float64.(OUTCOMES .== o)

# Shannon entropy in nats, with 0 log 0 = 0.
entropy(p) = -sum(x -> x > 0 ? x * log(x) : 0.0, p)

# ---------------------------------------------------------------------------
# Generative model of the patient
# ---------------------------------------------------------------------------

# Distribution over OUTCOMES given the action, the case, and the TRUE disease.
# Outcomes are deterministic except for the control drug (50/50 regardless of
# disease). `cfg` is unused here and kept so every model function takes it.
function outcome_probs(cfg, action, drug, urgent, reversible, disease)
    # Reversibility decides how bad the wrong treatment is.
    bad = reversible ? :full_recovery : :partial_recovery
    # Not treating: urgency decides whether the patient deteriorates.
    action == :no_treat && return onehot(urgent ? :organ_failure : :same)
    # Control drug: 50/50 improve vs. bad, independent of the disease (non-diagnostic).
    drug == :control && return 0.5 .* onehot(:improve) .+ 0.5 .* onehot(bad)
    # Steroids: help autoimmune, harm infection (diagnostic).
    return disease == :autoimmune ? onehot(:improve) : onehot(bad)
end

# disease ~ prior;  outcome ~ outcome_probs(... disease)
@gen function patient(cfg, action::Symbol, drug::Symbol, urgent::Bool, reversible::Bool)
    disease ~ labeled_cat(DISEASES, cfg.prior)
    outcome ~ labeled_cat(OUTCOMES, outcome_probs(cfg, action, drug, urgent, reversible, disease))
    return outcome
end

# ---------------------------------------------------------------------------
# Diagnosis: exact posterior by enumeration
# ---------------------------------------------------------------------------

# For each disease, `generate` with both choices constrained returns the joint
# log p(disease, observed). Normalizing over diseases gives the posterior.
# An outcome impossible under a disease gets log weight -Inf, i.e. probability 0.
# Returns [P(autoimmune | obs), P(infection | obs)].
function diagnose(cfg, action, drug, urgent, reversible, observed)
    log_weights = [generate(patient, (cfg, action, drug, urgent, reversible),
                       choicemap((:disease, d), (:outcome, observed)))[2] for d in DISEASES]
    return exp.(log_weights .- logsumexp(log_weights))
end

# ---------------------------------------------------------------------------
# Decision: expected value + β · information gain, then softmax
# ---------------------------------------------------------------------------

# E[outcome value | action], averaged over the prior on the disease.
# `urgent` / `reversible` here are the agent's *believed* features.
expected_value(cfg, a, drug, urgent, reversible) =
    sum(cfg.prior[i] * sum(outcome_probs(cfg, a, drug, urgent, reversible, d) .* VALUE_VEC)
        for (i, d) in enumerate(DISEASES))

# Expected reduction in entropy about the disease from taking action a:
#   H(prior) - Σ_o p(o | a) H(disease | a, o)
function info_gain(cfg, a, drug, urgent, reversible)
    # Marginal outcome distribution p(o | a) = Σ_d p(d) p(o | a, d)
    p_out = sum(cfg.prior[i] .* outcome_probs(cfg, a, drug, urgent, reversible, d)
                for (i, d) in enumerate(DISEASES))
    post_H = sum(p_out[k] * entropy(diagnose(cfg, a, drug, urgent, reversible, o))
                 for (k, o) in enumerate(OUTCOMES) if p_out[k] > 0)
    return entropy(cfg.prior) - post_H
end

# U(a) = E[value | a] + β · InfoGain(a), computed under the agent's believed
# urgency/reversibility (this is where the ablations act).
function utility(cfg, a, drug, urgent, reversible, beta)
    u = believed_urgent(cfg, urgent)
    r = believed_reversible(cfg, reversible)
    return expected_value(cfg, a, drug, u, r) + beta * info_gain(cfg, a, drug, u, r)
end

# p(treat) = softmax(TAU · [U(treat), U(no_treat)])[1]
function p_treat(cfg, c, beta)
    U = [utility(cfg, a, c.drug, c.urgent, c.reversible, beta) for a in ACTIONS]
    return softmax(TAU .* U)[1]
end

# The choice as a Gen generative function (not used by fitting, but documents
# the decision model in the same language as `patient`).
@gen function decide(cfg, c, beta::Float64)
    action ~ labeled_cat(ACTIONS, [p_treat(cfg, c, beta), 1 - p_treat(cfg, c, beta)])
    return action
end

# Diagnosis: the survey slider is anchored to probabilities (1 = "extremely likely
# autoimmune", 4 = "both equally likely", 7 = "extremely likely infection"), so
# P(infection) maps onto it linearly.
rating(post) = 1 + 6 * post[2]

# Certainty about the disease, from 0 (50/50) to 1 (certain). The survey's
# confidence slider only has "not confident at all" … "extremely confident"
# anchors, so nothing pins down where a 50/50 belief falls on it (participants
# who rated "equally likely" used the whole 1–7 range). The mapping from
# certainty onto the 1–7 confidence scale is therefore fitted in analysis.py.
certainty(post) = 1 - entropy(post) / log(2)

# Model predictions for one case `c` (a NamedTuple with drug, urgent,
# reversible, outcome_T, outcome_N). Diagnosis uses the TRUE case features and
# the outcome actually shown after treating (T) or not treating (N).
function predict(cfg, c, beta)
    post_T = diagnose(cfg, :treat,    c.drug, c.urgent, c.reversible, c.outcome_T)
    post_N = diagnose(cfg, :no_treat, c.drug, c.urgent, c.reversible, c.outcome_N)
    return (case_id = c.id, beta = beta, p_treat = p_treat(cfg, c, beta),
            rating_T = rating(post_T), rating_N = rating(post_N),
            cert_T = certainty(post_T), cert_N = certainty(post_N))
end

# ---------------------------------------------------------------------------
# Sanity checks (run only when this file is executed directly)
# ---------------------------------------------------------------------------

if abspath(PROGRAM_FILE) == @__FILE__
    full = VARIANTS[:full]
    for u in (true, false), r in (true, false)
        bad = r ? :full_recovery : :partial_recovery
        # Steroids are diagnostic: getting worse => infection, improving => autoimmune.
        @assert diagnose(full, :treat, :steroids, u, r, bad) ≈ [0.0, 1.0]
        @assert diagnose(full, :treat, :steroids, u, r, :improve) ≈ [1.0, 0.0]
        for (name, cfg) in VARIANTS
            # Control drug and no-treat outcomes carry no information: posterior = prior.
            for o in (:improve, bad)
                @assert diagnose(cfg, :treat, :control, u, r, o) ≈ cfg.prior
            end
            @assert diagnose(cfg, :no_treat, :steroids, u, r, u ? :organ_failure : :same) ≈ cfg.prior
            @assert diagnose(cfg, :no_treat, :control,  u, r, u ? :organ_failure : :same) ≈ cfg.prior
            # With β > 0, each steroid case beats its matched control case.
            for beta in (0.5, 5.0, 30.0)
                s = (drug=:steroids, urgent=u, reversible=r)
                k = (drug=:control,  urgent=u, reversible=r)
                @assert p_treat(cfg, s, beta) > p_treat(cfg, k, beta) "$name u=$u r=$r β=$beta"
            end
        end
    end
    println("All sanity checks passed.")
end
