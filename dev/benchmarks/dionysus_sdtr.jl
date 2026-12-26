# Earth–Dionysus transfer of Bernardini, Baresi & Armellin (2024), §4.2: state-dependent vs uniform
# trust region with SCvx (issue #19). Not a CI test. Setup and configurations are shared with
# `examples/dionysus/ex_scvx_dionysus_state_dependent_tr.jl` (`examples/dionysus/dionysus_sdtr_setup.jl`).
# Run from the repository root with the examples environment (AstrodynamicsCore, Clarabel):
#
#     julia -t auto --project=examples dev/benchmarks/dionysus_sdtr.jl [runs] [sweep]
#
# With no argument both parts run.
# - `runs`: every configuration at N = 100 and 200, once with the paper's step-size stopping rule
#   (max|Δx| ≤ 1e-3, maxiter = 30) and once without it (SCPLib's optimality test, tol_opt = 1e-6,
#   maxiter = 200), to tell a step-rule stop from a stationary point.
# - `sweep`: Fig. 14 of the paper, N ∈ {50, 100, 200} × Δ0 ∈ {0.1, 0.5, 1} for the paper's
#   formulation (no control trust region), state-dependent vs uniform. "Success" = stopped by the
#   step rule within 30 iterations with χ ≤ tol_feas (status `:Optimal`, `converged_by = :step`).
#   Each case is rerun without the step rule (maxiter = 200) to see whether it becomes stationary.
#
# Times are `info[:cpu_times][:time_total]` after a warm-up solve of each configuration.

using Clarabel, JuMP, LinearAlgebra, OrdinaryDiffEq, Printf
import AstrodynamicsCore: Planet, eph, kep2rv, ma2ta, mee2rv, rv2mee
include(joinpath(@__DIR__, "../../src/SCPLib.jl"))
include(joinpath(@__DIR__, "../../examples/dionysus/dionysus_sdtr_setup.jl"))

parts = isempty(ARGS) ? ["runs", "sweep"] : ARGS
println("Threads: ", Threads.nthreads())

"""Size of the trust region at the end of a run: δ_s (state-dependent) or Δ (uniform)"""
final_tr(r) = isnothing(r.sol) ? NaN : (haskey(r.sol.info, :δ_s) ? r.sol.info[:δ_s][end] : r.sol.info[:Δ][end][1, 1])

function print_pairs(pairs)
    @printf("%-14s %4s %5s | %-9s %4s %9s | %-15s %-9s %4s %9s %9s %7s\n", "run", "N", "Δ0",
            "step rule", "it", "m_f (kg)", "no step rule", "conv. by", "it", "m_f (kg)", "final TR", "time")
    for (a, b) in pairs
        @printf("%-14s %4d %5.2f | %-9s %4s %9.2f | %-15s %-9s %4s %9.2f %9.2e %7.1f\n", a.name, a.N, a.Δ0,
                a.status == :Optimal ? coalesce(a.converged_by, "-") : a.status, coalesce(a.n_iter, "-"), a.mf_kg,
                b.status, coalesce(b.converged_by, "-"), coalesce(b.n_iter, "-"), b.mf_kg, final_tr(b), b.time)
    end
end

guesses = Dict(N => initial_guess(N) for N in (50, 100, 200))
for cfg in CONFIGS                              # warm-up (compilation)
    run_case(cfg, 50; maxiter = 2, guess = guesses[50])
end

if "runs" in parts
    for N in (100, 200)
        pairs = [(run_case(cfg, N; guess = guesses[N]),
                  run_case(cfg, N; step_rule = false, maxiter = 200, guess = guesses[N])) for cfg in CONFIGS]
        println("\n== All configurations, N = $N: step rule (maxiter 30) vs optimality test (maxiter 200) ==")
        print_pairs(pairs)
    end
end

if "sweep" in parts
    sweep_cfgs = [(name = "SD-x", type = :state_dependent, ctrl = false), (name = "U-x", type = :uniform, ctrl = false)]
    for cfg0 in sweep_cfgs
        pairs = map(Iterators.product((0.1, 0.5, 1.0), (50, 100, 200))) do (Δ0, N)
            cfg = merge(cfg0, (; Δ0))
            (run_case(cfg, N; guess = guesses[N]),
             run_case(cfg, N; step_rule = false, maxiter = 200, guess = guesses[N]))
        end |> vec
        cfg = cfg0
        n_success = count(p -> p[1].status == :Optimal && isequal(p[1].converged_by, :step), pairs)
        println("\n== Sweep (Fig. 14), $(cfg.type): $n_success of $(length(pairs)) stop by the step rule within 30 iterations ==")
        print_pairs(pairs)
    end
end
