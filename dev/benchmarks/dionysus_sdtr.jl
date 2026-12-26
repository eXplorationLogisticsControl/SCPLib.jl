# Earth–Dionysus transfer of Bernardini, Baresi & Armellin (2024), §4.2: state-dependent vs uniform
# trust region with SCvx (issue #19). Not a CI test. Setup and configurations are shared with
# `examples/dionysus/ex_scvx_dionysus_state_dependent_tr.jl` (`examples/dionysus/dionysus_sdtr_setup.jl`).
# Run from `examples/` with its environment (AstrodynamicsCore, Clarabel):
#
#     cd examples && julia -t auto --project=. ../dev/benchmarks/dionysus_sdtr.jl [runs] [sweep]
#
# With no argument both parts run.
# - `runs`: every configuration at N = 100 and 200, once with the paper's step-size stopping rule
#   (max|Δx| ≤ 1e-3, maxiter = 30) and once without it (SCPLib's optimality test, tol_opt = 1e-6,
#   maxiter = 200), to tell a step-rule stop from a stationary point.
# - `sweep`: Fig. 14 of the paper, N ∈ {50, 100, 200} × Δ0 ∈ {0.1, 0.5, 1} for the paper's
#   formulation (no control trust region), state-dependent vs uniform. "Success" = status `:Optimal`
#   within 30 iterations (by the step rule or an earlier test; the breakdown is printed). Each case is
#   rerun without the step rule (maxiter = 200) to see whether it becomes stationary. Mean ± std of
#   iterations and final mass are printed as in Fig. 14. (A 3 × 3 grid cannot show the paper's 90 %.)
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

"""
One row per (step-rule run `a`, rerun without the step rule `b`). For `a`: stop reason, iterations,
final mass, max defect, `max(Γ − ‖u‖)`, time. For `b`: status, `converged_by` (`ratio`: an accepted
step not bounded by the trust region; `null`: stationary reference), iterations, mass, final δ_s
or Δ, time.
"""
function print_pairs(pairs)
    @printf("%-14s %4s %5s | %-14s %3s %8s %8s %8s %6s | %-14s %-6s %3s %8s %8s %6s\n", "run", "N", "Δ0",
            "step rule", "it", "m_f (kg)", "max|def|", "Γ−‖u‖", "time", "no step rule", "by", "it",
            "m_f (kg)", "final TR", "time")
    for (a, b) in pairs
        @printf("%-14s %4d %5.2f | %-14s %3s %8.2f %8.1e %8.1e %6.1f | %-14s %-6s %3s %8.2f %8.1e %6.1f\n",
                a.name, a.N, a.Δ0, a.status == :Optimal ? coalesce(a.converged_by, "-") : a.status,
                coalesce(a.n_iter, "-"), a.mf_kg, a.max_defect, a.excess_Γ, a.time,
                b.status, coalesce(b.converged_by, "-"), coalesce(b.n_iter, "-"), b.mf_kg, final_tr(b), b.time)
    end
end

mean_std(v) = (m = sum(v) / length(v); (m, sqrt(sum(abs2, v .- m) / max(length(v) - 1, 1))))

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
        success = [p[1] for p in pairs if p[1].status == :Optimal]
        by = join(["$(count(r -> isequal(r.converged_by, c), success)) $c" for c in unique(r.converged_by for r in success)], ", ")
        println("\n== Sweep (Fig. 14), $(cfg0.type): $(length(success)) of $(length(pairs)) `:Optimal` within 30 iterations ($by) ==")
        print_pairs(pairs)
        if !isempty(success)
            it_m, it_s = mean_std([r.n_iter for r in success])
            mf_m, mf_s = mean_std([r.mf_kg for r in success])
            @printf("successful runs: iterations %.1f ± %.1f, m_f %.1f ± %.1f kg\n", it_m, it_s, mf_m, mf_s)
        end
    end
end
