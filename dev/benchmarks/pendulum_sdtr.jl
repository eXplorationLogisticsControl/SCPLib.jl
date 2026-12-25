# Pendulum swing-up benchmark (Bernardini, Baresi & Armellin 2024, §4.1): uniform vs state-dependent
# trust region over a sweep of the initial radius Δ0 (= δ_s0 in state-dependent mode), for SCvx* and
# SCvx, fixed and free final time. Not a CI test (≈ 4 min). Run from the repository root:
#
#     julia --project=. dev/benchmarks/pendulum_sdtr.jl
#
# The problem is the one in `test/test_scp_state_dependent.jl` (`sdtr_pendulum_problem`).

using Clarabel, JuMP, LinearAlgebra, OrdinaryDiffEq, Printf, Test
include(joinpath(@__DIR__, "../../src/SCPLib.jl"))
verbosity = 0                       # read by the test file included below
include(joinpath(@__DIR__, "../../test/test_scp_state_dependent.jl"))   # problem definition (also runs its tests)

function pendulum_sweep(; N = 100, maxiter = 300, Δ0s = (0.01, 0.1, 1.0, 10.0))
    paper = (; rhos = (0.0, 0.25, 0.9), alphas = (2.0, 2.0), use_trustregion_control = true, tr_u_rows = [3])
    @printf("%-9s %-5s %-8s %6s  %-12s %4s  %8s  %8s  %6s\n", "algorithm", "free", "mode", "Δ0", "status", "iter", "J", "σ", "time")
    for make in (SCPLib.SCvxStar, SCPLib.SCvx), free_time in (true, false), mode in (:uniform, :state_dependent), Δ0 in Δ0s
        prob, x_ref, u_ref = sdtr_pendulum_problem(; N, free_time)
        kw = mode == :uniform ? (; paper..., Δ0, Δ0_u = Δ0) : (; paper..., Δ0, trust_region_type = :state_dependent)
        algo = make(3, N; kw...)
        t = @elapsed sol = SCPLib.solve!(algo, prob, x_ref, u_ref; verbosity = 0, maxiter, tol_opt = 1e-6, tol_feas = 1e-6)
        @printf("%-9s %-5s %-8s %6.2f  %-12s %4d  %8.5f  %8.4f  %5.1fs\n", nameof(make), free_time,
                mode == :uniform ? "uniform" : "sd", Δ0, sol.status, sol.n_iter, sol.info[:J0][end], sol.u[3, 1], t)
    end
end

pendulum_sweep()
