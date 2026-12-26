# Pendulum swing-up (Bernardini, Baresi & Armellin 2024, §4.1) judged by the paper's stopping rule.
#
# The paper (Algorithm 1, Table 1) stops when the accepted step is small: max|ẑ − z*| < tol_z = 1e-3
# over the states θ, ψ and |σ̂ − σ*| < tol_σ = 1e-2, with at most N_max = 30 iterations. SCPLib stops
# on optimality (tol_opt) and feasibility by default; `solve!(...; tol_step, tol_step_u)` applies the
# paper's rule (used by the pendulum test). This script instead runs SCvx and SCvx* with δ_s0 = Δ0 = 1
# for 300 iterations, records the reference after every iteration, and reports the first iteration
# at which the paper's rule is met and the cost there. Paper (DACX): 21 iterations, J = 4.537
# (free time, σ = 15.680) and 4.534 (fixed time). Run from the repository root (≈ 2 min):
#
#     julia --project=. dev/benchmarks/pendulum_paper_criterion.jl
#
# The problem is the one in `test/test_scp_state_dependent.jl` (`sdtr_pendulum_problem`).

using Clarabel, JuMP, LinearAlgebra, OrdinaryDiffEq, Printf
include(joinpath(@__DIR__, "../../src/SCPLib.jl"))
let lines = readlines(joinpath(@__DIR__, "../../test/test_scp_state_dependent.jl"))
    # the problem definition only (the file's tests are not run)
    stop = findfirst(l -> startswith(l, "\"\"\"Small impulsive problem"), lines) - 1
    include_string(Main, join(lines[1:stop], "\n"))
end

function pendulum_paper_criterion(; N = 100, maxiter = 300, Δ0 = 1.0, tol_z = 1e-3, tol_σ = 1e-2)
    paper = (; rhos = (0.0, 0.25, 0.9), alphas = (2.0, 2.0), use_trustregion_control = true, tr_u_rows = [3])
    for make in (SCPLib.SCvx, SCPLib.SCvxStar), free_time in (true, false), mode in (:state_dependent, :uniform)
        prob, x_ref, u_ref = sdtr_pendulum_problem(; N, free_time)
        kw = mode == :uniform ? (; paper..., Δ0, Δ0_u = Δ0) : (; paper..., Δ0, trust_region_type = :state_dependent)
        algo = make(3, N; kw...)
        xs = Any[copy(x_ref)]; σs = [u_ref[3, 1]]; Js = Float64[]
        cb = (algo, solution, it, J0, χ) -> (push!(xs, copy(solution.x)); push!(σs, solution.u[3, 1]); push!(Js, J0))
        sol = SCPLib.solve!(algo, prob, x_ref, u_ref; verbosity = 0, maxiter, tol_opt = 1e-6, tol_feas = 1e-6, callback = cb)
        hit = 0
        for k in 2:length(xs)     # accepted iterations only (a rejected one leaves the reference unchanged)
            dz = maximum(abs.(xs[k][1:2, :] .- xs[k-1][1:2, :]))
            if 0 < dz < tol_z && abs(σs[k] - σs[k-1]) < tol_σ
                hit = k - 1
                break
            end
        end
        @printf("%-9s free=%-5s %-15s %-9s %3d it  J = %.4f  σ = %.4f | paper rule met at it %5s, J = %s, σ = %s\n",
                nameof(make), free_time, mode, sol.status, sol.n_iter, sol.info[:J0][end], sol.u[3, 1],
                hit == 0 ? "never" : string(hit), hit == 0 ? "-" : @sprintf("%.4f", Js[hit]),
                hit == 0 ? "-" : @sprintf("%.4f", σs[hit+1]))
    end
end

pendulum_paper_criterion()
