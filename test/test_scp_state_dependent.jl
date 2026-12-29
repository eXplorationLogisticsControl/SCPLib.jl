"""SCP solves with the state-dependent trust region (Bernardini, Baresi & Armellin 2024)"""

using Clarabel
using JuMP
using LinearAlgebra
using OrdinaryDiffEq
using Test

if !@isdefined SCPLib
    include(joinpath(@__DIR__, "../src/SCPLib.jl"))
end


# Time-dilated pendulum swing-up (paper §4.1, Eq. (36)), g/l = 1, T_max = 0.5, τ ∈ [0, 1].
# x = [θ, ψ, c], u = [u, ũ, σ]: c' = σ ũ is the fuel integral, so the objective c(1) = σ ∫ ũ dτ
# is linear (the paper's σ Σ ũ_k in linearized form); |u| ≤ ũ ≤ 1 is convex.
function eom_sdtr_pendulum!(dx, x, pu, t)
    u, ũ, σ = pu.u[1], pu.u[2], pu.u[3]
    dx[1] = σ * x[2]
    dx[2] = σ * (-sin(x[1]) + 0.5 * u)
    dx[3] = σ * ũ
    return
end


"""Pendulum swing-up (0, 0) → (π, 0); initial guess: linear θ, ψ = c = 0, u = ũ = 0, σ = σ0"""
function sdtr_pendulum_problem(; N::Int = 100, free_time::Bool = true, σ0::Float64 = 5π, kwargs...)
    times = collect(LinRange(0.0, 1.0, N))
    x_ref = [collect(LinRange(0.0, π, N))'; zeros(2, N)]
    u_ref = [zeros(2, N - 1); σ0 * ones(1, N - 1)]
    prob = SCPLib.ContinuousProblem(Clarabel.Optimizer, eom_sdtr_pendulum!, nothing, (x, u) -> x[3, end],
                                    times, x_ref, u_ref;
                                    ode_method = Vern7(), ode_reltol = 1e-10, ode_abstol = 1e-10, kwargs...)
    set_silent(prob.model)
    x, u = prob.model[:x], prob.model[:u]
    @constraint(prob.model, x[:, 1] .== 0.0)
    @constraint(prob.model, x[1:2, N] .== [π, 0.0])
    @constraint(prob.model, [k in 1:N-1], u[2, k] >= u[1, k])
    @constraint(prob.model, [k in 1:N-1], u[2, k] >= -u[1, k])
    @constraint(prob.model, [k in 1:N-1], u[2, k] <= 1.0)
    if free_time
        @constraint(prob.model, [k in 2:N-1], u[3, k] == u[3, 1])    # one σ, tied across segments
        @constraint(prob.model, u[3, 1] >= 0.1)
    else
        @constraint(prob.model, [k in 1:N-1], u[3, k] == σ0)
    end
    return prob, x_ref, u_ref
end


"""Small impulsive problem (no nonlinearity-index flag)"""
function sdtr_impulsive_problem()
    eom!(dx, x, pu, t) = (dx[1] = x[2]; dx[2] = 0.0; nothing)
    prob = SCPLib.ImpulsiveProblem(Clarabel.Optimizer, eom!, nothing, (x, u) -> sum(u.^2), LinRange(0.0, 1.0, 3),
                                   [0.0 0.5 1.0; 1.0 1.0 1.0], [0.1 0.2];
                                   dfdu = (x, u, t) -> reshape([0.0, 1.0], 2, 1))
    set_silent(prob.model)
    return prob
end


"""Callback recording copies of the iterate and of the radii at every iteration"""
function sdtr_recorder()
    log = Dict{Symbol,Vector{Any}}(:x => [], :u => [], :Δ => [], :Δu => [], :J0 => [])
    cb = function (algo, solution, it, J0, χ)
        push!(log[:x], copy(solution.x))
        push!(log[:u], copy(solution.u))
        push!(log[:Δ], copy(algo.tr.Δ))
        push!(log[:Δu], isnothing(algo.tr_u) ? nothing : copy(algo.tr_u.Δ))
        push!(log[:J0], J0)
    end
    return log, cb
end


"""
Invariance: with the shape forced to 1 (`tr_shape_bounds = (1, 1)`), `δ_bounds = Δ_bounds` and
`Δ0 = δ_s0`, the state-dependent mode reproduces the uniform iterate history exactly
"""
function test_sdtr_invariance()
    N = 30
    for (make, name) in ((kw -> SCPLib.SCvxStar(3, N; kw...), "SCvxStar"), (kw -> SCPLib.SCvx(3, N; kw...), "SCvx"))
        common = (; rhos = (0.0, 0.25, 0.9), alphas = (2.0, 2.0), use_trustregion_control = true, tr_u_rows = [3])
        logs = Dict{Symbol,Any}()
        sols = Dict{Symbol,Any}()
        for mode in (:uniform, :sd)
            prob, x_ref, u_ref = sdtr_pendulum_problem(; N)
            algo = mode == :uniform ? make((; common..., Δ0 = 0.5, Δ0_u = 0.5)) :
                   make((; common..., Δ0 = 0.5, trust_region_type = :state_dependent, tr_shape_bounds = (1.0, 1.0)))
            log, cb = sdtr_recorder()
            sols[mode] = SCPLib.solve!(algo, prob, x_ref, u_ref; verbosity = 0, maxiter = 40, callback = cb)
            logs[mode] = log
            # the STT pass ran in state-dependent mode only
            @test (prob.lincache.ν !== nothing) == (mode == :sd)
        end
        lu, ls = logs[:uniform], logs[:sd]
        @test sols[:uniform].status == sols[:sd].status
        @test sols[:uniform].n_iter == sols[:sd].n_iter >= 5
        @test isequal(lu[:x], ls[:x])
        @test isequal(lu[:u], ls[:u])
        @test isequal(lu[:J0], ls[:J0])
        @test isequal(lu[:Δ], ls[:Δ])
        # control radii: column N is unused (NaN) in state-dependent mode only
        @test isequal([Δu[:, 1:N-1] for Δu in lu[:Δu]], [Δu[:, 1:N-1] for Δu in ls[:Δu]])
        @test isequal(sols[:uniform].info[:Δ], sols[:sd].info[:Δ])
        @test isequal(sols[:uniform].info[:ΔJ], sols[:sd].info[:ΔJ])
        @test isequal(sols[:uniform].info[:accept], sols[:sd].info[:accept])
        @test sols[:sd].info[:δ_s] == [Δ[1, 1] for Δ in sols[:sd].info[:Δ]]     # shape ≡ 1
        @test !haskey(sols[:uniform].info, :δ_s)
    end
end


"""
Radii of the trust-region constraints currently in the model: `Δ = -(c_lb + c_ub)/2` from the
constants of `-(x - x_ref) ≤ Δ` and `x - x_ref ≤ Δ` (no need to know `x_ref`)
"""
function model_state_radii(prob)
    m = prob.model
    rad(k) = -(constant.(constraint_object(m[:constraint_trust_region_x_lb][k]).func) .+
               constant.(constraint_object(m[:constraint_trust_region_x_ub][k]).func)) ./ 2
    return reduce(hcat, [rad(k) for k in 1:prob.N])
end

"""Radius of control row `i` at node `k` in the model (masked control trust region, `[k, i]` constraints)"""
function model_control_radius(prob, k, i)
    m = prob.model
    c_lb = constant(constraint_object(m[:constraint_trust_region_u_lb][k, i]).func)
    c_ub = constant(constraint_object(m[:constraint_trust_region_u_ub][k, i]).func)
    # scalar constraints are normalized to `a u ≤ rhs`: rhs_lb = Δ - u_ref, rhs_ub = Δ + u_ref
    s_lb = constraint_object(m[:constraint_trust_region_u_lb][k, i]).set.upper
    s_ub = constraint_object(m[:constraint_trust_region_u_ub][k, i]).set.upper
    return (s_lb + s_ub - c_lb - c_ub) / 2
end


"""`solution.info` holds what was used at each iteration (no aliasing), and `info[:δ_s]` its δ_s"""
function test_sdtr_solution_info()
    N = 30
    for make in (kw -> SCPLib.SCvxStar(3, N; kw...), kw -> SCPLib.SCvx(3, N; kw...))
        prob, x_ref, u_ref = sdtr_pendulum_problem(; N, free_time = false)
        algo = make((; trust_region_type = :state_dependent, use_trustregion_control = true, tr_u_rows = [3], Δ0 = 0.5))
        snapshots = Any[]       # deep copies of info[:Δ] and info[:δ_s] at every callback
        shape_ok = Bool[]
        model_ok = Bool[]
        fresh_ok = Bool[]
        cb = function (algo, solution, it, J0, χ)
            push!(snapshots, deepcopy((solution.info[:Δ], solution.info[:δ_s])))
            # the subproblem just solved used the radii stored for this iteration ...
            Δ_used = solution.info[:Δ][end]
            push!(model_ok, isapprox(model_state_radii(prob), Δ_used; rtol = 1e-12, atol = 1e-12) &&
                            isapprox(model_control_radius(prob, 2, 3),
                                     clamp(solution.info[:δ_s][end] * algo.tr_u.shape[3, 2], algo.Δ_bounds...); rtol = 1e-12))
            # ... and the shape is the one of the current reference's ν (refreshed on relinearization)
            ν = prob.lincache.ν
            shape_x = [SCPLib.trust_region_shape_entry(ν[i, min(k, N - 1)], algo.tr_shape_bounds...) for i in 1:3, k in 1:N]
            shape_σ = [SCPLib.trust_region_shape_entry(ν[3 + 3, k], algo.tr_shape_bounds...) for k in 1:N-1]
            push!(fresh_ok, algo.tr.shape == shape_x && algo.tr_u.shape[3, 1:N-1] == shape_σ)
            push!(shape_ok, algo.tr.Δ == clamp.(algo.tr.δ_s .* algo.tr.shape, algo.Δ_bounds...) &&
                            isequal(algo.tr_u.Δ, clamp.(algo.tr_u.δ_s .* algo.tr_u.shape, algo.Δ_bounds...)) &&
                            algo.tr.δ_s == algo.tr_u.δ_s)
        end
        sol = SCPLib.solve!(algo, prob, x_ref, u_ref; verbosity = 0, maxiter = 30, callback = cb)
        @test sol.n_iter >= 5
        @test length(sol.info[:δ_s]) == length(sol.info[:Δ]) == sol.n_iter
        # entries pushed earlier are never modified by later iterations
        @test all(isequal(Δs, sol.info[:Δ][1:length(Δs)]) && δs == sol.info[:δ_s][1:length(δs)] for (Δs, δs) in snapshots)
        @test all(shape_ok)
        @test all(model_ok)
        @test all(fresh_ok)
        # each stored radius matrix is δ_s times a shape within tr_shape_bounds, clamped to Δ_bounds
        r_min, r_max = algo.tr_shape_bounds
        @test all(all(algo.Δ_bounds[1] .<= Δ .<= algo.Δ_bounds[2]) for Δ in sol.info[:Δ])
        @test all(all(clamp(δ * r_min, algo.Δ_bounds...) .<= Δ .<= clamp(δ * r_max, algo.Δ_bounds...))
                  for (Δ, δ) in zip(sol.info[:Δ], sol.info[:δ_s]))
        # the shape is not uniform: the radii differ between variables
        @test any(Δ -> length(unique(Δ)) > 1, sol.info[:Δ])
        @test prob.compute_nonlinearity_index
    end
end


"""Validation on entry to `solve!`, and the flag lifecycle across algorithms"""
function test_sdtr_solve_validation_and_flag()
    N = 20
    sd(; kw...) = SCPLib.SCvxStar(3, N; trust_region_type = :state_dependent, kw...)

    # forward-backward shooting: rejected, and the flag is left cleared
    _, x_ms, u_fb = sdtr_pendulum_problem(; N)
    x_fb = x_ms[:, [1, N]]
    prob_fb = SCPLib.ContinuousProblem(Clarabel.Optimizer, eom_sdtr_pendulum!, nothing, (x, u) -> x[3, end],
                                       collect(LinRange(0.0, 1.0, N)), x_fb, u_fb; shooting_method = :forwardbackward)
    set_silent(prob_fb.model)
    prob_fb.compute_nonlinearity_index = true
    @test_throws ArgumentError SCPLib.solve!(sd(), prob_fb, x_fb, u_fb; verbosity = 0)
    @test !prob_fb.compute_nonlinearity_index
    # SCvx rejects forward-backward problems in any mode (its own shooting-method assert, from main)
    @test_throws AssertionError SCPLib.solve!(SCPLib.SCvx(3, N; trust_region_type = :state_dependent),
                                              prob_fb, x_fb, u_fb; verbosity = 0)

    # other problem types have no flag: setting it is an error, clearing it a no-op
    prob_imp = sdtr_impulsive_problem()
    @test_throws ArgumentError SCPLib.set_nonlinearity_index_flag!(prob_imp, true)
    @test isnothing(SCPLib.set_nonlinearity_index_flag!(prob_imp, false))
    @test_throws ArgumentError SCPLib.prepare_trust_region_mode!(SCPLib.SCvxStar(2, 3; trust_region_type = :state_dependent), prob_imp)
    @test isnothing(SCPLib.prepare_trust_region_mode!(SCPLib.SCvxStar(2, 3), prob_imp))

    # nu > 0 without a control trust region: warned (only when verbosity > 0)
    prob, x_ref, u_ref = sdtr_pendulum_problem(; N, free_time = false)
    @test_logs (:warn, r"u \(and a time-dilation control σ\) are unbounded") match_mode = :any SCPLib.prepare_trust_region_mode!(sd(), prob; verbosity = 1)
    @test_logs SCPLib.prepare_trust_region_mode!(sd(), prob; verbosity = 0)
    @test_logs SCPLib.prepare_trust_region_mode!(sd(use_trustregion_control = true), prob; verbosity = 1)
    @test prob.compute_nonlinearity_index

    # a state-dependent solve sets the flag; a later uniform solve clears it and runs no STT pass
    SCPLib.solve!(sd(use_trustregion_control = true, tr_u_rows = [3]), prob, copy(x_ref), copy(u_ref);
                  verbosity = 0, maxiter = 3)
    @test prob.compute_nonlinearity_index
    @test all(isfinite, prob.lincache.ν)
    sentinel = fill(-1.0, size(prob.lincache.ν))
    prob.lincache.ν = sentinel
    SCPLib.solve!(SCPLib.SCvx(3, N), prob, copy(x_ref), copy(u_ref); verbosity = 0, maxiter = 3)
    @test !prob.compute_nonlinearity_index
    @test prob.lincache.ν === sentinel && all(==(-1.0), sentinel)

    # FixedTRW and ProxLinear clear a leftover flag too
    for algo in (SCPLib.FixedTRWSCP(3, N, 0.1, 1e3), SCPLib.ProxLinear())
        prob.compute_nonlinearity_index = true
        SCPLib.solve!(algo, prob, copy(x_ref), copy(u_ref); verbosity = 0, maxiter = 1)
        @test !prob.compute_nonlinearity_index
        @test prob.lincache.ν === sentinel
    end

    # the iteration log shows δ_s
    out = mktemp() do path, io
        redirect_stdout(io) do
            SCPLib.solve!(sd(use_trustregion_control = true, tr_u_rows = [3]), prob, copy(x_ref), copy(u_ref);
                          verbosity = 1, maxiter = 1)
        end
        close(io)
        read(path, String)
    end
    @test occursin("δ_s", out) && occursin("state-dependent", out)
    # the trust-region column shows δ_s (0.37, unchanged by the shape refresh), not a radius
    out2 = mktemp() do path, io
        redirect_stdout(io) do
            SCPLib.solve!(sd(Δ0 = 0.37, use_trustregion_control = true, tr_u_rows = [3]), prob, copy(x_ref), copy(u_ref);
                          verbosity = 1, maxiter = 1)
        end
        close(io)
        read(path, String)
    end
    row = only(filter(l -> startswith(l, "   1 |"), split(out2, '\n')))
    @test strip(split(row, '|')[7]) == "3.70e-01"
end


"""
Pendulum benchmark (paper §4.1), N = 100, with the paper's settings and stopping rule (Algorithm 1,
Table 1): `rhos = (0, 0.25, 0.9)`, `alphas = (2, 2)`, `δ_s0 = 1`, control trust region on σ only,
stop once an accepted step moves θ, ψ by at most 1e-3 and σ by at most 1e-2 (`tol_step`,
`tol_step_u`), at most 30 iterations. Paper (DACX): 21 iterations, J = 4.537 (free time, σ = 15.680)
and 4.534 (fixed time). Without the step-size test the state-dependent solves do not meet SCPLib's
optimality test within 300 iterations (see "Step 5 benchmark findings" in `dev/plans.md`).
"""
function test_sdtr_pendulum_benchmark(; verbosity::Int = 0)
    N = 100
    paper = (; rhos = (0.0, 0.25, 0.9), alphas = (2.0, 2.0), use_trustregion_control = true, tr_u_rows = [3],
             trust_region_type = :state_dependent, Δ0 = 1.0)
    paper_stop = (; tol_step = [1e-3, 1e-3, Inf], tol_step_u = [Inf, Inf, 1e-2], tol_opt = 1e-6, verbosity)
    function check_swingup(prob, sol)
        _, g_dyn = SCPLib.get_trajectory(prob, sol.x, sol.u)
        @test maximum(abs.(g_dyn)) <= 1e-6
        @test sol.x[1:2, 1] ≈ [0.0, 0.0] atol = 1e-8
        @test sol.x[1:2, N] ≈ [π, 0.0] atol = 1e-8
        @test all(abs.(sol.u[1, :]) .<= 1.0 + 1e-6)
    end
    function check_paper_stop(sol)       # (within the `maxiter` passed to `solve!`)
        @test sol.status == :Optimal
        @test sol.info[:converged_by] == :step
    end

    # SCvx (the paper's algorithm), fixed time (σ = 5π)
    prob, x_ref, u_ref = sdtr_pendulum_problem(; N, free_time = false)
    sol_s = SCPLib.solve!(SCPLib.SCvx(3, N; paper...), prob, x_ref, u_ref; paper_stop..., maxiter = 30)
    check_paper_stop(sol_s)
    check_swingup(prob, sol_s)
    @test abs(sol_s.info[:J0][end] - 4.534) <= 0.05

    # SCvx, free time (σ tied across segments, bounded by the control trust region)
    prob, x_ref, u_ref = sdtr_pendulum_problem(; N, free_time = true)
    sol_f = SCPLib.solve!(SCPLib.SCvx(3, N; paper...), prob, x_ref, u_ref; paper_stop..., maxiter = 30)
    check_paper_stop(sol_f)
    check_swingup(prob, sol_f)
    @test abs(sol_f.info[:J0][end] - 4.537) <= 0.05
    @test all(sol_f.u[3, :] .≈ sol_f.u[3, 1]) && 15.5 <= sol_f.u[3, 1] <= 15.8

    # SCvx*, free time: needs more iterations under the same rule (46 at the time of writing)
    prob, x_ref, u_ref = sdtr_pendulum_problem(; N, free_time = true)
    sol_x = SCPLib.solve!(SCPLib.SCvxStar(3, N; paper...), prob, x_ref, u_ref; paper_stop..., maxiter = 60)
    check_paper_stop(sol_x)
    check_swingup(prob, sol_x)
    @test 4.45 <= sol_x.info[:J0][end] <= 4.65
    @test all(sol_x.u[3, :] .≈ sol_x.u[3, 1]) && sol_x.u[3, 1] > 0
    return sol_s, sol_f, sol_x
end


@testset "State-dependent trust region (solve)" begin
    test_sdtr_invariance()
    test_sdtr_solution_info()
    test_sdtr_solve_validation_and_flag()
    test_sdtr_pendulum_benchmark(verbosity = verbosity)
end
