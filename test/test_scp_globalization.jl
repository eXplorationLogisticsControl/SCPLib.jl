"""
Tests for the trust-region globalization of SCvx* / SCvx / ProxLinear
(adversarial review items M2, M4, M9, M10 in dev/scp_adversarial_review.md):

- M2: ratio test when ΔL ≤ 0 or ΔL ≈ 0 (`classify_step`, restoration step)
- M4: SCvx / ProxLinear slack variables and cones are created once
- M9: control trust region can be enabled without passing `nu`
- M10: stopping test requires an accepted step that is not bounded by the trust region;
       stall exit at the trust-region lower bound returns the reference; `:InfeasibleStationary`
- dual test on the trust region (`trust_region_dual_bound`, `trust_region_limiting`) and the
  opt-in `small_step_convergence` for a trust region that stays active
- opt-in step-size stopping test (`tol_step`, `tol_step_u`)
"""

using Clarabel
using JuMP
using LinearAlgebra
using OrdinaryDiffEq
using Test

if !@isdefined SCPLib
    include(joinpath(@__DIR__, "../src/SCPLib.jl"))
end
if !@isdefined verbosity
    verbosity = 0
end


_glob_lin!(dx, x, pu, t) = (dx[1] = pu.u[1]; nothing)               # dx = u
_glob_cub!(dx, x, pu, t) = (dx[1] = pu.u[1] + pu.u[1]^3; nothing)   # dx = u + u³
_glob_sq!(dx, x, pu, t)  = (dx[1] = pu.u[1]^2; nothing)             # dx = u²


"""1-state toy: x₁ = x1_fix, optional x₂ == x2_eq or x₂ ≤ x2_ub, objective `objective`."""
function _glob_problem(eom!, objective; x_ref = zeros(1, 2), u_ref = zeros(1, 1),
                       x2_ub = nothing, x2_eq = nothing, kwargs...)
    x_ref = copy(x_ref)
    u_ref = copy(u_ref)
    prob = SCPLib.ContinuousProblem(Clarabel.Optimizer, eom!, nothing, objective,
                                    [0.0, 1.0], x_ref, u_ref; kwargs...)
    set_silent(prob.model)
    @constraint(prob.model, prob.model[:x][1, 1] == 0.0)
    if !isnothing(x2_ub)
        @constraint(prob.model, prob.model[:x][1, 2] <= x2_ub)
    end
    if !isnothing(x2_eq)
        @constraint(prob.model, prob.model[:x][1, 2] == x2_eq)
    end
    return prob, x_ref, u_ref
end

_glob_lin_problem(; kwargs...) = _glob_problem(_glob_lin!, (x, u) -> -x[1, 2]; x2_ub = 1.0, kwargs...)

"""
Custom dynamics cache with the sign of Φ_B flipped: the linear model predicts the wrong
direction for u, so every step that moves u is rejected.
"""
function _glob_wrong_sign_cache!(prob, x_ref, u_ref)
    g_dyn = SCPLib.set_dynamics_cache!(prob, x_ref, u_ref)
    for k in 1:prob.N-1
        prob.lincache.Φ_c[:, k] .+= 2 * prob.lincache.Φ_B[:, :, k] * u_ref[:, k]
        prob.lincache.Φ_B[:, :, k] .*= -1
    end
    return g_dyn
end

_glob_ncons(model) = sum(num_constraints(model, F, S) for (F, S) in list_of_constraint_types(model))


function test_classify_step()
    tol = 1e-8
    # reference not convex-feasible → restoration, regardless of the sign of ΔL
    @test SCPLib.classify_step(-4993.0, -1.0, 0.0, false, false, true; tol_ΔL = tol)[2] == :restoration
    @test SCPLib.classify_step(1.0, 2.0, 0.0, false, false, true; tol_ΔL = tol)[2] == :restoration
    # ΔL < 0 on the first iteration certifies a convex-infeasible reference
    @test SCPLib.classify_step(-4993.0, -1.0, 0.0, true, true, true; tol_ΔL = tol)[2] == :restoration
    # ... but later (reference is a subproblem solution) it means an inconsistent model → reject
    @test SCPLib.classify_step(-4993.0, -1.0, 0.0, true, false, true; tol_ΔL = tol)[2] == :reject
    # regular ratio test
    rho, kind = SCPLib.classify_step(0.5, 1.0, 10.0, true, false, true; tol_ΔL = tol)
    @test kind == :ratio
    @test rho ≈ 0.5
    # ΔL ≈ 0 (relative to |J_ref|) must no longer be scored as ρ = 1
    @test SCPLib.classify_step(-3.0, 1e-9, 1.0, true, false, false; tol_ΔL = tol)[2] == :stationary
    @test SCPLib.classify_step(-3.0, 5e-7, 1e2, true, false, false; tol_ΔL = tol)[2] == :stationary
    # ΔL ≈ 0 while the step is bounded by the TR: unresolved at this Δ → expand, never shrink
    @test SCPLib.classify_step(-3.0, 1e-9, 1.0, true, false, true; tol_ΔL = tol)[2] == :unresolved
    # the threshold is capped by tol_abs, so a constant objective offset cannot hide a decrease
    @test SCPLib.classify_step(5e-3, 5e-3, 1e6, true, false, false; tol_ΔL = tol, tol_abs = 1e-4)[2] == :ratio
    # a non-positive tol_abs (tol_opt = -1 disables convergence) must not make ε negative
    @test SCPLib.classify_step(0.0, -1e-30, 0.0, true, true, false; tol_ΔL = tol, tol_abs = -1.0)[2] == :stationary
    @test SCPLib.classify_step(5e-3, 5e-3, 1e6, true, false, false; tol_ΔL = tol)[2] == :stationary
    # ΔL < 0 from a convex-feasible reference with the TR inactive: the solver cannot improve on
    # the reference (solver noise), so the reference is stationary. The noise can exceed tol_opt:
    # test_scvx_impulsive_tr_u ends on ΔL ≈ -3e-5 with tol_opt = 1e-6 (w = 1e3), and the biased
    # impulsive test on ΔL ≈ -3e-5 with tol_opt = 1e-4 (w ≈ 2.7e12), both with J ≈ 0.2
    @test SCPLib.classify_step(-1e-4, -3e-5, 0.2, true, false, false; tol_ΔL = tol, tol_abs = 1e-6)[2] == :stationary
    @test SCPLib.classify_step(-1e-4, -3e-5, 0.2, true, false, false; tol_ΔL = tol, tol_abs = 1e-4)[2] == :stationary
    # ... but a candidate much worse than the reference is a failed solve / inconsistent model and
    # must not certify stationarity, whatever the optimality tolerance
    @test SCPLib.classify_step(-10.0, -10.0, 0.2, true, false, false; tol_ΔL = tol, tol_abs = 1e-4)[2] == :reject
    @test SCPLib.classify_step(-1e-2, -1e-2, 1.0, true, false, false; tol_ΔL = tol, tol_abs = 1e-6)[2] == :reject
    @test SCPLib.classify_step(-1e-2, -1e-2, 1.0, true, false, false; tol_ΔL = tol)[2] == :reject
    # the bound is relative to the merit (like the solver accuracy) ...
    @test SCPLib.classify_step(-1e-2, -1e-2, 1e2, true, false, false; tol_ΔL = tol)[2] == :stationary
    # ... and tunable: tol_ΔL_null = 0 leaves only ε and the optimality tolerance
    @test SCPLib.classify_step(-3e-5, -3e-5, 0.2, true, false, false; tol_ΔL = tol, tol_ΔL_null = 0.0)[2] == :reject
    @test SCPLib.classify_step(-3e-5, -3e-5, 0.2, true, false, false; tol_ΔL = tol, tol_ΔL_null = 0.0, tol_abs = 1e-4)[2] == :stationary
    @test SCPLib.classify_step(-1e-9, -1e-9, 0.2, true, false, false; tol_ΔL = tol, tol_ΔL_null = 0.0)[2] == :stationary
    # with the TR active the negative side stays at ε (reject → shrink)
    @test SCPLib.classify_step(-1e-4, -3e-5, 0.2, true, false, true; tol_ΔL = tol, tol_abs = 1e-4)[2] == :reject
end


function test_restoration_step()
    # repro (f): x₂ = 1 is imposed but the initial guess has x₂ = 0 (convex-infeasible)
    prob, x_ref, u_ref = _glob_problem(_glob_cub!, (x, u) -> u[1, 1]^2; x2_eq = 1.0)
    @test SCPLib.reference_convex_feasible(prob, x_ref, u_ref; atol = 1e-6) == false
    algo = SCPLib.SCvxStar(1, 2; w0 = 1e4, Δ0 = 2.0)
    sol = SCPLib.solve!(algo, prob, x_ref, u_ref; verbosity = verbosity, maxiter = 1)
    @test sol.info[:accept] == [true]
    @test all(algo.tr.Δ .== 2.0)              # was expanded to 6.0 by ρ ≈ 5e3 before the fix
    @test x_ref[1, 2] ≈ 1.0 atol = 1e-6         # reference moved to the convex-feasible candidate

    # a convex-feasible guess is recognised as such
    prob, x_ref, u_ref = _glob_lin_problem()
    @test SCPLib.reference_convex_feasible(prob, x_ref, u_ref; atol = 1e-6) == true
end


function test_tr_collapse()   # stall exit at the trust-region lower bound
    for make_algo in (
        () -> SCPLib.SCvx(1, 2; w = 1e3, Δ_bounds = (1e-4, 10.0)),
        () -> SCPLib.SCvxStar(1, 2; w0 = 1e2, l1_penalty = true, Δ_bounds = (1e-4, 10.0)),
    )
        prob, x_ref, u_ref = _glob_lin_problem(set_dynamics_cache! = _glob_wrong_sign_cache!)
        algo = make_algo()
        sol = SCPLib.solve!(algo, prob, x_ref, u_ref; verbosity = verbosity, maxiter = 100)
        @test sol.status == :Feasible                # stall exit; the reference (zeros) has χ = 0
        @test sol.n_iter < 100
        @test !any(sol.info[:accept])
        @test all(algo.tr.Δ .== 1e-4)
        @test sol.x == zeros(1, 2)                  # the reference, not a rejected candidate
        @test sol.u == zeros(1, 1)
    end
end


function test_rejected_step_at_maxiter()
    # every step is rejected (wrong-sign model) and maxiter is reached before the TR collapses:
    # the solution must be the reference (zeros, χ = 0), not the last rejected candidate
    for make_algo in (
        () -> SCPLib.SCvx(1, 2; w = 1e3, Δ_bounds = (1e-4, 10.0)),
        () -> SCPLib.SCvxStar(1, 2; w0 = 1e2, l1_penalty = true, Δ_bounds = (1e-4, 10.0)),
    )
        prob, x_ref, u_ref = _glob_lin_problem(set_dynamics_cache! = _glob_wrong_sign_cache!)
        algo = make_algo()
        sol = SCPLib.solve!(algo, prob, x_ref, u_ref; verbosity = verbosity, maxiter = 3)
        @test sol.n_iter == 3
        @test !any(sol.info[:accept])
        @test all(algo.tr.Δ .> 1e-4)                 # stopped by maxiter, not by the TR collapse
        @test sol.status == :Feasible                # judged on the reference, which has χ = 0
        @test sol.x == zeros(1, 2)
        @test sol.u == zeros(1, 1)
        @test all(sol.info[:J0] .== 0.0)             # info describes the reference, not the candidates
        @test all(sol.info[:ΔJ] .== 0.0)
        @test all(sol.info[:χ] .== 0.0)
    end
end


function test_stationary_start()
    # start at the optimum: the subproblem returns z̄ (ΔL ≈ 0) and z̄ is feasible → Optimal
    for make_algo in (() -> SCPLib.SCvxStar(1, 2; w0 = 10.0), () -> SCPLib.SCvx(1, 2; w = 1e3))
        prob, x_ref, u_ref = _glob_lin_problem(x_ref = [0.0 1.0], u_ref = ones(1, 1))
        sol = SCPLib.solve!(make_algo(), prob, x_ref, u_ref; verbosity = verbosity, maxiter = 10)
        @test sol.status == :Optimal
        @test sol.n_iter == 1
        @test sol.x ≈ [0.0 1.0] atol = 1e-6
    end

    # dx = u², x₂ = -1: no u can satisfy the dynamics and ∂g/∂u = 0 at u = 0, so u = 0 is a
    # stationary point of the penalized problem that is infeasible.
    prob, x_ref, u_ref = _glob_problem(_glob_sq!, (x, u) -> u[1, 1]^2;
                                       x_ref = [0.0 -1.0], x2_eq = -1.0)
    sol = SCPLib.solve!(SCPLib.SCvx(1, 2; w = 1e3), prob, x_ref, u_ref; verbosity = verbosity, maxiter = 50)
    @test sol.status == :InfeasibleStationary
    @test sol.n_iter == 1

    # SCvx* updates the multipliers / penalty at the null step instead of shrinking the TR
    prob, x_ref, u_ref = _glob_problem(_glob_sq!, (x, u) -> u[1, 1]^2;
                                       x_ref = [0.0 -1.0], x2_eq = -1.0)
    algo = SCPLib.SCvxStar(1, 2; w0 = 10.0, beta = 2.0)
    sol = SCPLib.solve!(algo, prob, x_ref, u_ref; verbosity = verbosity, maxiter = 3)
    @test sol.status == :MaxIterReached
    @test !any(sol.info[:accept])
    @test sol.info[:w] == [10.0, 20.0, 40.0]
    @test all(algo.tr.Δ .== 0.05)                 # TR untouched by null steps
    @test only(algo.λ_dyn) ≈ -(10.0 + 20.0 + 40.0) atol = 1e-6

    # ... and gives up with :InfeasibleStationary after `max_null_steps` null steps
    prob, x_ref, u_ref = _glob_problem(_glob_sq!, (x, u) -> u[1, 1]^2;
                                       x_ref = [0.0 -1.0], x2_eq = -1.0)
    sol = SCPLib.solve!(SCPLib.SCvxStar(1, 2; w0 = 10.0), prob, x_ref, u_ref;
                        verbosity = verbosity, maxiter = 100, max_null_steps = 5)
    @test sol.status == :InfeasibleStationary
    @test sol.n_iter == 5
end


function test_objective_offset()
    # A constant offset in the objective must not change the outcome (adversarial review H1/H2):
    # the "ΔL ≈ 0" threshold is capped by tol_opt, and an unresolved step expands the TR.
    for (x2_0, Δ0) in ((0.995, 0.05), (0.0, 1e-5), (0.0, 1e-3))
        for make_algo in (() -> SCPLib.SCvxStar(1, 2; w0 = 10.0, Δ0 = Δ0),
                          () -> SCPLib.SCvx(1, 2; w = 1e3, Δ0 = Δ0))
            prob, x_ref, u_ref = _glob_problem(_glob_lin!, (x, u) -> 1e6 - x[1, 2];
                                               x_ref = [0.0 x2_0], u_ref = fill(x2_0, 1, 1), x2_ub = 1.0)
            sol = SCPLib.solve!(make_algo(), prob, x_ref, u_ref; verbosity = verbosity, maxiter = 100)
            @test sol.status == :Optimal
            @test sol.x[1, 2] ≈ 1.0 atol = 1e-6
        end
    end
end


function test_no_false_convergence_tiny_tr()
    # Before the fix: iteration 1 moves x₂ by Δ0 = 1e-6, |ΔJ| ≈ 1e-6 < tol_opt and χ = 0,
    # so :Optimal was returned at x₂ ≈ 1e-6 (true optimum x₂ = 1).
    for make_algo in (() -> SCPLib.SCvxStar(1, 2; w0 = 10.0, Δ0 = 1e-6),
                      () -> SCPLib.SCvx(1, 2; w = 1e3, Δ0 = 1e-6))
        prob, x_ref, u_ref = _glob_lin_problem()
        sol = SCPLib.solve!(make_algo(), prob, x_ref, u_ref; verbosity = verbosity, maxiter = 100)
        @test sol.status == :Optimal
        @test sol.x[1, 2] ≈ 1.0 atol = 1e-6
    end

    # Δ0 below Δ_min (SCvx: 1e-6) is clamped to Δ_min; at Δ ≈ 1e-8 the subproblem solution is
    # below solver accuracy and the TR tests are noise (this used to return :Optimal at x₂ = 0)
    prob, x_ref, u_ref = _glob_lin_problem()
    algo = SCPLib.SCvx(1, 2; w = 1e3, Δ0 = 1e-9)
    sol = SCPLib.solve!(algo, prob, x_ref, u_ref; verbosity = verbosity, maxiter = 100)
    @test sol.status == :Optimal
    @test sol.x[1, 2] ≈ 1.0 atol = 1e-6
end


function test_model_size_constant()
    # SCvx: repro (d)
    prob, x_ref, u_ref = _glob_lin_problem()
    nvars, ncons = Int[], Int[]
    cb = (a, s, i, J, c) -> (push!(nvars, num_variables(prob.model)); push!(ncons, _glob_ncons(prob.model)))
    sol = SCPLib.solve!(SCPLib.SCvx(1, 2; w = 1e3, Δ0 = 0.01), prob, x_ref, u_ref;
                        verbosity = verbosity, maxiter = 30, callback = cb)
    @test length(nvars) >= 3
    @test all(nvars .== nvars[1])
    @test all(ncons .== ncons[1])
    @test num_constraints(prob.model, Vector{VariableRef}, MOI.NormOneCone) == 1

    # ProxLinear: repro (e)
    prob, x_ref, u_ref = _glob_lin_problem()
    nvars, ncons = Int[], Int[]
    cb = (a, s, i, J, c) -> (push!(nvars, num_variables(prob.model)); push!(ncons, _glob_ncons(prob.model)))
    nvars0 = num_variables(prob.model)
    sol = SCPLib.solve!(SCPLib.ProxLinear(1e2, 1e2), prob, x_ref, u_ref;
                        verbosity = verbosity, maxiter = 50, callback = cb)
    @test length(nvars) >= 3
    @test all(nvars .== nvars[1])
    @test all(ncons .== ncons[1])
    @test nvars[1] == nvars0 + 1 + prob.nx * (prob.N - 1)   # ϵ_proximal + ϵ_noncvx_dyn
    n_soc = sum(num_constraints(prob.model, F, MOI.SecondOrderCone)
                for (F, S) in list_of_constraint_types(prob.model) if S == MOI.SecondOrderCone)
    @test n_soc == 1
end


function test_trust_region_control_without_nu()
    prob, x_ref, u_ref = _glob_lin_problem()
    algo = SCPLib.SCvxStar(1, 2; w0 = 10.0, use_trustregion_control = true, Δ0_u = 0.2)
    @test isnothing(algo.tr_u)
    sol = SCPLib.solve!(algo, prob, x_ref, u_ref; verbosity = verbosity, maxiter = 100)
    @test sol.status == :Optimal
    @test sol.x[1, 2] ≈ 1.0 atol = 1e-6
    @test size(algo.tr_u.Δ, 1) == 1

    prob, x_ref, u_ref = _glob_lin_problem()
    algo = SCPLib.SCvx(1, 2; w = 1e3, use_trustregion_control = true)
    sol = SCPLib.solve!(algo, prob, x_ref, u_ref; verbosity = verbosity, maxiter = 100)
    @test sol.status == :Optimal
    @test sol.x[1, 2] ≈ 1.0 atol = 1e-6
end


"""Build the linearized subproblem at (x_ref, u_ref) and solve it once; returns the candidate."""
function _glob_solve_subproblem!(algo, prob, x_ref, u_ref)
    SCPLib.set_linearized_constraints!(prob, x_ref, u_ref)
    SCPLib.set_trust_region_constraints!(algo, prob, x_ref, u_ref)
    SCPLib.solve_convex_subproblem!(algo, prob, nothing)
    return value.(prob.model[:x]), SCPLib.control_values(prob)
end


function test_trust_region_dual_bound()
    # min -x₂ with x₂ = u: the state TR (Δ = 0.05) binds with multiplier 1, so the model could
    # decrease by 1 ⋅ (Δ_max - Δ) = 9.95 more at the largest TR (Δ_max = 10)
    prob, x_ref, u_ref = _glob_lin_problem()
    algo = SCPLib.SCvxStar(1, 2; w0 = 10.0, Δ0 = 0.05, Δ_bounds = (1e-10, 10.0))
    x, u = _glob_solve_subproblem!(algo, prob, x_ref, u_ref)
    @test x[1, 2] ≈ 0.05 atol = 1e-6
    @test SCPLib.trust_region_dual_bound(algo, prob) ≈ 9.95 atol = 1e-5
    @test SCPLib.trust_region_limiting(algo, prob, x, u, x_ref, u_ref; tol_dual = 1e-4)
    @test SCPLib.trust_region_limiting(algo, prob, x, u, x_ref, u_ref; tol_dual = -1.0)

    # the control TR binds instead (state TR loose): its multiplier enters the bound
    prob, x_ref, u_ref = _glob_lin_problem()
    algo = SCPLib.SCvxStar(1, 2; w0 = 10.0, Δ0 = 1.0, Δ_bounds = (1e-10, 10.0),
                           use_trustregion_control = true, nu = 1, Δ0_u = 0.05)
    x, u = _glob_solve_subproblem!(algo, prob, x_ref, u_ref)
    @test u[1, 1] ≈ 0.05 atol = 1e-6
    @test SCPLib.trust_region_dual_bound(algo, prob) ≈ 9.95 atol = 1e-5

    # min -x₂ s.t. x₂ ≤ 1 from x₂ = 0.95 with Δ = 0.05002: the convex constraint stops the step
    # 2e-5 inside the TR, within the tolerance band of the geometric test, so the step counts as on
    # the boundary; the TR multipliers are negligible (x₂ ≤ 1 carries the multiplier), and the dual
    # test does not count the TR as limiting
    prob, x_ref, u_ref = _glob_lin_problem(x_ref = [0.0 0.95], u_ref = fill(0.95, 1, 1))
    algo = SCPLib.SCvxStar(1, 2; w0 = 10.0, Δ0 = 0.05002, Δ_bounds = (1e-10, 0.1))
    x, u = _glob_solve_subproblem!(algo, prob, x_ref, u_ref)
    @test x[1, 2] ≈ 1.0 atol = 1e-6
    @test SCPLib.trust_region_active(algo, x, u, x_ref, u_ref)
    @test SCPLib.trust_region_dual_bound(algo, prob) < 1e-5
    @test !SCPLib.trust_region_limiting(algo, prob, x, u, x_ref, u_ref; tol_dual = 1e-4)
    @test SCPLib.trust_region_limiting(algo, prob, x, u, x_ref, u_ref; tol_dual = -1.0)   # geometric only

    # without duals (model not solved) the geometric test decides
    prob, x_ref, u_ref = _glob_lin_problem()
    algo = SCPLib.SCvxStar(1, 2; w0 = 10.0, Δ0 = 0.05)
    @test isnothing(SCPLib.trust_region_dual_bound(algo, prob))
    @test SCPLib.trust_region_limiting(algo, prob, [0.0 0.05], zeros(1, 1), x_ref, u_ref; tol_dual = 1e-4)
end


function test_small_step_convergence()
    # a frozen tiny TR (no expansion): each step moves x₂ by Δ0 = 1e-5 and is bounded by the TR,
    # so the default stopping test never fires (x₂ = 1 is the optimum)
    for make_algo in (() -> SCPLib.SCvxStar(1, 2; w0 = 10.0, Δ0 = 1e-5, alphas = (2.0, 1.0)),
                      () -> SCPLib.SCvx(1, 2; w = 1e3, Δ0 = 1e-5, alphas = (2.0, 1.0)))
        prob, x_ref, u_ref = _glob_lin_problem()
        sol = SCPLib.solve!(make_algo(), prob, x_ref, u_ref; verbosity = verbosity, maxiter = 5, tol_opt = 1e-4)
        @test sol.status == :Feasible
        @test !haskey(sol.info, :converged_by)
        @test sol.x[1, 2] ≈ 5e-5 atol = 1e-8

        # opt-in small-step test: :Optimal on the first step, which is NOT the optimum, which is
        # why the test is opt-in and reported separately
        prob, x_ref, u_ref = _glob_lin_problem()
        sol = SCPLib.solve!(make_algo(), prob, x_ref, u_ref; verbosity = verbosity, maxiter = 5, tol_opt = 1e-4,
                            small_step_convergence = true)
        @test sol.status == :Optimal
        @test sol.info[:converged_by] == :small_step
        @test sol.n_iter == 1
        @test sol.x[1, 2] ≈ 1e-5 atol = 1e-8
    end

    # the regular tests are reported as such
    prob, x_ref, u_ref = _glob_lin_problem()
    sol = SCPLib.solve!(SCPLib.SCvxStar(1, 2; w0 = 10.0), prob, x_ref, u_ref; verbosity = verbosity, maxiter = 100,
                        small_step_convergence = true)
    @test sol.status == :Optimal
    @test sol.info[:converged_by] in (:ratio, :null)
    @test sol.x[1, 2] ≈ 1.0 atol = 1e-6
end


function test_step_tolerance()
    # helpers
    @test isnothing(SCPLib.step_tolerance_vector(nothing, 3, "tol_step"))
    @test SCPLib.step_tolerance_vector(1e-3, 2, "tol_step") == [1e-3, 1e-3]
    @test SCPLib.step_tolerance_vector([1, Inf], 2, "tol_step") == [1.0, Inf]
    @test_throws ArgumentError SCPLib.step_tolerance_vector(true, 2, "tol_step")
    @test_throws ArgumentError SCPLib.step_tolerance_vector([true, false], 2, "tol_step")
    @test_throws ArgumentError SCPLib.step_tolerance_vector(-1.0, 2, "tol_step")
    @test_throws ArgumentError SCPLib.step_tolerance_vector(NaN, 2, "tol_step")
    @test_throws ArgumentError SCPLib.step_tolerance_vector([1.0], 2, "tol_step")
    @test_throws ArgumentError SCPLib.step_tolerance_vector([1.0, NaN], 2, "tol_step")
    @test SCPLib.step_within_tolerance([1.0 2.0], [1.0 1.5], nothing)
    @test SCPLib.step_within_tolerance([1.0 2.0], [1.0 1.5], [0.5])
    @test !SCPLib.step_within_tolerance([1.0 2.0], [1.0 1.5], [0.4])
    @test SCPLib.step_within_tolerance([1.0 2.0; 0.0 9.0], [1.0 1.5; 0.0 0.0], [0.5, Inf])   # Inf: row unchecked
    @test !SCPLib.step_within_tolerance([1.0 2.0; 0.0 9.0], [1.0 1.5; 0.0 0.0], [Inf, 1.0])  # per row
    @test SCPLib.step_within_tolerance([1.0 NaN], [1.0 5.0], [0.0])                         # NaN slots skipped

    # a frozen tiny TR: each accepted step moves x₂ (and u) by 1e-5, bounded by the TR, so the
    # default tests never fire (see test_small_step_convergence)
    for make_algo in (() -> SCPLib.SCvxStar(1, 2; w0 = 10.0, Δ0 = 1e-5, alphas = (2.0, 1.0)),
                      () -> SCPLib.SCvx(1, 2; w = 1e3, Δ0 = 1e-5, alphas = (2.0, 1.0)))
        run(; kw...) = begin
            prob, x_ref, u_ref = _glob_lin_problem()
            SCPLib.solve!(make_algo(), prob, x_ref, u_ref; verbosity = verbosity, maxiter = 5, tol_opt = 1e-4, kw...)
        end
        for kw in ((; tol_step = 1e-4), (; tol_step = [1e-4]), (; tol_step_u = 1e-4),
                   (; tol_step = 1e-4, tol_step_u = 1e-4), (; tol_step = Inf))
            sol = run(; kw...)
            @test sol.status == :Optimal
            @test sol.info[:converged_by] == :step
            @test sol.n_iter == 1
            @test sol.x[1, 2] ≈ 1e-5 atol = 1e-8
        end
        # a step larger than either tolerance does not stop (both blocks must pass)
        for kw in ((; tol_step = 1e-6), (; tol_step_u = 1e-6), (; tol_step = 1e-4, tol_step_u = 1e-6),
                   (; tol_step = 1e-6, tol_step_u = 1e-4))
            sol = run(; kw...)
            @test sol.status == :Feasible
            @test !haskey(sol.info, :converged_by)
            @test sol.n_iter == 5
        end
        # validation before solving
        @test_throws ArgumentError run(; tol_step = -1.0)
        @test_throws ArgumentError run(; tol_step = [1e-3, 1e-3])
        @test_throws ArgumentError run(; tol_step_u = NaN)

        # a restoration step (convex-infeasible initial guess, x₁ ≠ 0) is not tested; the next one is
        prob, x_ref, u_ref = _glob_lin_problem(; x_ref = [1e-5 0.0])
        @test !SCPLib.reference_convex_feasible(prob, x_ref, u_ref; atol = 1e-6)
        sol = SCPLib.solve!(make_algo(), prob, x_ref, u_ref; verbosity = verbosity, maxiter = 5, tol_opt = 1e-4,
                            tol_step = Inf)
        @test sol.status == :Optimal
        @test sol.info[:converged_by] == :step
        @test sol.n_iter == 2
    end

    @test_throws ArgumentError SCPLib.solve!(SCPLib.SCvx(1, 2), _glob_lin_problem()...; verbosity = verbosity,
                                             tol_step = true)       # Bool is a Real, but rejected

    for (make_tiny, make_wide) in (
            (() -> SCPLib.SCvxStar(1, 2; w0 = 1e3, Δ0 = 1e-2, alphas = (2.0, 1.0)),
             () -> SCPLib.SCvxStar(1, 2; w0 = 1e2, l1_penalty = true, Δ_bounds = (1e-4, 10.0))),
            (() -> SCPLib.SCvx(1, 2; w = 1e3, Δ0 = 1e-2, alphas = (2.0, 1.0)),
             () -> SCPLib.SCvx(1, 2; w = 1e3, Δ_bounds = (1e-4, 10.0))))
        # an accepted step that violates the dynamics (dx = u + u³, χ ≈ 1e-6 > tol_feas) does not stop
        prob, x_ref, u_ref = _glob_problem(_glob_cub!, (x, u) -> -x[1, 2]; x2_ub = 1.0)
        sol = SCPLib.solve!(make_tiny(), prob, x_ref, u_ref; verbosity = verbosity, maxiter = 5, tol_feas = 1e-12,
                            tol_step = Inf)
        @test any(sol.info[:accept])
        @test get(sol.info, :converged_by, nothing) != :step
        @test sol.n_iter == 5

        # a rejected ratio step does not stop, even when feasible (loose tol_feas) and small
        prob, x_ref, u_ref = _glob_lin_problem(set_dynamics_cache! = _glob_wrong_sign_cache!)
        sol = SCPLib.solve!(make_wide(), prob, x_ref, u_ref; verbosity = verbosity, maxiter = 100, tol_feas = 1.0,
                            tol_step = Inf)
        @test !any(sol.info[:accept])
        @test get(sol.info, :converged_by, nothing) != :step

        # precedence: tol_J0 (met on the first step) is reported before :step
        prob, x_ref, u_ref = _glob_lin_problem()
        sol = SCPLib.solve!(make_tiny(), prob, x_ref, u_ref; verbosity = verbosity, maxiter = 5, tol_J0 = 10.0,
                            tol_step = Inf)
        @test sol.info[:converged_by] == :tol_J0
    end

    # a zero tolerance never fires on a moving step, and leaves the regular tests in charge
    prob, x_ref, u_ref = _glob_lin_problem()
    sol = SCPLib.solve!(SCPLib.SCvxStar(1, 2; w0 = 10.0), prob, x_ref, u_ref; verbosity = verbosity, maxiter = 100,
                        tol_step = 0.0)
    @test sol.status == :Optimal
    @test sol.info[:converged_by] in (:ratio, :null)
    @test sol.x[1, 2] ≈ 1.0 atol = 1e-6
end


"""
`solution.info[:ρ]`, `[:ΔL]`, `[:step_kind]` hold the candidate's ratio-test data at every iteration,
accepted or not (unlike `[:ΔJ]`, which is 0 for a rejected step)
"""
function test_ratio_test_info()
    makers = (   # Δ0 = 2 so that the subproblem of the restoration case below is feasible
        () -> SCPLib.SCvx(1, 2; w = 1e3, Δ0 = 2.0, Δ_bounds = (1e-4, 10.0)),
        () -> SCPLib.SCvxStar(1, 2; w0 = 1e2, l1_penalty = true, Δ0 = 2.0, Δ_bounds = (1e-4, 10.0)),
    )
    for (i_algo, make_algo) in enumerate(makers)
        # every step rejected (wrong-sign model): ρ < ρ₁ = 0 is stored although ΔJ is 0
        prob, x_ref, u_ref = _glob_lin_problem(set_dynamics_cache! = _glob_wrong_sign_cache!)
        algo = make_algo()
        sol = SCPLib.solve!(algo, prob, x_ref, u_ref; verbosity = verbosity, maxiter = 3)
        @test length(sol.info[:ρ]) == length(sol.info[:ΔL]) == length(sol.info[:step_kind]) == sol.n_iter == 3
        @test all(sol.info[:step_kind] .== :ratio)
        @test all(sol.info[:ΔL] .> 0)
        @test all(sol.info[:ρ] .< algo.rhos[1])
        @test all(sol.info[:ΔJ] .== 0.0)

        # restoration step from a convex-infeasible guess, then ratio steps: for an accepted ratio
        # step, ρ is the stored ΔJ over the stored ΔL
        prob, x_ref, u_ref = _glob_problem(_glob_cub!, (x, u) -> u[1, 1]^2; x2_eq = 1.0)
        algo = make_algo()
        sol = SCPLib.solve!(algo, prob, x_ref, u_ref; verbosity = verbosity, maxiter = 20)
        n = sol.n_iter
        @test sol.status == :Optimal
        @test n >= 2
        @test length(sol.info[:ρ]) == length(sol.info[:ΔL]) == length(sol.info[:step_kind]) == n
        @test sol.info[:step_kind][1] == :restoration
        accepted_ratio = findall((sol.info[:step_kind] .== :ratio) .& sol.info[:accept])
        @test !isempty(accepted_ratio)
        for i in accepted_ratio
            @test sol.info[:ρ][i] ≈ sol.info[:ΔJ][i] / sol.info[:ΔL][i]
        end

        # an `:unresolved` step at the trust-region ceiling is stored as the `:stationary` it becomes
        prob, x_ref, u_ref = _glob_problem(_glob_lin!, (x, u) -> 1e6 - x[1, 2]; x2_ub = 1.0)
        algo = i_algo == 1 ?
            SCPLib.SCvx(1, 2; w = 1e3, Δ0 = 1e-5, Δ_bounds = (1e-8, 1e-5)) :
            SCPLib.SCvxStar(1, 2; w0 = 1e2, l1_penalty = true, Δ0 = 1e-5, Δ_bounds = (1e-8, 1e-5))
        sol = SCPLib.solve!(algo, prob, x_ref, u_ref; verbosity = verbosity, maxiter = 3,
                            tol_tr_dual = 0.0, tol_opt = 1e-4)
        @test sol.info[:step_kind] == [:stationary]
        @test sol.info[:converged_by] == :null
        @test sol.info[:ΔL][1] > 0

        # nothing is stored without `store_iterates`
        prob, x_ref, u_ref = _glob_lin_problem()
        sol = SCPLib.solve!(make_algo(), prob, x_ref, u_ref; verbosity = verbosity, maxiter = 3,
                            store_iterates = false)
        @test isempty(sol.info[:ρ]) && isempty(sol.info[:ΔL]) && isempty(sol.info[:step_kind])
    end
end


@testset "SCP globalization" begin
    @testset "classify_step" begin test_classify_step() end
    @testset "restoration step (M2)" begin test_restoration_step() end
    @testset "TR collapse (M10)" begin test_tr_collapse() end
    @testset "rejected step at maxiter" begin test_rejected_step_at_maxiter() end
    @testset "stationary reference (M2/M10)" begin test_stationary_start() end
    @testset "no false convergence at tiny Δ (M10)" begin test_no_false_convergence_tiny_tr() end
    @testset "objective offset invariance" begin test_objective_offset() end
    @testset "model size constant (M4)" begin test_model_size_constant() end
    @testset "u trust region without nu (M9)" begin test_trust_region_control_without_nu() end
    @testset "trust-region dual test" begin test_trust_region_dual_bound() end
    @testset "small-step convergence (opt-in)" begin test_small_step_convergence() end
    @testset "step-size stopping test (opt-in)" begin test_step_tolerance() end
    @testset "ratio-test data in solution.info" begin test_ratio_test_info() end
end
