"""Unit tests of the state-dependent trust region (no SCP solve)"""

using Clarabel
using JuMP
using LinearAlgebra
using OrdinaryDiffEq
using Test

if !@isdefined SCPLib
    include(joinpath(@__DIR__, "../src/SCPLib.jl"))
end


struct ParamsSDTR
    a::Float64
end

function eom_sdtr!(dx, x, pu, t)
    dx[1] = pu.u[2] * x[2]
    dx[2] = pu.u[2] * (-pu.params.a * sin(x[1]) + pu.u[1] + 0.1 * pu.u[3])
    return
end


"""nx = 2, nu = 3, N = 4 problem; returns (prob, x_ref, u_ref)"""
function sdtr_problem(; N::Int = 4)
    times = collect(LinRange(0.0, 1.0, N))
    x_ref = [collect(LinRange(0.0, 1.0, N))'; 0.3 * ones(1, N)]
    u_ref = [0.1 * ones(1, N - 1); ones(1, N - 1); zeros(1, N - 1)]
    prob = SCPLib.ContinuousProblem(Clarabel.Optimizer, eom_sdtr!, ParamsSDTR(1.0), (x, u) -> 0.0,
                                    times, x_ref, u_ref)
    set_silent(prob.model)
    return prob, x_ref, u_ref
end


# ν for (nx, nu, N) = (2, 3, 4): rows x1, x2, u1, u2, u3; columns = segments
const ν_SDTR = [0.5  2.0   0.0;
                4.0  Inf   0.05;
                1.0  0.25  3.0;
                7.0  7.0   7.0;
                0.0  100.0 2.0]

function sdtr_algo(; kwargs...)
    return SCPLib.SCvxStar(2, 4; nu = 3, use_trustregion_control = true, trust_region_type = :state_dependent,
                           Δ0 = 0.5, Δ_bounds = (1e-6, 5.0), δ_bounds = (1e-3, 10.0),
                           tr_shape_bounds = (0.1, 10.0), kwargs...)
end


function test_sdtr_construction()
    # state-dependent defaults: Δ0 is δ_s (default 1.0), δ_bounds defaults to Δ_bounds
    algo = SCPLib.SCvxStar(2, 4; trust_region_type = :state_dependent)
    @test SCPLib.state_dependent_trust_region(algo)
    @test algo.tr.Δ_type == :StateDependent
    @test algo.tr.δ_s == 1.0
    @test algo.δ_bounds == algo.Δ_bounds
    @test algo.tr_shape_bounds == (1e-3, 1e3)
    @test all(==(1.0), algo.tr.Δ) && all(==(1.0), algo.tr.shape)
    @test isnothing(algo.tr_u)

    algo = sdtr_algo()
    @test algo.tr.δ_s == 0.5 && algo.tr_u.δ_s == 0.5
    @test algo.tr_u.Δ_type == :StateDependent
    @test size(algo.tr_u.Δ) == (3, 4)

    # SCvx gets the same settings
    algo_scvx = SCPLib.SCvx(2, 4; trust_region_type = :state_dependent, Δ0 = 0.2, nu = 3,
                            use_trustregion_control = true, δ_bounds = (1e-2, 2.0))
    @test algo_scvx.tr.δ_s == 0.2 && algo_scvx.tr_u.δ_s == 0.2 && algo_scvx.δ_bounds == (1e-2, 2.0)

    # invalid settings
    @test_throws ArgumentError SCPLib.SCvxStar(2, 4; trust_region_type = :state_dependent, Δ0 = [0.1, 0.2])
    @test_throws ArgumentError SCPLib.SCvxStar(2, 4; trust_region_type = :state_dependent, Δ0 = ones(2, 4))
    @test_throws ArgumentError SCPLib.SCvxStar(2, 4; trust_region_type = :foo)
    @test_throws ArgumentError SCPLib.SCvx(2, 4; trust_region_type = :state_dependent, δ_bounds = (1.0, 0.1))
    @test_throws ArgumentError SCPLib.SCvx(2, 4; tr_shape_bounds = (0.0, 1.0))
    @test_logs (:warn, r"Δ0_u is ignored") SCPLib.SCvxStar(2, 4; trust_region_type = :state_dependent, Δ0_u = 0.3)

    # uniform defaults are unchanged
    for algo_u in (SCPLib.SCvxStar(2, 4; nu = 3, use_trustregion_control = true),
                   SCPLib.SCvx(2, 4; nu = 3, use_trustregion_control = true))
        @test !SCPLib.state_dependent_trust_region(algo_u)
        @test algo_u.tr.Δ_type == :Uniform && all(==(0.05), algo_u.tr.Δ)
        @test algo_u.Δ0_u == 0.1 && all(==(0.1), algo_u.tr_u.Δ)
        @test algo_u.δ_bounds == algo_u.Δ_bounds
        @test isnan(algo_u.tr.δ_s) && all(==(1.0), algo_u.tr.shape)
    end
    @test SCPLib.SCvxStar(2, 4; Δ0 = [0.1, 0.2]).tr.Δ_type == :NodeDependent
    @test SCPLib.SCvxStar(2, 4; Δ0 = ones(2, 4)).tr.Δ_type == :Independent

    # the control trust-region built at the first solve follows the mode and shares δ_s
    prob, _, _ = sdtr_problem()
    algo = SCPLib.SCvxStar(2, 4; trust_region_type = :state_dependent, Δ0 = 0.7, use_trustregion_control = true)
    @test isnothing(algo.tr_u)
    SCPLib.ensure_trust_region_control!(algo, prob)
    @test algo.tr_u.Δ_type == :StateDependent && algo.tr_u.δ_s == 0.7 && all(==(0.7), algo.tr_u.Δ)

    # show prints the mode
    out = mktemp() do path, io
        redirect_stdout(io) do
            show(stdout, algo); show(stdout, algo.tr); show(stdout, algo_scvx)
        end
        close(io)
        read(path, String)
    end
    @test occursin("state-dependent", out) && occursin("δ_s", out)

    # `solve!` does not support the mode yet (step 4)
    @test_throws ErrorException SCPLib.solve!(algo, prob, zeros(2, 4), zeros(3, 3); verbosity = 0)
end


function test_sdtr_shape()
    prob, _, _ = sdtr_problem()
    algo = sdtr_algo(tr_u_rows = [1, 3])
    SCPLib.mask_unused_control_trust_region!(algo, prob)
    @test all(isnan, algo.tr_u.Δ[2, :]) && all(isnan, algo.tr_u.shape[2, :])

    # ν missing or stale
    @test_throws ErrorException SCPLib.set_trust_region_shape!(algo, prob)
    prob.lincache.ν = copy(ν_SDTR); prob.lincache.ν[3, 2] = NaN
    @test_throws ErrorException SCPLib.set_trust_region_shape!(algo, prob)

    prob.lincache.ν = copy(ν_SDTR)
    Δ_before = algo.tr.Δ
    @test_logs (:warn, r"ν = Inf") match_mode = :any SCPLib.set_trust_region_shape!(algo, prob)
    # x: 1/ν clamped to (0.1, 10); Inf -> r_min, 0 -> r_max, node N copies node N-1
    @test algo.tr.shape ≈ [2.0  0.5 10.0 10.0;
                           0.25 0.1 10.0 10.0]
    @test algo.tr.Δ ≈ clamp.(0.5 .* algo.tr.shape, 1e-6, 5.0)
    @test algo.tr.Δ !== Δ_before
    # u: masked row 2 and column N are unused (NaN)
    shape_u = algo.tr_u.shape
    @test shape_u[1, 1:3] ≈ [1.0, 4.0, 1/3]
    @test shape_u[3, 1:3] ≈ [10.0, 0.1, 0.5]
    @test all(isnan, shape_u[2, :]) && all(isnan, shape_u[:, 4])
    @test isequal(algo.tr_u.Δ, clamp.(0.5 .* shape_u, 1e-6, 5.0))
    @test algo.tr_u.δ_s == algo.tr.δ_s

    # without the row mask every control row is shaped
    algo_all = sdtr_algo()
    SCPLib.set_trust_region_shape!(algo_all, prob)
    @test algo_all.tr_u.shape[2, 1:3] ≈ [1/7, 1/7, 1/7]

    # negative ν is an error; other modes are a no-op; other problem types are rejected
    prob.lincache.ν[1, 1] = -1.0
    @test_throws ErrorException SCPLib.set_trust_region_shape!(sdtr_algo(), prob)
    prob.lincache.ν = copy(ν_SDTR)
    algo_u = SCPLib.SCvxStar(2, 4)
    Δu = algo_u.tr.Δ
    SCPLib.set_trust_region_shape!(algo_u, prob)
    @test algo_u.tr.Δ === Δu
    prob.shooting_method = :forwardbackward
    @test_throws ErrorException SCPLib.set_trust_region_shape!(sdtr_algo(), prob)
    prob.shooting_method = :multiple
end


function test_sdtr_update()
    prob, _, _ = sdtr_problem()
    prob.lincache.ν = copy(ν_SDTR)
    algo = sdtr_algo(tr_u_rows = [1, 3])            # alphas = (2, 3)
    SCPLib.mask_unused_control_trust_region!(algo, prob)
    SCPLib.set_trust_region_shape!(algo, prob)

    # shrink / expand scale δ_s, shared by x and u, and allocate new radii
    Δ0, Δu0 = algo.tr.Δ, algo.tr_u.Δ
    @test SCPLib.update_trust_region!(algo, :shrink)
    @test algo.tr.δ_s == 0.25 && algo.tr_u.δ_s == 0.25
    @test algo.tr.Δ ≈ clamp.(0.25 .* algo.tr.shape, 1e-6, 5.0)
    @test isequal(algo.tr_u.Δ, clamp.(0.25 .* algo.tr_u.shape, 1e-6, 5.0))
    @test algo.tr.Δ !== Δ0 && algo.tr_u.Δ !== Δu0
    @test SCPLib.update_trust_region!(algo, :expand)
    @test algo.tr.δ_s ≈ 0.75
    Δk = algo.tr.Δ
    @test !SCPLib.update_trust_region!(algo, :keep)
    @test algo.tr.Δ === Δk

    # δ_s is clamped to δ_bounds = (1e-3, 10)
    SCPLib.set_trust_region_scale!(algo, 9.0)
    @test !SCPLib.trust_region_at_ceiling(algo)
    SCPLib.update_trust_region!(algo, :expand)
    @test algo.tr.δ_s == 10.0
    @test SCPLib.trust_region_at_ceiling(algo)
    @test !SCPLib.update_trust_region!(algo, :expand)       # nothing moves
    SCPLib.set_trust_region_scale!(algo, 1.5e-3)
    @test !SCPLib.trust_region_at_lower_bound(algo)
    SCPLib.update_trust_region!(algo, :shrink)
    @test algo.tr.δ_s == 1e-3
    @test SCPLib.trust_region_at_lower_bound(algo)
    @test !SCPLib.update_trust_region!(algo, :shrink)

    # clamp_trust_region! clamps δ_s and recomputes the radii
    SCPLib.set_trust_region_scale!(algo, 50.0)
    SCPLib.clamp_trust_region!(algo)
    @test algo.tr.δ_s == 10.0 && algo.tr_u.δ_s == 10.0
    @test algo.tr.Δ ≈ clamp.(10.0 .* algo.tr.shape, 1e-6, 5.0)
    SCPLib.set_trust_region_scale!(algo, 1e-6)
    SCPLib.clamp_trust_region!(algo)
    @test algo.tr.δ_s == 1e-3

    # saturated ceiling: every radius at Δ_max although δ_s < δ_max ("or" clause)
    prob.lincache.ν = zeros(5, 3)                           # shape = r_max = 10 everywhere
    algo_c = sdtr_algo(Δ0 = 1.0)
    SCPLib.set_trust_region_shape!(algo_c, prob)
    @test all(==(5.0), algo_c.tr.Δ) && algo_c.tr.δ_s < algo_c.δ_bounds[2]
    @test SCPLib.trust_region_at_ceiling(algo_c)
    @test !SCPLib.update_trust_region!(algo_c, :expand)     # δ_s moves, no radius does
    @test algo_c.tr.δ_s == 3.0
    @test !SCPLib.trust_region_at_lower_bound(algo_c)

    # saturated lower bound: every radius at Δ_min although δ_s > δ_min
    prob.lincache.ν = fill(1e6, 5, 3)                      # shape = r_min = 0.1 everywhere
    algo_l = sdtr_algo(Δ0 = 1.0, Δ_bounds = (0.2, 5.0))
    SCPLib.set_trust_region_shape!(algo_l, prob)
    @test all(==(0.2), filter(!isnan, algo_l.tr_u.Δ)) && all(==(0.2), algo_l.tr.Δ)
    @test algo_l.tr.δ_s > algo_l.δ_bounds[1]
    @test SCPLib.trust_region_at_lower_bound(algo_l)
    @test !SCPLib.update_trust_region!(algo_l, :shrink)
    @test !SCPLib.trust_region_at_ceiling(algo_l)

    # mixed: some radii saturated, others not -> neither predicate holds and expand changes radii
    prob.lincache.ν = copy(ν_SDTR)
    algo_m = sdtr_algo(Δ0 = 1.0)
    SCPLib.set_trust_region_shape!(algo_m, prob)
    @test !SCPLib.trust_region_at_ceiling(algo_m) && !SCPLib.trust_region_at_lower_bound(algo_m)
    @test SCPLib.update_trust_region!(algo_m, :expand)
end


function test_sdtr_dual_bound()
    prob, x_ref, u_ref = sdtr_problem()
    prob.lincache.ν = copy(ν_SDTR)
    algo = sdtr_algo(tr_u_rows = [1, 3])
    SCPLib.mask_unused_control_trust_region!(algo, prob)
    SCPLib.set_trust_region_shape!(algo, prob)
    SCPLib.set_trust_region_constraints!(algo, prob, x_ref, u_ref)

    # only the selected control rows are constrained
    cons = prob.model[:constraint_trust_region_u_ub]
    @test length(cons) == 2 * (prob.N - 1)
    @test Set(i for (k, i) in eachindex(cons)) == Set([1, 3])

    # maximize every bounded variable: each ub multiplier is 1, so the bound is Σ (ceiling - Δ)
    x, u = prob.model[:x], prob.model[:u]
    @objective(prob.model, Min, -sum(x) - sum(u[[1, 3], :]))
    optimize!(prob.model)
    @test termination_status(prob.model) == OPTIMAL
    @test value.(x) ≈ x_ref .+ algo.tr.Δ atol = 1e-7
    @test value.(u[[1, 3], :]) ≈ u_ref[[1, 3], :] .+ algo.tr_u.Δ[[1, 3], 1:3] atol = 1e-7

    ceil_x = clamp.(10.0 .* algo.tr.shape, 1e-6, 5.0)       # δ_max = 10
    ceil_u = clamp.(10.0 .* algo.tr_u.shape, 1e-6, 5.0)
    @test SCPLib.trust_region_ceiling(algo, algo.tr) ≈ ceil_x
    expected = sum(ceil_x .- algo.tr.Δ) + sum((ceil_u .- algo.tr_u.Δ)[[1, 3], 1:3])
    @test expected > 0
    @test SCPLib.trust_region_dual_bound(algo, prob) ≈ expected rtol = 1e-6

    # the step is on the boundary of the bounded rows; the free row 2 does not count
    @test SCPLib.trust_region_active(algo, value.(x), value.(u), x_ref, u_ref)
end


function test_sdtr_uniform_control_rows()
    # tr_u_rows also works in uniform mode: unused rows are NaN and unconstrained
    prob, x_ref, u_ref = sdtr_problem()
    algo = SCPLib.SCvxStar(2, 4; nu = 3, use_trustregion_control = true, tr_u_rows = [2])
    SCPLib.mask_unused_control_trust_region!(algo, prob)
    @test all(isnan, algo.tr_u.Δ[[1, 3], :]) && all(==(0.1), algo.tr_u.Δ[2, :])
    @test SCPLib.update_trust_region!(algo, :shrink)
    @test all(isnan, algo.tr_u.Δ[[1, 3], :]) && all(==(0.05), algo.tr_u.Δ[2, :])
    SCPLib.clamp_trust_region!(algo)
    @test all(isnan, algo.tr_u.Δ[[1, 3], :])
    SCPLib.set_trust_region_constraints!(algo, prob, x_ref, u_ref)
    @test Set(i for (k, i) in eachindex(prob.model[:constraint_trust_region_u_lb])) == Set([2])

    # without a mask the constraints keep their node-indexed form
    prob2, x2, u2 = sdtr_problem()
    algo2 = SCPLib.SCvxStar(2, 4; nu = 3, use_trustregion_control = true)
    SCPLib.mask_unused_control_trust_region!(algo2, prob2)
    SCPLib.set_trust_region_constraints!(algo2, prob2, x2, u2)
    @test length(prob2.model[:constraint_trust_region_u_lb]) == prob2.N - 1

    # out-of-range rows
    algo3 = SCPLib.SCvxStar(2, 4; nu = 3, use_trustregion_control = true, tr_u_rows = [4])
    @test_throws ArgumentError SCPLib.mask_unused_control_trust_region!(algo3, prob)
end


@testset "State-dependent trust region (unit)" begin
    test_sdtr_construction()
    test_sdtr_shape()
    test_sdtr_update()
    test_sdtr_dual_bound()
    test_sdtr_uniform_control_rows()
end
