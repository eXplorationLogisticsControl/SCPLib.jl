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
    @test_throws ArgumentError SCPLib.SCvx(2, 4; trust_region_type = :state_dependent, tr_shape_bounds = (0.0, 1.0))
    @test_throws ArgumentError SCPLib.SCvx(2, 4; trust_region_type = :state_dependent, tr_shape_bounds = (1.0, Inf))
    @test_throws ArgumentError SCPLib.SCvx(2, 4; trust_region_type = :state_dependent, Δ_bounds = (0.0, 1.0))
    @test_throws ArgumentError SCPLib.SCvxStar(2, 4; trust_region_type = :state_dependent, Δ0 = NaN)
    @test_throws ArgumentError SCPLib.SCvxStar(2, 4; trust_region_type = :state_dependent, Δ0 = -1.0)
    @test_throws ArgumentError SCPLib.SCvxStar(2, 4; nu = 3, use_trustregion_control = true, tr_u_rows = [4])
    @test_logs (:warn, r"Δ0_u is ignored") SCPLib.SCvxStar(2, 4; trust_region_type = :state_dependent, Δ0_u = 0.3)
    @test_logs (:warn, r"tr_u_rows is ignored") SCPLib.SCvxStar(2, 4; tr_u_rows = [1])
    # settings that only matter in state-dependent mode are not checked in uniform mode (as on main)
    @test SCPLib.SCvxStar(2, 4; Δ_bounds = (0.0, 1.0)).Δ_bounds == (0.0, 1.0)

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

    # SCvxStar rejects the mode with forward-backward shooting at construction
    @test_throws ArgumentError SCPLib.SCvxStar(2, 4; trust_region_type = :state_dependent, shooting_method = :forwardbackward)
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

    # saturated ceiling: every radius at Δ_max although δ_s < δ_max. δ_s itself is kept (it is
    # above the effective upper end Δ_max / max(shape) = 0.5); a shrink starts from 0.5, so it
    # moves the radii at once
    prob.lincache.ν = zeros(5, 3)                           # shape = r_max = 10 everywhere
    algo_c = sdtr_algo(Δ0 = 1.0)
    SCPLib.set_trust_region_shape!(algo_c, prob)
    @test all(==(5.0), algo_c.tr.Δ)                         # same radii as with δ_s = 1
    @test SCPLib.effective_scale_bounds(algo_c) == (1e-3, 0.5)
    @test algo_c.tr.δ_s == 1.0 && algo_c.tr_u.δ_s == 1.0
    @test SCPLib.trust_region_at_ceiling(algo_c)
    @test !SCPLib.update_trust_region!(algo_c, :expand)
    @test algo_c.tr.δ_s == 1.0
    @test !SCPLib.trust_region_at_lower_bound(algo_c)
    @test SCPLib.update_trust_region!(algo_c, :shrink)
    @test all(==(2.5), algo_c.tr.Δ) && algo_c.tr.δ_s == 0.25

    # same with the SCvx* defaults (Δ_bounds = δ_bounds = (1e-10, 10), shape r_max = 1e3): the
    # first shrink after the shape is set must change the radii
    algo_d = SCPLib.SCvxStar(2, 4; trust_region_type = :state_dependent)
    SCPLib.set_trust_region_shape!(algo_d, prob)
    @test all(==(10.0), algo_d.tr.Δ)
    @test SCPLib.update_trust_region!(algo_d, :shrink)
    @test all(==(5.0), algo_d.tr.Δ)

    # saturated lower bound: every radius at Δ_min although δ_s > δ_min
    prob.lincache.ν = fill(1e6, 5, 3)                      # shape = r_min = 0.1 everywhere
    algo_l = sdtr_algo(Δ0 = 1.0, Δ_bounds = (0.2, 5.0))
    SCPLib.set_trust_region_shape!(algo_l, prob)
    @test all(==(0.2), filter(!isnan, algo_l.tr_u.Δ)) && all(==(0.2), algo_l.tr.Δ)
    @test algo_l.tr.δ_s == 1.0                              # kept, below the effective lower end 2.0
    @test SCPLib.effective_scale_bounds(algo_l)[1] == 2.0   # Δ_min / r_min
    @test SCPLib.trust_region_at_lower_bound(algo_l)
    @test !SCPLib.update_trust_region!(algo_l, :shrink)
    @test algo_l.tr.δ_s == 1.0
    @test !SCPLib.trust_region_at_ceiling(algo_l)
    @test SCPLib.update_trust_region!(algo_l, :expand)
    @test algo_l.tr.δ_s == 6.0 && all(algo_l.tr.Δ .≈ 0.6)     # from the effective lower end (alphas[2] = 3)

    # every δ_s in δ_bounds gives the same radii: δ_s is pinned and nothing moves
    prob.lincache.ν = zeros(5, 3)
    algo_p = sdtr_algo(Δ0 = 3.0, δ_bounds = (1.0, 10.0))     # Δ_max / r_max = 0.5 < δ_min
    SCPLib.set_trust_region_shape!(algo_p, prob)
    @test SCPLib.effective_scale_bounds(algo_p) == (1.0, 1.0) && algo_p.tr.δ_s == 3.0
    @test SCPLib.trust_region_at_ceiling(algo_p) && SCPLib.trust_region_at_lower_bound(algo_p)
    @test !SCPLib.update_trust_region!(algo_p, :shrink) && !SCPLib.update_trust_region!(algo_p, :expand)

    # δ_s carries over a shape change: a near-linear reference (shape r_max, every radius at
    # Δ_max) must not pull δ_s down for the next shape (SCvx* defaults, δ_s0 = 1)
    algo_k = SCPLib.SCvxStar(2, 4; nu = 3, use_trustregion_control = true, trust_region_type = :state_dependent)
    prob.lincache.ν = zeros(5, 3)
    SCPLib.set_trust_region_shape!(algo_k, prob)
    @test all(==(10.0), algo_k.tr.Δ) && algo_k.tr.δ_s == 1.0
    prob.lincache.ν = ones(5, 3)                            # shape ≡ 1
    SCPLib.set_trust_region_shape!(algo_k, prob)
    @test all(==(1.0), algo_k.tr.Δ) && all(==(1.0), algo_k.tr_u.Δ[:, 1:3])
    # ... while a shrink at the saturated shape still moves the radii and is kept
    prob.lincache.ν = zeros(5, 3)
    SCPLib.set_trust_region_shape!(algo_k, prob)
    @test SCPLib.update_trust_region!(algo_k, :shrink)
    @test algo_k.tr.δ_s == 1e-2 / 2 && all(==(5.0), algo_k.tr.Δ)   # from Δ_max / r_max = 1e-2
    prob.lincache.ν = ones(5, 3)
    SCPLib.set_trust_region_shape!(algo_k, prob)
    @test all(==(5e-3), algo_k.tr.Δ)

    # shape spread wider than Δ_max/Δ_min leaves a gap in δ_s where no radius moves: one update
    # keeps scaling across it (an identical subproblem would only be rejected again)
    prob.lincache.ν = [0.1 0.1 0.1; 10.0 10.0 10.0; ones(3, 3)]   # x shapes 10 and 0.1
    algo_g = SCPLib.SCvxStar(2, 4; trust_region_type = :state_dependent, Δ0 = 1.0, Δ_bounds = (0.5, 1.0),
                             δ_bounds = (1e-3, 10.0), tr_shape_bounds = (0.1, 10.0))
    SCPLib.set_trust_region_shape!(algo_g, prob)
    @test algo_g.tr.Δ ≈ [1.0 1.0 1.0 1.0; 0.5 0.5 0.5 0.5]
    @test SCPLib.update_trust_region!(algo_g, :shrink)
    @test algo_g.tr.δ_s == 0.0625                           # 1 -> 0.5 -> 0.25 -> 0.125 -> 0.0625
    @test algo_g.tr.Δ ≈ [0.625 0.625 0.625 0.625; 0.5 0.5 0.5 0.5]

    # only the control radii move: still a change, and δ_s is scaled once
    prob.lincache.ν = [zeros(2, 3); ones(3, 3)]              # x shape 10 (at Δ_max = 5), u shape 1
    algo_u = sdtr_algo(Δ0 = 1.0)
    SCPLib.set_trust_region_shape!(algo_u, prob)
    @test SCPLib.update_trust_region!(algo_u, :shrink)
    @test algo_u.tr.δ_s == 0.5
    @test all(==(5.0), algo_u.tr.Δ) && all(==(0.5), algo_u.tr_u.Δ[:, 1:3])

    # mixed: some radii saturated, others not -> neither predicate holds and expand changes radii
    prob.lincache.ν = copy(ν_SDTR)
    algo_m = sdtr_algo(Δ0 = 1.0)
    SCPLib.set_trust_region_shape!(algo_m, prob)
    @test !SCPLib.trust_region_at_ceiling(algo_m) && !SCPLib.trust_region_at_lower_bound(algo_m)
    @test SCPLib.update_trust_region!(algo_m, :expand)

    # a control trust region that is built lazily is shaped too (no reliance on call order)
    algo_lz = SCPLib.SCvxStar(2, 4; trust_region_type = :state_dependent, use_trustregion_control = true,
                              tr_u_rows = [2], tr_shape_bounds = (0.1, 10.0))
    @test isnothing(algo_lz.tr_u)
    SCPLib.set_trust_region_shape!(algo_lz, prob)
    @test algo_lz.tr_u.Δ_type == :StateDependent
    @test all(isnan, algo_lz.tr_u.Δ[[1, 3], :]) && all(isnan, algo_lz.tr_u.Δ[:, 4])
    @test algo_lz.tr_u.shape[2, 1:3] ≈ [1/7, 1/7, 1/7]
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

    ceil_x = clamp.(10.0 .* algo.tr.shape, 1e-6, 5.0)       # δ_max = 10 (= effective upper end here)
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

    # out-of-range rows (nu only known at the solve)
    algo3 = SCPLib.SCvxStar(2, 4; use_trustregion_control = true, tr_u_rows = [4])
    SCPLib.ensure_trust_region_control!(algo3, prob)
    @test_throws ArgumentError SCPLib.mask_unused_control_trust_region!(algo3, prob)

    # a user Matrix Δ0_u is not modified by the mask
    M = fill(0.1, 3, 4)
    algo4 = SCPLib.SCvxStar(2, 4; nu = 3, use_trustregion_control = true, Δ0_u = M, tr_u_rows = [1])
    SCPLib.mask_unused_control_trust_region!(algo4, prob)
    @test all(isnan, algo4.tr_u.Δ[2:3, :]) && all(==(0.1), M)
end


@testset "State-dependent trust region (unit)" begin
    test_sdtr_construction()
    test_sdtr_shape()
    test_sdtr_update()
    test_sdtr_dual_bound()
    test_sdtr_uniform_control_rows()
end
