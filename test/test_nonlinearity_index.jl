"""Test the nonlinearity index (Bernardini et al. 2024, Eq. (28)) and the separate STT pass"""

using Clarabel
using JuMP
using LinearAlgebra
using OrdinaryDiffEq
using Test

if !@isdefined SCPLib
    include(joinpath(@__DIR__, "../src/SCPLib.jl"))
end


struct ParamsNLI
    a::Float64
end


# scalar ẋ = u x: x(T) = x0 exp(uT), so with z = [x0, u]
#   Φ = [e, x0 T e],  Ψ_x0x0 = 0,  Ψ_x0u = T e,  Ψ_uu = x0 T² e  (e = exp(uT))
#   ν_x0 = T,  ν_u = (1 + |x0| T) / |x0|
function eom_nli_scalar!(dx, x, pu, t)
    dx[1] = pu.u[1] * x[1]
    return
end

# linear: ẋ = A x + B u with an unused second control
function eom_nli_linear!(dx, x, pu, t)
    a = pu.params.a
    dx[1] = x[2]
    dx[2] = -a * x[1] + pu.u[1]
    return
end

# time-dependent forcing, to check that each segment is integrated over its own (t_k, t_k+1)
function eom_nli_timedep!(dx, x, pu, t)
    dx[1] = x[2]
    dx[2] = -sin(x[1]) * (1 + 0.5 * cos(3t)) + pu.u[1] * x[1]
    return
end

# finite-time blow-up (x' = x², x(0) = 10 blows up at t = 0.1)
function eom_nli_blowup!(dx, x, pu, t)
    dx[1] = x[1]^2 + pu.u[1]
    return
end

# time-dilated pendulum, u = [a, σ]
function eom_nli_pendulum!(dx, x, pu, t)
    a, σ = pu.u[1], pu.u[2]
    dx[1] = σ * x[2]
    dx[2] = σ * (-pu.params.a * sin(x[1]) + 0.5a)
    return
end


function nli_problem(eom!, x_ref, u_ref, times; kwargs...)
    return SCPLib.ContinuousProblem(
        Clarabel.Optimizer, eom!, ParamsNLI(1.0), (x, u) -> 0.0, times, x_ref, u_ref;
        ode_method = Vern7(), ode_reltol = 1e-12, ode_abstol = 1e-12,
        stt_reltol = 1e-12, stt_abstol = 1e-12, kwargs...,
    )
end


function test_nonlinearity_index_pure()
    # hand-computed: nx = 2, n = 3
    Φ = [1.0 -2.0 0.0;
         3.0  0.0 0.0]
    Ψ = zeros(2, 3, 3)
    Ψ[1, 1, 1] = 2.0; Ψ[2, 1, 2] = -1.0; Ψ[2, 2, 1] = -1.0      # symmetric in (j, l)
    Ψ[1, 3, 3] = 0.5                                            # column 3: Φ = 0, Ψ ≠ 0
    ν = SCPLib.nonlinearity_index(Φ, Ψ)
    @test ν[1] ≈ (2.0 + 1.0) / 4.0
    @test ν[2] ≈ 1.0 / 2.0
    @test ν[3] == Inf                       # x/0
    @test !any(isnan, ν)

    # 0/0: a variable that does not enter the segment
    Ψ[1, 3, 3] = 0.0
    ν = SCPLib.nonlinearity_index(Φ, Ψ)
    @test ν[3] == 0.0

    # linear map: ν = 0
    @test SCPLib.nonlinearity_index(Φ, zeros(2, 3, 3)) == zeros(3)

    # non-finite input is an error, never a NaN in ν
    Φn = copy(Φ); Φn[1, 1] = NaN
    @test_throws ArgumentError SCPLib.nonlinearity_index(Φn, Ψ)
    Ψn = copy(Ψ); Ψn[2, 2, 2] = Inf
    @test_throws ArgumentError SCPLib.nonlinearity_index(Φ, Ψn)
    @test_throws AssertionError SCPLib.nonlinearity_index(Φ, zeros(2, 2, 3))
end


function test_nonlinearity_index_scalar_analytic()
    N = 4
    times = collect(LinRange(0.0, 1.5, N))
    x_ref = [0.8 1.1 -0.6 2.0]
    u_ref = [0.3 -0.4 0.7]
    prob = nli_problem(eom_nli_scalar!, x_ref, u_ref, times)
    @test isnothing(prob.lincache.ν)
    ν = SCPLib.set_nonlinearity_index!(prob, x_ref, u_ref)
    @test ν === prob.lincache.ν
    @test size(ν) == (2, N - 1)
    for k in 1:N-1
        T = times[k+1] - times[k]
        x0 = abs(x_ref[1, k])
        @test ν[1, k] ≈ T rtol = 1e-9
        @test ν[2, k] ≈ (1 + x0 * T) / x0 rtol = 1e-9
    end

    # x0 = 0: ∂x/∂u = 0 but ∂²x/∂u∂x0 ≠ 0, so ν_u = Inf (not NaN)
    x_ref0 = [0.0 1.1 -0.6 2.0]
    ν0 = SCPLib.set_nonlinearity_index!(prob, x_ref0, u_ref)
    @test ν0[2, 1] == Inf
    @test isfinite(ν0[1, 1])
    @test !any(isnan, ν0)
end


function test_nonlinearity_index_linear()
    N = 5
    times = collect(LinRange(0.0, 2.0, N))
    x_ref = randn(2, N)
    u_ref = randn(2, N - 1)
    prob = nli_problem(eom_nli_linear!, x_ref, u_ref, times)
    ν = SCPLib.set_nonlinearity_index!(prob, x_ref, u_ref)
    @test all(abs.(ν) .<= 1e-10)                       # Ψ ≡ 0 (up to the integrator)
    @test all(ν[4, :] .== 0.0)                         # unused control: exactly 0/0 → 0
end


function test_nonlinearity_index_pendulum()
    N = 6
    times = collect(LinRange(0.0, 1.0, N))
    x_ref = [collect(LinRange(0.0, π, N))'; 0.2 * ones(1, N)]
    u_ref = [0.3 * ones(1, N - 1); 5π * ones(1, N - 1)]
    u_bias = zeros(2, N); u_bias[1, :] .= 0.1
    prob = nli_problem(eom_nli_pendulum!, x_ref, u_ref, times; u_bias = u_bias)
    ν = SCPLib.set_nonlinearity_index!(prob, x_ref, u_ref)

    # each column equals Eq. (28) evaluated on the nested-AD oracle, with the biased control
    for k in 1:N-1
        u_k = u_ref[:, k] + u_bias[:, k]
        _, Φo, Ψo = SCPLib.get_stt_adode(eom_nli_pendulum!, x_ref[:, k], u_k, (times[k], times[k+1]),
                                         SCPLib.dynamics_input(ParamsNLI(1.0), u_k), Vern7();
                                         reltol = 1e-12, abstol = 1e-12)
        @test ν[:, k] ≈ SCPLib.nonlinearity_index(Φo, Ψo) rtol = 1e-7
    end

    # the separate STT pass does not touch the first-order linearization
    SCPLib.set_dynamics_cache!(prob, x_ref, u_ref)
    Φ_A, Φ_B, Φ_c = copy(prob.lincache.Φ_A), copy(prob.lincache.Φ_B), copy(prob.lincache.Φ_c)
    SCPLib.set_nonlinearity_index!(prob, x_ref, u_ref)
    @test prob.lincache.Φ_A == Φ_A && prob.lincache.Φ_B == Φ_B && prob.lincache.Φ_c == Φ_c

    # threaded ensemble gives the same ν
    prob_thr = nli_problem(eom_nli_pendulum!, x_ref, u_ref, times; u_bias = u_bias,
                           ode_ensemble_method = SciMLBase.EnsembleThreads())
    @test SCPLib.set_nonlinearity_index!(prob_thr, x_ref, u_ref) ≈ ν rtol = 1e-12

    # STT tolerances default to max(ode tolerance, 1e-8), and a user eom_stt! is used as given
    prob_def = SCPLib.ContinuousProblem(Clarabel.Optimizer, eom_nli_pendulum!, ParamsNLI(1.0), (x, u) -> 0.0,
                                        times, x_ref, u_ref)
    @test prob_def.stt_reltol == 1e-8 && prob_def.stt_abstol == 1e-8
    @test isnothing(prob_def.eom_stt!)
    SCPLib.set_nonlinearity_index!(prob_def, x_ref, u_ref)
    @test !isnothing(prob_def.eom_stt!)                 # built lazily
    eom_stt_user! = SCPLib.get_continuous_stt_eom(eom_nli_pendulum!, 2, 2)
    prob_user = nli_problem(eom_nli_pendulum!, x_ref, u_ref, times; u_bias = u_bias, eom_stt! = eom_stt_user!)
    @test prob_user.eom_stt! === eom_stt_user!
    @test SCPLib.set_nonlinearity_index!(prob_user, x_ref, u_ref) ≈ ν rtol = 1e-12
end


function test_nonlinearity_index_timedep_tolerances()
    # non-uniform mesh, time-dependent eom: each column matches the oracle on its own interval
    times = [0.0, 0.15, 0.6, 0.7, 1.4]
    N = length(times)
    x_ref = [0.3 -0.2 0.5 0.1 0.0; -0.2 0.4 0.0 0.3 0.1]
    u_ref = [0.7 -0.3 0.2 0.5]
    prob = nli_problem(eom_nli_timedep!, x_ref, u_ref, times)
    ν = SCPLib.set_nonlinearity_index!(prob, x_ref, u_ref)
    for k in 1:N-1
        _, Φo, Ψo = SCPLib.get_stt_adode(eom_nli_timedep!, x_ref[:, k], u_ref[:, k], (times[k], times[k+1]),
                                         SCPLib.dynamics_input(ParamsNLI(1.0), u_ref[:, k]), Vern7();
                                         reltol = 1e-12, abstol = 1e-12)
        @test ν[:, k] ≈ SCPLib.nonlinearity_index(Φo, Ψo) rtol = 1e-8
    end

    # the STT pass uses stt_reltol/stt_abstol, not the first-order tolerances
    kw = (; ode_method = Tsit5())
    tight = SCPLib.set_nonlinearity_index!(nli_problem(eom_nli_timedep!, x_ref, u_ref, times; kw...), x_ref, u_ref)
    loose_stt = SCPLib.set_nonlinearity_index!(
        nli_problem(eom_nli_timedep!, x_ref, u_ref, times; kw..., stt_reltol = 1e-3, stt_abstol = 1e-3), x_ref, u_ref)
    loose_ode = SCPLib.set_nonlinearity_index!(
        nli_problem(eom_nli_timedep!, x_ref, u_ref, times; kw..., ode_reltol = 1e-3, ode_abstol = 1e-3), x_ref, u_ref)
    @test norm(loose_stt - tight) > 1e-8
    @test loose_ode == tight

    # a failed STT segment is an error, not a silently wrong ν
    prob_b = nli_problem(eom_nli_blowup!, [10.0 0.0], [0.0;;], [0.0, 1.0])
    @test_throws ErrorException SCPLib.set_nonlinearity_index!(prob_b, [10.0 0.0], [0.0;;])
end


function test_nonlinearity_index_lifecycle()
    N = 5
    times = collect(LinRange(0.0, 1.0, N))
    x_ref = [collect(LinRange(0.0, π, N))'; 0.2 * ones(1, N)]
    u_ref = [0.3 * ones(1, N - 1); 5π * ones(1, N - 1)]

    # flag off (default): no STT pass
    prob = nli_problem(eom_nli_pendulum!, x_ref, u_ref, times)
    @test prob.compute_nonlinearity_index == false
    SCPLib.set_linearized_constraints!(prob, x_ref, u_ref)
    @test isnothing(prob.lincache.ν)

    # flag on: ν is computed together with the linearization
    SCPLib.reset_solver_model!(prob)
    prob.compute_nonlinearity_index = true
    SCPLib.set_linearized_constraints!(prob, x_ref, u_ref)
    @test size(prob.lincache.ν) == (4, N - 1)
    @test all(isfinite, prob.lincache.ν)
    @test prob.lincache.ν ≈ SCPLib.set_nonlinearity_index!(prob, x_ref, u_ref)

    # a user `set_dynamics_cache!` override still gets ν
    SCPLib.reset_solver_model!(prob)
    prob.set_dynamics_cache! = (p, x, u) -> SCPLib.set_dynamics_cache!(p, x, u)
    fill!(prob.lincache.ν, -1.0)
    SCPLib.set_linearized_constraints!(prob, x_ref, u_ref)
    @test all(isfinite, prob.lincache.ν) && all(prob.lincache.ν .>= 0)

    # a full `set_linearized_constraints!` override that does not refresh ν leaves it stale (NaN)
    function lin_override(p, x, u)
        g = SCPLib.set_dynamics_cache!(p, x, u)
        @constraint(p.model, constraint_dynamics[k in 1:p.N-1],
            p.model[:x][:, k+1] - (p.lincache.Φ_A[:, :, k] * p.model[:x][:, k] +
                                   p.lincache.Φ_B[:, :, k] * p.model[:u][:, k] + p.lincache.Φ_c[:, k]) ==
            p.model[:ξ_dyn][:, k])
        return g, nothing, nothing
    end
    # (start from a valid ν, so that the stale marker must overwrite it)
    prob2 = nli_problem(eom_nli_pendulum!, x_ref, u_ref, times; set_linearized_constraints! = lin_override)
    SCPLib.set_nonlinearity_index!(prob2, x_ref, u_ref)
    @test all(isfinite, prob2.lincache.ν)
    prob2.compute_nonlinearity_index = true
    SCPLib.set_linearized_constraints!(prob2, x_ref, u_ref)
    @test all(isnan, prob2.lincache.ν)

    # ... and one that calls the public hook refreshes it
    function lin_override_ν(p, x, u)
        out = lin_override(p, x, u)
        SCPLib.set_nonlinearity_index!(p, x, u)
        return out
    end
    prob3 = nli_problem(eom_nli_pendulum!, x_ref, u_ref, times; set_linearized_constraints! = lin_override_ν)
    prob3.compute_nonlinearity_index = true
    SCPLib.set_linearized_constraints!(prob3, x_ref, u_ref)
    @test all(isfinite, prob3.lincache.ν)
end


@testset "Nonlinearity index" begin
    test_nonlinearity_index_pure()
    test_nonlinearity_index_scalar_analytic()
    test_nonlinearity_index_linear()
    test_nonlinearity_index_pendulum()
    test_nonlinearity_index_timedep_tolerances()
    test_nonlinearity_index_lifecycle()
end
