"""Test STT variational equations against the nested-AD oracle and the STM propagation"""

using DiffResults
using ForwardDiff
using LinearAlgebra
using OrdinaryDiffEq
using Test

if !@isdefined SCPLib
    include(joinpath(@__DIR__, "../src/SCPLib.jl"))
end
if !@isdefined verbosity
    verbosity = 0
end


struct PendulumParams_stt
    gl::Float64
end


# Time-dilated pendulum with a thrust angle: x = [θ, ψ], u = [β, σ, a] (nx = 2 ≠ nu = 3).
# The control enters through cos(β) and products with σ, so every block of F_yy
# (xx, xu, uu, including the σ cross terms) is non-zero.
function pendulum_stt!(dx, x, pu, t)
    gl = pu.params.gl
    β, σ, a = pu.u[1], pu.u[2], pu.u[3]
    dx[1] = σ * x[2]
    dx[2] = σ * (-gl * sin(x[1]) + a * cos(β))
    return
end

function pendulum_stt(x, pu, t)
    gl = pu.params.gl
    β, σ, a = pu.u[1], pu.u[2], pu.u[3]
    return [σ * x[2], σ * (-gl * sin(x[1]) + a * cos(β))]
end


struct CR3BPParams_stt
    μ::Float64
end


# CR3BP with a state-dependent control factor (nx = 6, nu = 3)
function cr3bp_stt!(drv, rv, pu, t)
    μ, u = pu.params.μ, pu.u
    x, y, z = rv[1], rv[2], rv[3]
    vx, vy, vz = rv[4], rv[5], rv[6]
    r1 = sqrt((x + μ)^2 + y^2 + z^2)
    r2 = sqrt((x - 1 + μ)^2 + y^2 + z^2)
    drv[1] = vx
    drv[2] = vy
    drv[3] = vz
    drv[4] =  2vy + x - ((1 - μ) / r1^3) * (μ + x) + (μ / r2^3) * (1 - μ - x) + (1 + x^2) * u[1]
    drv[5] = -2vx + y - ((1 - μ) / r1^3) * y - (μ / r2^3) * y + (1 + x^2) * u[2]
    drv[6] = -((1 - μ) / r1^3) * z - (μ / r2^3) * z + (1 + x^2) * u[3]
    return
end


"""Propagate the STT equations over `tspan` and unpack (x, Φ, Ψ)"""
function propagate_stt(eom, x0, u0, phys, tspan; ode_kwargs...)
    nx, nu = length(x0), length(u0)
    eom_stt! = SCPLib.get_continuous_stt_eom(eom, nx, nu)
    y0 = SCPLib.init_continuous_stt_state(x0, nx, nu)
    sol = solve(ODEProblem(eom_stt!, y0, tspan, SCPLib.dynamics_input(phys, u0)), Vern7(); ode_kwargs...)
    return SCPLib.unpack_continuous_stt_state(sol.u[end], nx, nu)
end


function test_stt_state_layout()
    nx, nu = 2, 3
    n = nx + nu
    @test SCPLib.stt_state_length(nx, nu) == nx + nx * n + nx * n^2
    y0 = SCPLib.init_continuous_stt_state([0.1, 0.2], nx, nu)
    @test length(y0) == SCPLib.stt_state_length(nx, nu)
    x, Φ, Ψ = SCPLib.unpack_continuous_stt_state(y0, nx, nu)
    @test x == [0.1, 0.2]
    @test Φ == [Matrix(1.0I, nx, nx) zeros(nx, nu)]
    @test size(Ψ) == (nx, n, n) && all(iszero, Ψ)

    # unpack is the inverse of [x; vec(Φ); vec(Ψ)]
    xr, Φr, Ψr = randn(nx), randn(nx, n), randn(nx, n, n)
    x2, Φ2, Ψ2 = SCPLib.unpack_continuous_stt_state([xr; vec(Φr); vec(Ψr)], nx, nu)
    @test x2 == xr && Φ2 == Φr && Ψ2 == Ψr
end


function test_stt_pendulum_vs_oracle(; verbosity::Int = 0)
    phys = PendulumParams_stt(1.0)
    x0 = [0.3, -0.2]
    u0 = [0.4, 1.7, 0.5]
    tspan = (0.0, 0.8)
    ode_kwargs = (; reltol = 1e-12, abstol = 1e-12)
    p = SCPLib.dynamics_input(phys, u0)

    t_stt = @elapsed x, Φ, Ψ = propagate_stt(pendulum_stt!, x0, u0, phys, tspan; ode_kwargs...)
    t_ad = @elapsed xo, Φo, Ψo = SCPLib.get_stt_adode(pendulum_stt!, x0, u0, tspan, p, Vern7(); ode_kwargs...)
    if verbosity == 1
        println("STT pendulum: variational $(t_stt) s, nested AD $(t_ad) s")
    end

    @test x ≈ xo atol=1e-11
    @test Φ ≈ Φo atol=1e-9
    @test Ψ ≈ Ψo atol=1e-8
    # every block of Ψ is exercised (guards against a test that passes on zeros)
    nx = length(x0)
    @test norm(Ψ[:, 1:nx, 1:nx]) > 1e-3        # xx
    @test norm(Ψ[:, 1:nx, nx+1:end]) > 1e-3    # xu
    @test norm(Ψ[:, nx+1:end, nx+1:end]) > 1e-3  # uu

    # out-of-place dynamics give the same tensor
    x_oop, Φ_oop, Ψ_oop = propagate_stt(pendulum_stt, x0, u0, phys, tspan; ode_kwargs...)
    @test x_oop ≈ x atol=1e-13
    @test Φ_oop ≈ Φ atol=1e-12
    @test Ψ_oop ≈ Ψ atol=1e-12
end


function test_stt_cr3bp_vs_oracle(; verbosity::Int = 0)
    phys = CR3BPParams_stt(1.215058560962404e-02)
    x0 = [1.0809931218390707, 0.0, -2.0235953267405354e-01, 0.0, -1.9895001215078018e-01, 0.0]
    u0 = [1e-3, -2e-3, 5e-4]
    tspan = (0.0, 0.5)
    ode_kwargs = (; reltol = 1e-12, abstol = 1e-12)
    p = SCPLib.dynamics_input(phys, u0)

    t_stt = @elapsed x, Φ, Ψ = propagate_stt(cr3bp_stt!, x0, u0, phys, tspan; ode_kwargs...)
    t_ad = @elapsed xo, Φo, Ψo = SCPLib.get_stt_adode(cr3bp_stt!, x0, u0, tspan, p, Vern7(); ode_kwargs...)
    if verbosity == 1
        println("STT CR3BP: variational $(t_stt) s, nested AD $(t_ad) s")
    end

    @test x ≈ xo atol=1e-11
    @test Φ ≈ Φo atol=1e-9
    @test Ψ ≈ Ψo rtol=1e-7 atol=1e-7
end


function test_stt_matches_stm_layout()
    # Φ from the STT must equal [Φ_A Φ_B] from the existing augmented-EOM propagation
    phys = PendulumParams_stt(1.0)
    x0 = [0.3, -0.2]
    u0 = [0.4, 1.7, 0.5]
    nx, nu = 2, 3
    tspan = (0.0, 0.8)
    ode_kwargs = (; reltol = 1e-12, abstol = 1e-12)
    p = SCPLib.dynamics_input(phys, u0)

    x, Φ, _ = propagate_stt(pendulum_stt!, x0, u0, phys, tspan; ode_kwargs...)

    eom_aug! = SCPLib.get_continuous_augmented_eom(pendulum_stt!, phys, nx, nu)
    sol = solve(ODEProblem(eom_aug!, SCPLib.init_continuous_dynamics_xaug(x0, nx, nu), tspan, p), Vern7(); ode_kwargs...)
    xf_aug = sol.u[end]
    Φ_A = reshape(xf_aug[nx+1:nx*(nx+1)], nx, nx)
    Φ_B = reshape(xf_aug[nx*(nx+1)+1:nx*(nx+1)+nx*nu], nx, nu)

    @test x ≈ xf_aug[1:nx] atol=1e-11
    @test Φ[:, 1:nx] ≈ Φ_A atol=1e-9
    @test Φ[:, nx+1:end] ≈ Φ_B atol=1e-9
end


function test_stt_time_dependent_nu0_threads()
    # time-dependent dynamics: t must reach eom (oracle uses the same eom)
    eom_td! = function (dx, x, pu, t)
        dx[1] = x[2]
        dx[2] = -sin(x[1]) * (1 + 0.3 * cos(2t)) + pu.u[1] * x[1]
        return
    end
    phys = PendulumParams_stt(1.0)
    x0, u0 = [0.3, -0.2], [0.7]
    tspan = (0.2, 1.1)
    ode_kwargs = (; reltol = 1e-12, abstol = 1e-12)
    x, Φ, Ψ = propagate_stt(eom_td!, x0, u0, phys, tspan; ode_kwargs...)
    xo, Φo, Ψo = SCPLib.get_stt_adode(eom_td!, x0, u0, tspan, SCPLib.dynamics_input(phys, u0), Vern7(); ode_kwargs...)
    @test x ≈ xo atol=1e-11
    @test Φ ≈ Φo atol=1e-9
    @test Ψ ≈ Ψo atol=1e-8

    # nu = 0: Φ = Φ_A and Ψ is the pure state tensor
    eom_nu0! = function (dx, x, pu, t)
        dx[1] = x[2]
        dx[2] = -sin(x[1])
        return
    end
    x0_, Φ0_, Ψ0_ = propagate_stt(eom_nu0!, x0, Float64[], phys, (0.0, 1.0); ode_kwargs...)
    eom_aug! = SCPLib.get_continuous_augmented_eom(eom_nu0!, phys, 2, 0)
    sol = solve(ODEProblem(eom_aug!, SCPLib.init_continuous_dynamics_xaug(x0, 2, 0), (0.0, 1.0),
                           SCPLib.dynamics_input(phys, Float64[])), Vern7(); ode_kwargs...)
    @test size(Φ0_) == (2, 2) && size(Ψ0_) == (2, 2, 2)
    @test Φ0_ ≈ reshape(sol.u[end][3:6], 2, 2) atol=1e-9
    @test norm(Ψ0_) > 1e-3

    # threaded ensemble gives the same result as serial (no shared state in eom_stt!)
    nx, nu = 2, 3
    eom_stt! = SCPLib.get_continuous_stt_eom(pendulum_stt!, nx, nu)
    controls = [[0.1i, 1.0 + 0.05i, 0.5] for i in 1:16]
    base = ODEProblem(eom_stt!, SCPLib.init_continuous_stt_state(x0, nx, nu), (0.0, 0.8),
                      SCPLib.dynamics_input(phys, controls[1]))
    prob_func = (prob, ctx_or_i, repeat = nothing) ->
        remake(prob, p = SCPLib.dynamics_input(phys, controls[SCPLib.ensemble_sim_id(ctx_or_i)]))
    ens = EnsembleProblem(base, prob_func = prob_func)
    sols_serial = solve(ens, Vern7(), SciMLBase.EnsembleSerial(); trajectories = length(controls), ode_kwargs...)
    sols_thread = solve(ens, Vern7(), SciMLBase.EnsembleThreads(); trajectories = length(controls), ode_kwargs...)
    trajs_serial = SCPLib.ensemble_trajectories(sols_serial)
    trajs_thread = SCPLib.ensemble_trajectories(sols_thread)
    @test length(trajs_serial) == length(trajs_thread) == length(controls)
    @test all(trajs_serial[i].u[end] == trajs_thread[i].u[end] for i in eachindex(controls))
end


test_stt_state_layout()
test_stt_pendulum_vs_oracle(; verbosity = verbosity)
test_stt_cr3bp_vs_oracle(; verbosity = verbosity)
test_stt_matches_stm_layout()
test_stt_time_dependent_nu0_threads()
