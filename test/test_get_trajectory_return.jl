"""`get_trajectory` returns one `ODESolution` per segment, for every problem type and ODE version

From SciMLBase 3 (OrdinaryDiffEq 7), indexing or iterating an `EnsembleSolution` yields scalars,
not trajectories, so `get_trajectory` unwraps the ensemble before returning it.
"""

using Clarabel
using JuMP
using LinearAlgebra
using OrdinaryDiffEq
using Test

if !@isdefined SCPLib
    include(joinpath(@__DIR__, "../src/SCPLib.jl"))
end


"""Shared checks: a vector of `N-1` solutions whose ends match the defects and the closed form"""
function check_trajectories(sols, g_dynamics, x_ref, x_end_expected)
    N = size(x_ref, 2)
    @test sols isa AbstractVector{<:SciMLBase.ODESolution}
    @test length(sols) == N - 1
    # indexing, iteration and `Array(sol)` all give segment trajectories
    @test all(sols[k] isa SciMLBase.ODESolution for k in 1:N-1)
    @test all(sol isa SciMLBase.ODESolution for sol in sols)
    @test size(Array(sols[end]), 2) == length(sols[end].t)
    for k in 1:N-1
        @test sols[k].u[end][1:size(x_ref, 1)] ≈ x_end_expected[:, k] atol = 1e-10
        @test g_dynamics[:, k] ≈ x_ref[:, k+1] - x_end_expected[:, k] atol = 1e-10
    end
end


function test_get_trajectory_continuous()
    # ẋ = u: segment k ends at x_k + dt u_k
    N = 4
    times = LinRange(0.0, 1.0, N)
    dt = times[2] - times[1]
    x_ref = [0.0 0.1 0.5 0.9]
    u_ref = [1.0 2.0 3.0]
    eom!(dx, x, pu, t) = (dx[1] = pu.u[1]; nothing)
    for ensemble in (SciMLBase.EnsembleSerial(), SciMLBase.EnsembleThreads())
        prob = SCPLib.ContinuousProblem(Clarabel.Optimizer, eom!, nothing, (x, u) -> sum(u.^2),
                                        times, x_ref, u_ref; ode_ensemble_method = ensemble)
        sols, g = SCPLib.get_trajectory(prob, x_ref, u_ref)
        check_trajectories(sols, g, x_ref, x_ref[:, 1:N-1] + dt * u_ref)

        # the augmented propagation (used to build the linearization) returns the same container
        sols_aug, g_aug = SCPLib.get_trajectory_augmented(prob, x_ref, u_ref)
        @test sols_aug isa AbstractVector{<:SciMLBase.ODESolution} && length(sols_aug) == N - 1
        @test g_aug ≈ g atol = 1e-10

        # the second-order (STT) propagation behind the state-dependent trust region
        sols_stt = SCPLib.get_trajectory_stt(prob, x_ref, u_ref)
        @test sols_stt isa AbstractVector{<:SciMLBase.ODESolution} && length(sols_stt) == N - 1
        for k in 1:N-1
            xf, _, _ = SCPLib.unpack_continuous_stt_state(sols_stt[k].u[end], 1, 1)
            @test xf ≈ x_ref[:, k] + dt * u_ref[:, k] atol = 1e-10
        end
    end
end


function test_get_trajectory_impulsive()
    # x = (position, velocity); impulse u_k on the velocity at node k, then coast
    N = 3
    times = LinRange(0.0, 1.0, N)
    dt = times[2] - times[1]
    x_ref = [0.0 0.5 1.0;
             1.0 1.0 1.0]
    u_ref = [0.1 0.2]
    eom!(dx, x, pu, t) = (dx[1] = x[2]; dx[2] = 0.0; nothing)
    dfdu(x, u, t) = reshape([0.0, 1.0], 2, 1)
    prob = SCPLib.ImpulsiveProblem(Clarabel.Optimizer, eom!, nothing, (x, u) -> sum(u.^2),
                                   times, x_ref, u_ref; dfdu = dfdu)
    sols, g = SCPLib.get_trajectory(prob, x_ref, u_ref)
    v_after = x_ref[2, 1:N-1] + u_ref[1, :]
    x_end = [(x_ref[1, 1:N-1] + dt * v_after)'; v_after']
    check_trajectories(sols, g, x_ref, x_end)
    sols_aug, _ = SCPLib.get_trajectory_augmented(prob, x_ref, u_ref)
    @test sols_aug isa AbstractVector{<:SciMLBase.ODESolution} && length(sols_aug) == N - 1
end


function test_get_trajectory_mixed()
    # ẋ = uc (continuous), x jumps by ui (impulsive) at the start of each segment
    N = 3
    times = [0.0, 0.5, 1.0]
    dt = 0.5
    x_ref = [0.0 0.4 1.0]
    u_ref = [1.0 2.0 NaN;     # uc (N-1 segments)
             0.1 0.2 0.3]     # ui (N nodes)
    eom!(dx, x, pu, t) = (dx[1] = pu.u[1]; nothing)
    dfdu(x, u_i, t) = ones(1, 1)
    prob = SCPLib.MixedProblem(Clarabel.Optimizer, eom!, nothing, (x, u) -> 0.0,
                               times, x_ref, u_ref; nuc = 1, nui = 1, dfdu = dfdu)
    sols, g = SCPLib.get_trajectory(prob, x_ref, u_ref)
    x_end = x_ref[:, 1:N-1] + u_ref[2:2, 1:N-1] + dt * u_ref[1:1, 1:N-1]
    check_trajectories(sols, g, x_ref, x_end)
    sols_aug, _ = SCPLib.get_trajectory_augmented(prob, x_ref, u_ref)
    @test sols_aug isa AbstractVector{<:SciMLBase.ODESolution} && length(sols_aug) == N - 1
end


@testset "continuous" test_get_trajectory_continuous()
@testset "impulsive" test_get_trajectory_impulsive()
@testset "mixed" test_get_trajectory_mixed()
