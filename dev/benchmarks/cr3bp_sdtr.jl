# Wall-time gate of the state-dependent trust region (issue #19): CR3BP L2 halo-to-halo low-thrust
# transfer (the problem of `test/test_scvxstar_dynamics_ad.jl`) with N = 100, SCvx*, uniform vs
# state-dependent mode. Not a CI test. Run from the repository root:
#
#     julia --project=. dev/benchmarks/cr3bp_sdtr.jl
#
# Each configuration is solved twice; the second (warm, compiled) time is reported, split into the
# subproblem time and the reference update (first-order + STT propagation) time.

using Clarabel, JuMP, LinearAlgebra, OrdinaryDiffEq, Printf
include(joinpath(@__DIR__, "../../src/SCPLib.jl"))

function cr3bp_eom!(drv, rv, pu, t)
    μ, u = pu.params.μ, pu.u
    x, y, z = rv[1:3]; vx, vy, vz = rv[4:6]
    r1 = sqrt((x + μ)^2 + y^2 + z^2); r2 = sqrt((x - 1 + μ)^2 + y^2 + z^2)
    drv[1:3] = rv[4:6]
    drv[4] =  2vy + x - ((1 - μ) / r1^3) * (μ + x) + (μ / r2^3) * (1 - μ - x)
    drv[5] = -2vx + y - ((1 - μ) / r1^3) * y - (μ / r2^3) * y
    drv[6] = -((1 - μ) / r1^3) * z - (μ / r2^3) * z
    drv[4:6] += u[1:3]
    return
end

function cr3bp_problem(N)
    params = (; μ = 1.215058560962404e-2)
    rv0 = [1.0809931218390707, 0.0, -2.0235953267405354e-1, 1.0157158264396639e-14, -1.9895001215078018e-1, 7.2218178975912707e-15]
    rvf = [1.1648780946517576, 0.0, -1.1145303634437023e-1, 0.0, -2.0191923237095796e-1, 0.0]
    P0, Pf = 2.3538670417546639, 3.3031221822879884
    sol0 = solve(ODEProblem(cr3bp_eom!, rv0, (0.0, P0), (; params, u = zeros(4))), Vern7(); reltol = 1e-12, abstol = 1e-12)
    solf = solve(ODEProblem(cr3bp_eom!, rvf, (0.0, Pf), (; params, u = zeros(4))), Vern7(); reltol = 1e-12, abstol = 1e-12)
    nx, nu, tf = 6, 4, 2.6
    umax = 0.35 / 500 / 1e3 / ((389703 / 382981) / 382981)
    a0, af = sol0(LinRange(0, P0, N)), solf(LinRange(0, Pf, N))
    x_ref = reduce(hcat, [(1 - α) * a0[:, i] + α * af[:, i] for (i, α) in enumerate(LinRange(0, 1, N))])
    u_ref = zeros(nu, N - 1)
    prob = SCPLib.ContinuousProblem(Clarabel.Optimizer, cr3bp_eom!, params, (x, u) -> sum(u[4, :]),
                                    LinRange(0.0, tf, N), x_ref, u_ref; ode_method = Vern7())
    set_silent(prob.model)
    x, u = prob.model[:x], prob.model[:u]
    @constraint(prob.model, x[:, 1] .== rv0)
    @constraint(prob.model, x[:, end] .== rvf)
    @constraint(prob.model, [k in 1:N-1], [u[4, k], u[1:3, k]...] in SecondOrderCone())
    @constraint(prob.model, [k in 1:N-1], u[4, k] <= umax)
    return prob, x_ref, u_ref
end

function cr3bp_gate(; N = 100)
    @printf("%-28s %-9s %4s  %10s  %8s  %8s  %8s\n", "mode", "status", "iter", "J", "total", "subprob", "update")
    for (name, kw) in (("uniform", (;)),
                       ("state-dependent", (; trust_region_type = :state_dependent)),
                       ("state-dependent + tr on u", (; trust_region_type = :state_dependent, use_trustregion_control = true)))
        local sol
        for _ in 1:2
            prob, x_ref, u_ref = cr3bp_problem(N)
            sol = SCPLib.solve!(SCPLib.SCvxStar(6, N; w0 = 1e4, kw...), prob, x_ref, u_ref; tol_feas = 1e-5, verbosity = 0, maxiter = 100)
        end
        ct = sol.info[:cpu_times]
        @printf("%-28s %-9s %4d  %10.6f  %7.2fs  %7.2fs  %7.2fs\n", name, sol.status, sol.n_iter, sol.info[:J0][end],
                ct[:time_total], sum(ct[:time_subproblem]), sum(ct[:time_update_reference]))
    end
end

cr3bp_gate()
