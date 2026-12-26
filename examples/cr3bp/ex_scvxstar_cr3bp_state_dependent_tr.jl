"""
CR3BP L2 halo-to-halo low-thrust transfer with SCvx*: uniform vs state-dependent trust region
(Bernardini, Baresi & Armellin 2024). Plots the state-dependent position and velocity radii along
the converged trajectory, and the iteration histories of both modes.

Run from `examples/`:  julia --project=. cr3bp/ex_scvxstar_cr3bp_state_dependent_tr.jl
"""

using Clarabel
using CairoMakie
using JuMP
using LinearAlgebra
using OrdinaryDiffEq
using Printf

include(joinpath(@__DIR__, "../../src/SCPLib.jl"))


# -------------------- dynamics and boundary conditions -------------------- #
μ = 1.215058560962404e-02
DU = 389703     # km
TU = 382981     # sec
MU = 500.0      # kg
VU = DU/TU      # km/s
params = (; μ)

function eom!(drv, rv, pu, t)
    μ_, u_ = pu.params.μ, pu.u
    x, y, z = rv[1:3]
    vx, vy, vz = rv[4:6]
    r1 = sqrt((x + μ_)^2 + y^2 + z^2)
    r2 = sqrt((x - 1 + μ_)^2 + y^2 + z^2)
    drv[1:3] = rv[4:6]
    drv[4] =  2vy + x - ((1 - μ_) / r1^3) * (μ_ + x) + (μ_ / r2^3) * (1 - μ_ - x)
    drv[5] = -2vx + y - ((1 - μ_) / r1^3) * y - (μ_ / r2^3) * y
    drv[6] = -((1 - μ_) / r1^3) * z - (μ_ / r2^3) * z
    drv[4:6] += u_[1:3]
    return
end

rv0 = [1.0809931218390707E+00, 0.0, -2.0235953267405354E-01,
       1.0157158264396639E-14, -1.9895001215078018E-01, 7.2218178975912707E-15]
period_0 = 2.3538670417546639E+00
rvf = [1.1648780946517576, 0.0, -1.1145303634437023E-1,
       0.0, -2.0191923237095796E-1, 0.0]
period_f = 3.3031221822879884

sol_lpo0 = solve(ODEProblem(eom!, rv0, [0.0, period_0], (; params, u = zeros(4))), Vern7(); reltol = 1e-12, abstol = 1e-12)
sol_lpof = solve(ODEProblem(eom!, rvf, [0.0, period_f], (; params, u = zeros(4))), Vern7(); reltol = 1e-12, abstol = 1e-12)

N = 100
nx, nu = 6, 4                       # u = [ux, uy, uz, Γ]
tf = 2.6
times = LinRange(0.0, tf, N)
umax = 0.35 / MU / 1e3 / (VU / TU)  # 0.35 N thrust

"""Problem with the initial guess interpolated between the two halo orbits"""
function make_problem()
    x_lpo0 = sol_lpo0(LinRange(0.0, period_0, N))
    x_lpof = sol_lpof(LinRange(0.0, period_f, N))
    x_ref = zeros(nx, N)
    for (i, α) in enumerate(LinRange(0, 1, N))
        x_ref[:, i] = (1 - α) * x_lpo0[:, i] + α * x_lpof[:, i]
    end
    u_ref = zeros(nu, N - 1)
    prob = SCPLib.ContinuousProblem(Clarabel.Optimizer, eom!, params, (x, u) -> sum(u[4, :]),
                                    times, x_ref, u_ref; ode_method = Vern7())
    set_silent(prob.model)
    x, u = prob.model[:x], prob.model[:u]
    @constraint(prob.model, x[:, 1] .== rv0)
    @constraint(prob.model, x[:, end] .== rvf)
    @constraint(prob.model, [k in 1:N-1], [u[4, k], u[1:3, k]...] in SecondOrderCone())
    @constraint(prob.model, [k in 1:N-1], u[4, k] <= umax)
    return prob, x_ref, u_ref
end


# -------------------- solve in both modes -------------------- #
results = Dict{Symbol,Any}()
for mode in (:uniform, :state_dependent)
    prob, x_ref, u_ref = make_problem()
    algo = SCPLib.SCvxStar(nx, N; w0 = 1e4, trust_region_type = mode)
    solution = SCPLib.solve!(algo, prob, x_ref, u_ref; tol_opt = 1e-6, tol_feas = 1e-6, maxiter = 100, verbosity = 1)
    results[mode] = (; prob, algo, solution)
end

for mode in (:uniform, :state_dependent)
    (; solution) = results[mode]
    ct = solution.info[:cpu_times]
    @printf("%-16s status %-8s  iterations %3d  J = %.6f  time %.2f s (reference updates %.2f s)\n", mode,
            solution.status, solution.n_iter, solution.info[:J0][end], ct[:time_total], sum(ct[:time_update_reference]))
end


# -------------------- plots -------------------- #
(; prob, solution) = results[:state_dependent]
sols_opt, _ = SCPLib.get_trajectory(prob, solution.x, solution.u)
Δ_last = solution.info[:Δ][end]     # state radii used at the last iteration (nx × N)

fig = Figure(size = (1200, 750))

# trajectory, coloured by the position radius at each node
ax3d = Axis3(fig[1:2, 1]; aspect = :data, title = "State-dependent position radius along the transfer")
lines!(ax3d, Array(sol_lpo0)[1, :], Array(sol_lpo0)[2, :], Array(sol_lpo0)[3, :], color = :grey60)
lines!(ax3d, Array(sol_lpof)[1, :], Array(sol_lpof)[2, :], Array(sol_lpof)[3, :], color = :grey60)
for _sol in sols_opt
    lines!(ax3d, Array(_sol)[1, :], Array(_sol)[2, :], Array(_sol)[3, :], color = :black, linewidth = 0.8)
end
r_pos = vec(minimum(Δ_last[1:3, :], dims = 1))
sc = scatter!(ax3d, solution.x[1, :], solution.x[2, :], solution.x[3, :]; color = log10.(r_pos), markersize = 8)
Colorbar(fig[1:2, 2], sc; label = "log₁₀ min position radius")

# radii along the trajectory (cf. paper Figs. 13, 18)
ax_r = Axis(fig[1, 3]; xlabel = "Time", ylabel = "Radius at last iteration", yscale = log10)
labels = ["x", "y", "z", "vx", "vy", "vz"]
for i in 1:nx
    lines!(ax_r, collect(times), Δ_last[i, :], label = labels[i], linestyle = i <= 3 ? :solid : :dash)
end
axislegend(ax_r; position = :rb, nbanks = 2)

# iteration histories
ax_χ = Axis(fig[2, 3]; xlabel = "Iteration", ylabel = "constraint violation χ", yscale = log10)
ax_δ = Axis(fig[1, 4]; xlabel = "Iteration", ylabel = "δ_s (SD) / Δ (uniform)", yscale = log10)
for (mode, color) in ((:uniform, :steelblue), (:state_dependent, :darkorange))
    sol = results[mode].solution
    its = 1:sol.n_iter
    scatterlines!(ax_χ, its, sol.info[:χ], color = color, markersize = 5, label = String(mode))
    trs = mode == :uniform ? [Δ[1, 1] for Δ in sol.info[:Δ]] : sol.info[:δ_s]
    scatterlines!(ax_δ, its, trs, color = color, markersize = 5, label = String(mode))
end
axislegend(ax_δ; position = :lb)
axislegend(ax_χ; position = :rt)

# shape of the radii: spread between the largest and smallest radius at each node
ax_s = Axis(fig[2, 4]; xlabel = "Time", ylabel = "max/min radius at node", yscale = log10)
lines!(ax_s, collect(times), vec(maximum(Δ_last, dims = 1) ./ minimum(Δ_last, dims = 1)), color = :black)

mkpath(joinpath(@__DIR__, "plots"))
save(joinpath(@__DIR__, "plots", "cr3bp_state_dependent_tr.png"), fig)
display(fig)
println("Done!")
