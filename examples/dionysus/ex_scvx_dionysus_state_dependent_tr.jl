"""
Earth–Dionysus fuel-optimal transfer of Bernardini, Baresi & Armellin (2024), §4.2, with SCvx:
state-dependent vs uniform trust region, at the paper's settings and stopping rule.

The setup (Table 4 constants and boundary values, MEE dynamics, the paper's Algorithm 2 initial
guess, the problem and the run configurations) is in `dionysus_sdtr_setup.jl`. This script runs
every configuration at N = 200 with the paper's step-size stopping rule (`maxiter = 30`), prints a
comparison, and saves plots in the style of the paper's Figs. 10–13 to `plots/`.
The N = 100 runs, the runs without the step rule (does the solve become stationary?) and a Fig. 14
style sweep are in `dev/benchmarks/dionysus_sdtr.jl`.

Paper (DACX): 2719.34 kg in 21 iterations; indirect method 2720.07 kg; GPOPS-II 2710.81 kg.

Run from this directory:

    julia -t auto --project=.. ex_scvx_dionysus_state_dependent_tr.jl
"""

using CairoMakie
using Clarabel
using JuMP
using LinearAlgebra
using OrdinaryDiffEq
using Printf

import AstrodynamicsCore: Planet, eph, kep2rv, ma2ta, mee2rv, rv2mee

include(joinpath(@__DIR__, "../../src/SCPLib.jl"))
include(joinpath(@__DIR__, "dionysus_sdtr_setup.jl"))

N = 200
guess = initial_guess(N)
x_guess, u_guess, guess_info = guess
eph_dr, eph_dv = ephemeris_gap()

println("Threads                 : ", Threads.nthreads())
@printf("μ (normalized)          : %.12f\n", params.μ)
@printf("c1, c2                  : %.6f, %.6f\n", params.c1, params.c2)
@printf("tof                     : %.4f TU (%.0f d)\n", tof, TOF_DAYS)
@printf("L0, Lf (+2π·%d)          : %.4f, %.4f rad\n", N_EXTRA_REV, mee0[6], meef[6])
println("arc durations (d)       : ", join([@sprintf("%.1f", d * TU / 86400) for d in guess_info.durations], ", "))
@printf("joined arcs             : %.1f d, time-rescale factor %.4f\n",
        sum(guess_info.durations) * TU / 86400, guess_info.scale)
@printf("ephemeris target gap    : %.4f AU, %.1f m/s (Table 4 vs msfwd_dionysus.jl)\n", eph_dr, eph_dv)

plots_dir = joinpath(@__DIR__, "plots")
mkpath(plots_dir)
const orbit0, orbitf = orbit_positions(mee0), orbit_positions(meef)
const COLOR_ORBIT0, COLOR_ORBITF = :blue, :green      # as in the paper's figures

"""Initial and final orbits and the boundary points on a 3D axis"""
function plot_orbits!(ax)
    lines!(ax, orbit0[1, :], orbit0[2, :], orbit0[3, :], color = COLOR_ORBIT0, linewidth = 1.0, label = "Initial orbit")
    lines!(ax, orbitf[1, :], orbitf[2, :], orbitf[3, :], color = COLOR_ORBITF, linewidth = 1.0, label = "Final orbit")
    scatter!(ax, [r0[1]], [r0[2]], [r0[3]], color = COLOR_ORBIT0, markersize = 12, label = "X0")
    scatter!(ax, [rf[1]], [rf[2]], [rf[3]], color = COLOR_ORBITF, markersize = 12, label = "Xf")
end


# -------------------- guess (Fig. 10) -------------------- #
fig_guess = Figure(size = (900, 650))
ax_guess = Axis3(fig_guess[1, 1]; aspect = :data, xlabel = "X, AU", ylabel = "Y, AU", zlabel = "Z, AU",
                 title = "Initial guess (Algorithm 2, $N_ARC arcs, N = $N)")
for (i, arc) in enumerate(guess_info.arcs)
    arc_rv = positions(Array(arc(LinRange(0.0, arc.t[end], 200))))
    lines!(ax_guess, arc_rv[1, :], arc_rv[2, :], arc_rv[3, :], color = :black, linewidth = 0.8,
           label = i == 1 ? "Guess" : nothing)
end
plot_orbits!(ax_guess)
Legend(fig_guess[1, 2], ax_guess)
save(joinpath(plots_dir, "dionysus_sdtr_guess.png"), fig_guess; px_per_unit = 2)


# -------------------- runs -------------------- #
# warm-up (compilation) so that the reported times are run times
for cfg in CONFIGS
    run_case(cfg, N; maxiter = 2, guess = guess)
end
results = [run_case(cfg, N; guess = guess) for cfg in CONFIGS]

println("\nN = $N, paper settings, step-size stopping rule (max|Δx| ≤ 1e-3), maxiter = 30")
println("(paper, DACX: 2719.34 kg in 21 iterations; indirect 2720.07 kg; GPOPS-II 2710.81 kg)")
println("A stop by the step rule (`Optimal`, `step`) is not a stationarity certificate: see the reruns")
println("without it in dev/benchmarks/dionysus_sdtr.jl. A large Γ−‖u‖ means mass burned without thrust.")
print_results(results)
result_by_name = Dict(r.name => r for r in results)


# -------------------- solution (Fig. 11) -------------------- #
"""Trajectory (thrust arcs in red) and control of one run"""
function plot_solution(r)
    fig = Figure(size = (1200, 550))
    ax3d = Axis3(fig[1, 1]; aspect = :data, xlabel = "X, AU", ylabel = "Y, AU", zlabel = "Z, AU",
                 title = "$(r.name), N = $(r.N): m_f = $(@sprintf("%.2f", r.mf_kg)) kg")
    sols, _ = SCPLib.get_trajectory(r.prob, r.sol.x, r.sol.u)
    for (k, sol) in enumerate(sols)
        rv = positions(Array(sol))
        lines!(ax3d, rv[1, :], rv[2, :], rv[3, :], color = norm(r.sol.u[1:3, k]) > 1e-2 ? :red : :black,
               linewidth = 1.0)
    end
    plot_orbits!(ax3d)
    t_days = collect(node_times(r.N)) .* TU ./ 86400
    ax_u = Axis(fig[1, 2]; xlabel = "Time, d", ylabel = "Throttle")
    u_norm = [norm(r.sol.u[1:3, k]) for k in axes(r.sol.u, 2)]
    for (row, label) in zip((u_norm, r.sol.u[1, :], r.sol.u[2, :], r.sol.u[3, :]), ("‖u‖", "u_r", "u_t", "u_n"))
        stairs!(ax_u, t_days, [row; row[end]], step = :post, label = label, linewidth = 1.0)
    end
    axislegend(ax_u; position = :rb)
    return fig
end
r_sdx = result_by_name["SD-x"]
isnothing(r_sdx.sol) || save(joinpath(plots_dir, "dionysus_sdtr_solution.png"), plot_solution(r_sdx); px_per_unit = 2)


# -------------------- δ_s, ρ and history (Fig. 12) -------------------- #
fig_hist = Figure(size = (1100, 750))
ax_δ = Axis(fig_hist[1, 1]; xlabel = "Iteration", ylabel = "δ_s (SD) / Δ (uniform)", yscale = log10,
            title = "Trust-region scaling")
ax_ρ = Axis(fig_hist[1, 2]; xlabel = "Iteration", ylabel = "ρ (ratio steps)", title = "Ratio ρ (clipped to ±1.5)")
ax_m = Axis(fig_hist[2, 1]; xlabel = "Iteration", ylabel = "m_f of the iterate, kg",
            title = "Final mass (axis cut at 2000 kg)")
ax_χ = Axis(fig_hist[2, 2]; xlabel = "Iteration", ylabel = "χ of the iterate", yscale = log10,
            title = "Constraint violation")
for (ir, r) in enumerate(results)
    isnothing(r.sol) && continue
    info = r.sol.info
    its = 1:length(info[:J0])
    color = Makie.wong_colors()[mod1(ir, 7)]
    linestyle = startswith(r.name, "SD") ? :solid : :dash
    scale = haskey(info, :δ_s) ? info[:δ_s] : [Δ[1, 1] for Δ in info[:Δ]]
    scatterlines!(ax_δ, its, scale, color = color, linestyle = linestyle, markersize = 5, label = r.name)
    ratio = findall(info[:step_kind] .== :ratio)
    scatterlines!(ax_ρ, ratio, clamp.(info[:ρ][ratio], -1.5, 1.5), color = color, linestyle = linestyle,
                  markersize = 5)
    lines!(ax_m, its, -info[:J0] .* MASS, color = color, linestyle = linestyle)
    lines!(ax_χ, its, max.(info[:χ], 1e-16), color = color, linestyle = linestyle)
end
hlines!(ax_ρ, collect(PAPER_SCVX.rhos), color = :gray, linestyle = :dot)
hlines!(ax_m, [2719.34], color = :gray, linestyle = :dot)
ylims!(ax_ρ, -1.6, 1.6)
ylims!(ax_m, 2000, 2800)
Legend(fig_hist[1:2, 3], ax_δ)
save(joinpath(plots_dir, "dionysus_sdtr_history.png"), fig_hist; px_per_unit = 2)


# -------------------- radii per node and element (Fig. 13) -------------------- #
"""State-dependent radii of the last subproblem, per element, on the XY projection of the nodes"""
function plot_radii(r)
    fig = Figure(size = (1400, 700))
    Δ = r.sol.info[:Δ][end]
    rv = positions(r.sol.x)
    for (j, label) in enumerate(("p", "f", "g", "h", "k", "L", "m"))
        ax = Axis(fig[(j - 1) ÷ 4 + 1, 2 * mod1(j, 4) - 1]; aspect = DataAspect(), xlabel = "X, AU",
                  ylabel = "Y, AU", title = "Trust region in $label")
        lines!(ax, rv[1, :], rv[2, :], color = :gray80)
        sc = scatter!(ax, rv[1, :], rv[2, :], color = Δ[j, :], colormap = :viridis, markersize = 7)
        Colorbar(fig[(j - 1) ÷ 4 + 1, 2 * mod1(j, 4)], sc)
    end
    Label(fig[0, :], "$(r.name), N = $(r.N): radii δ_s·shape of the last subproblem", fontsize = 16)
    return fig
end
isnothing(r_sdx.sol) || save(joinpath(plots_dir, "dionysus_sdtr_radii.png"), plot_radii(r_sdx); px_per_unit = 2)
println("Saved plots to ", plots_dir)
