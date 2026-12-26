"""
Earth–Dionysus fuel-optimal transfer of Bernardini, Baresi & Armellin (2024), §4.2, with SCvx:
state-dependent vs uniform trust region.

Setup as in the paper (Table 4, Eqs. (16)/(35)) at a fixed time of flight:
- state `x = [p, f, g, h, k, L, m]` (modified equinoctial elements + mass), control
  `u = [u_r, u_t, u_n, Γ]` (RTN throttle with `‖u[1:3]‖ ≤ Γ ≤ 1`), `ṁ = −c2 Γ`;
- boundary conditions from Table 4 in MEE, with 5 extra revolutions on the final L; the terminal
  condition is linear in MEE, so there is no non-convex rendezvous constraint;
- initial guess from the paper's Algorithm 2 (coasting arcs on orbits spaced between the two).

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


# -------------------- constants (Table 4) -------------------- #
const MU_SUN = 132712440018.0     # km^3/s^2
const LU = 149597870.7            # km
const TU = 5022642.8917           # s; sqrt(LU^3 / MU_SUN) to 7e-11, so μ = 1 below
const VU = LU / TU                # km/s
const G0 = 9.81                   # m/s^2
const MASS = 4000.0               # kg
const THRUST = 0.32               # N
const ISP = 3000.0                # s
const TOF_DAYS = 3534.0           # d (fixed)
const N_EXTRA_REV = 5             # final L = L_f + 2π·5 (6 arcs in the Algorithm 2 guess)
const M_MIN = 0.1                 # dry-mass bound (not given in Table 4; inactive at the optimum)

params = (;
    μ = MU_SUN / (VU^2 * LU),                                  # = 1 to round-off
    c1 = THRUST / 1e3 / (MASS * LU / TU^2),                    # thrust acceleration at m = 1
    c2 = THRUST / 1e3 / (ISP * G0 / 1e3) / (MASS / TU),        # mass flow at full throttle
)
tof = TOF_DAYS * 86400 / TU

# Table 4 boundary values (normalized units)
r0 = [-0.0243, 0.9833, -1.5111e-5]
v0 = [-1.016, -0.0284, 1.6951e-6]
rf = [-2.0406, 2.0518, 0.5543]
vf = [-0.1423, -0.4511, 0.0189]
mee0 = rv2mee([r0; v0], params.μ)
meef = rv2mee([rf; vf], params.μ)
@assert -π < mee0[6] <= π && -π < meef[6] <= π
meef[6] += 2π * N_EXTRA_REV
@assert mee0[6] < 2π < meef[6] - 2π * (N_EXTRA_REV - 1)

nx, nu = 7, 4
x_initial = [mee0; 1.0]


# -------------------- dynamics -------------------- #
"""MEE + mass equations of motion with RTN thrust `(c1/m) u[1:3]` and `ṁ = −c2 Γ`"""
function eom_mee!(dx, x, pu, t)
    μ_, c1_, c2_ = pu.params.μ, pu.params.c1, pu.params.c2
    u_ = pu.u
    p, f, g, h, k, L, mass = x[1:7]
    cosL, sinL = cos(L), sin(L)
    s2 = 1 + h^2 + k^2
    w = 1 + f * cosL + g * sinL
    hsinL_kcosL = h * sinL - k * cosL
    B_mee = sqrt(p / μ_) * [
        0     2p / w                    0;
        sinL  ((1 + w) * cosL + f) / w  -g / w * hsinL_kcosL;
        -cosL ((1 + w) * sinL + g) / w   f / w * hsinL_kcosL;
        0     0                          1 / w * s2 / 2 * cosL;
        0     0                          1 / w * s2 / 2 * sinL;
        0     0                          1 / w * hsinL_kcosL
    ]
    D = [0.0, 0.0, 0.0, 0.0, 0.0, sqrt(μ_ / p^3) * w^2]
    dx[1:6] = B_mee * (c1_ / mass) * u_[1:3] + D
    dx[7] = -c2_ * u_[4]
    return nothing
end


# -------------------- initial guess (Algorithm 2) -------------------- #
"""
    coast_arcs(n_arc)

Algorithm 2 of the paper: `n_arc` orbits with `(p, f, g, h, k)` linearly spaced from the initial to
the final orbit. Arc 1 coasts from the initial L to 2π, arc `i` from `2π(i−1)` to `2πi`, and the last
arc from `2π(n_arc−1)` to the final L. Returns the ODE solutions of the arcs and their durations.
"""
function coast_arcs(n_arc::Int)
    arcs = []
    for i in 1:n_arc
        α = (i - 1) / (n_arc - 1)
        elements = (1 - α) * mee0[1:5] + α * meef[1:5]
        L_start = i == 1 ? mee0[6] : 2π * (i - 1)
        L_end = i == n_arc ? meef[6] : 2π * i
        stop_at_L_end = ContinuousCallback((x, t, integrator) -> x[6] - L_end, terminate!)
        ode = ODEProblem(eom_mee!, [elements; L_start; 1.0], (0.0, 10 * tof), (; params, u = zeros(nu)))
        sol = solve(ode, Vern7(); callback = stop_at_L_end, reltol = 1e-12, abstol = 1e-12)
        @assert sol.retcode == ReturnCode.Terminated
        push!(arcs, sol)
    end
    return arcs, [sol.t[end] for sol in arcs]
end

"""
    initial_guess(N; n_arc = N_EXTRA_REV + 1)

Join the coast arcs in time, rescale the joined time span to `tof`, and sample `N` nodes equally
spaced in time. Mass is 1 and the controls are 0 (paper: "control profile is set to zero").
Nodes 1 and N are set exactly to the boundary values. Returns `(x_ref, u_ref, info)`.
"""
function initial_guess(N::Int; n_arc::Int = N_EXTRA_REV + 1)
    arcs, durations = coast_arcs(n_arc)
    t_ends = cumsum(durations)
    scale = tof / t_ends[end]                         # time-rescale factor of the joined arcs
    x_ref = zeros(nx, N)
    for (j, τ) in enumerate(LinRange(0.0, tof, N))
        t = τ / scale
        i = min(searchsortedfirst(t_ends, t), n_arc)  # arc that holds time t
        t_arc = t - (i == 1 ? 0.0 : t_ends[i-1])
        x_ref[:, j] = arcs[i](clamp(t_arc, 0.0, durations[i]))
    end
    x_ref[:, 1] = x_initial
    x_ref[1:6, N] = meef
    u_ref = zeros(nu, N - 1)
    return x_ref, u_ref, (; arcs, durations, scale)
end


# -------------------- checks and guess plot -------------------- #
"""Cartesian position of the MEE columns of `mee`"""
positions(mee::AbstractMatrix) = hcat([mee2rv(collect(mee[1:6, j]), params.μ)[1:3] for j in axes(mee, 2)]...)

"""One revolution of the orbit with elements `mee[1:5]` (only L varies on a coast)"""
orbit_positions(mee) = positions(hcat([[mee[1:5]; L] for L in LinRange(0, 2π, 300)]...))

"""Gap between Table 4's target and the ephemeris target of `msfwd_dionysus.jl`"""
function ephemeris_gap()
    DU_old = 149.6e6
    VU_old = sqrt(MU_SUN / DU_old)
    TU_old = DU_old / VU_old
    μ_old = MU_SUN / (VU_old^2 * DU_old)
    TA0 = ma2ta(deg2rad(114.4232), 0.542)
    kepf = [2.2, 0.542, deg2rad(13.6), deg2rad(82.2), deg2rad(204.2), TA0]
    orbit_final = Planet(μ_old, 0.0, kep2rv(kepf, μ_old), "final")
    tof_old = TOF_DAYS * 86400 / TU_old
    rv_eph = eph(orbit_final, tof_old + (56284 - 53400) * 86400 / TU_old)
    dr = norm(rv_eph[1:3] * DU_old / LU - rf)                    # AU
    dv = norm(rv_eph[4:6] * VU_old - vf * VU) * 1e3              # m/s
    return dr, dv
end

N_guess = 200
x_guess, u_guess, guess_info = initial_guess(N_guess)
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

fig_guess = Figure(size = (900, 700))
ax_guess = Axis3(fig_guess[1, 1]; aspect = :data, xlabel = "X, AU", ylabel = "Y, AU", zlabel = "Z, AU",
                 title = "Initial guess (Algorithm 2, $(N_EXTRA_REV + 1) arcs, N = $N_guess)")
orbit0, orbitf = orbit_positions(mee0), orbit_positions(meef)
lines!(ax_guess, orbit0[1, :], orbit0[2, :], orbit0[3, :], color = :limegreen, linewidth = 1.0, label = "Initial orbit")
lines!(ax_guess, orbitf[1, :], orbitf[2, :], orbitf[3, :], color = :blue, linewidth = 1.0, label = "Final orbit")
for (i, arc) in enumerate(guess_info.arcs)
    arc_rv = positions(Array(arc(LinRange(0.0, arc.t[end], 200))))
    lines!(ax_guess, arc_rv[1, :], arc_rv[2, :], arc_rv[3, :], color = :black, linewidth = 0.8,
           label = i == 1 ? "Guess" : nothing)
end
node_rv = positions(x_guess)
scatter!(ax_guess, node_rv[1, :], node_rv[2, :], node_rv[3, :], color = :black, markersize = 3)
scatter!(ax_guess, [r0[1]], [r0[2]], [r0[3]], color = :limegreen, markersize = 12, label = "X0")
scatter!(ax_guess, [rf[1]], [rf[2]], [rf[3]], color = :blue, markersize = 12, label = "Xf")
Legend(fig_guess[1, 2], ax_guess)
save(joinpath(plots_dir, "dionysus_sdtr_guess.png"), fig_guess; px_per_unit = 2)
println("Saved plot to ", joinpath(plots_dir, "dionysus_sdtr_guess.png"))
