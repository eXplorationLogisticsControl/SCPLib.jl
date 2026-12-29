# Setup of the Earth–Dionysus fuel-optimal transfer of Bernardini, Baresi & Armellin (2024), §4.2,
# shared by `ex_scvx_dionysus_state_dependent_tr.jl` and `dev/benchmarks/dionysus_sdtr.jl`.
#
# Fixed time of flight, as in the paper's Table 4 and Eqs. (16)/(35):
# - state `x = [p, f, g, h, k, L, m]` (modified equinoctial elements + mass), control
#   `u = [u_r, u_t, u_n, Γ]` (RTN throttle with `‖u[1:3]‖ ≤ Γ ≤ 1`), `ṁ = −c2 Γ`;
# - boundary conditions from Table 4 in MEE, with 5 extra revolutions on the final L; the terminal
#   condition is linear in MEE, so there is no non-convex rendezvous constraint;
# - initial guess from the paper's Algorithm 2 (coasting arcs on orbits spaced between the two);
# - SCvx with the paper's settings (Table 1) and its step-size stopping rule.
#
# Loads what it needs, so it also runs on its own (as `examples/runexamples.jl` does with every
# script); it only defines constants and functions. SCPLib is included unless already loaded.

using Clarabel
using JuMP
using LinearAlgebra
using OrdinaryDiffEq
using Printf
import AstrodynamicsCore: Planet, eph, kep2rv, ma2ta, mee2rv, rv2mee

if !@isdefined SCPLib
    include(joinpath(@__DIR__, "../../src/SCPLib.jl"))
end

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
const N_EXTRA_REV = 5             # final L = L_f + 2π·5
const N_ARC = N_EXTRA_REV + 1     # arcs of the Algorithm 2 guess (6, as in the paper's Fig. 10)
const M_MIN = 0.1                 # dry-mass bound (not given in Table 4; inactive at the optimum)

const params = (;
    μ = MU_SUN / (VU^2 * LU),                                  # = 1 to round-off
    c1 = THRUST / 1e3 / (MASS * LU / TU^2),                    # thrust acceleration at m = 1
    c2 = THRUST / 1e3 / (ISP * G0 / 1e3) / (MASS / TU),        # mass flow at full throttle
)
const tof = TOF_DAYS * 86400 / TU

# Table 4 boundary values (normalized units)
const r0 = [-0.0243, 0.9833, -1.5111e-5]
const v0 = [-1.016, -0.0284, 1.6951e-6]
const rf = [-2.0406, 2.0518, 0.5543]
const vf = [-0.1423, -0.4511, 0.0189]
const mee0 = rv2mee([r0; v0], params.μ)
const meef = let mee = rv2mee([rf; vf], params.μ)
    @assert -π < mee0[6] <= π && -π < mee[6] <= π
    @assert mee[6] > 0 "the last Algorithm 2 arc (10π → L_f + 10π) would be empty"
    mee[6] += 2π * N_EXTRA_REV
    mee
end

const nx, nu = 7, 4
const x_initial = [mee0; 1.0]

"""Node times: `N` nodes equally spaced over the time of flight (guess and problem share them)"""
node_times(N::Int) = LinRange(0.0, tof, N)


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
    coast_arcs()

Algorithm 2 of the paper: `N_ARC` orbits with `(p, f, g, h, k)` linearly spaced from the initial to
the final orbit. Arc 1 coasts from the initial L to 2π, arc `i` from `2π(i−1)` to `2πi`, and the last
arc from `2π(N_ARC−1)` to the final L. Returns the ODE solutions of the arcs and their durations.
"""
function coast_arcs()
    arcs = map(1:N_ARC) do i
        α = (i - 1) / (N_ARC - 1)
        elements = (1 - α) * mee0[1:5] + α * meef[1:5]
        L_start = i == 1 ? mee0[6] : 2π * (i - 1)
        L_end = i == N_ARC ? meef[6] : 2π * i
        stop_at_L_end = ContinuousCallback((x, t, integrator) -> x[6] - L_end, terminate!)
        ode = ODEProblem(eom_mee!, [elements; L_start; 1.0], (0.0, 10 * tof), (; params, u = zeros(nu)))
        sol = solve(ode, Vern7(); callback = stop_at_L_end, reltol = 1e-12, abstol = 1e-12)
        @assert sol.retcode == ReturnCode.Terminated
        sol
    end
    return arcs, [sol.t[end] for sol in arcs]
end

"""
    initial_guess(N)

Join the coast arcs in time, rescale the joined time span to `tof`, and sample `N` nodes equally
spaced in time. Mass is 1 and the controls are 0 (paper: "control profile is set to zero").
Nodes 1 and N are set exactly to the boundary values. Returns `(x_ref, u_ref, info)`.
"""
function initial_guess(N::Int)
    arcs, durations = coast_arcs()
    t_ends = cumsum(durations)
    scale = tof / t_ends[end]                         # time-rescale factor of the joined arcs
    x_ref = zeros(nx, N)
    for (j, τ) in enumerate(node_times(N))
        t = τ / scale
        i = min(searchsortedfirst(t_ends, t), N_ARC)  # arc that holds time t
        t_arc = t - (i == 1 ? 0.0 : t_ends[i-1])
        x_ref[:, j] = arcs[i](clamp(t_arc, 0.0, durations[i]))
    end
    x_ref[:, 1] = x_initial
    x_ref[1:6, N] = meef
    u_ref = zeros(nu, N - 1)
    return x_ref, u_ref, (; arcs, durations, scale)
end


# -------------------- problem and algorithm -------------------- #
"""SCPLib problem on `N` nodes over the fixed time of flight, with the guess `x_ref, u_ref`"""
function make_problem(N::Int, x_ref, u_ref)
    prob = SCPLib.ContinuousProblem(
        Clarabel.Optimizer, eom_mee!, params, (x, u) -> -x[7, end],
        node_times(N), copy(x_ref), copy(u_ref);
        ode_method = Vern7(), ode_ensemble_method = SciMLBase.EnsembleThreads(),
    )
    set_silent(prob.model)
    x, u = prob.model[:x], prob.model[:u]
    @constraint(prob.model, x[:, 1] .== x_initial)
    @constraint(prob.model, x[1:6, N] .== meef)                                   # Eq. (16d), linear in MEE
    @constraint(prob.model, [k in 1:N], M_MIN <= x[7, k] <= 1.0)                  # mass bounds
    @constraint(prob.model, [k in 1:N-1], [u[4, k], u[1:3, k]...] in SecondOrderCone())
    @constraint(prob.model, [k in 1:N-1], u[4, k] <= 1.0)
    return prob
end

"""Paper settings (Table 1): ρ = (0, 0.25, 0.9), α = 2 for shrink and expand, λ = w = 1e3"""
const PAPER_SCVX = (; w = 1e3, rhos = (0.0, 0.25, 0.9), alphas = (2.0, 2.0))

"""
Run configurations: trust-region type, control trust region on/off, initial size (δ_s0 in
state-dependent mode; Δ0 = Δ0_u in uniform mode)
"""
const CONFIGS = [
    (name = "SD-x",          type = :state_dependent, ctrl = false, Δ0 = 1.0),
    (name = "SD-xu",         type = :state_dependent, ctrl = true,  Δ0 = 1.0),
    (name = "U-x  (Δ0=0.1)", type = :uniform,         ctrl = false, Δ0 = 0.1),
    (name = "U-x  (Δ0=1)",   type = :uniform,         ctrl = false, Δ0 = 1.0),
    (name = "U-xu (Δ0=0.1)", type = :uniform,         ctrl = true,  Δ0 = 0.1),
    (name = "U-xu (Δ0=1)",   type = :uniform,         ctrl = true,  Δ0 = 1.0),
]

function make_algo(cfg, N::Int; Δ0 = cfg.Δ0)
    uniform_ctrl = cfg.ctrl && cfg.type == :uniform
    return SCPLib.SCvx(nx, N; PAPER_SCVX..., trust_region_type = cfg.type, Δ0 = Δ0,
                       use_trustregion_control = cfg.ctrl, nu = cfg.ctrl ? nu : nothing,
                       Δ0_u = uniform_ctrl ? Δ0 : nothing)
end

"""
    run_case(cfg, N; step_rule = true, maxiter = 30, Δ0 = cfg.Δ0, verbosity = 0, guess = initial_guess(N))

Solve from a fresh copy of the guess. `step_rule = true` stops on the paper's rule
(`max|Δx| ≤ 1e-3` on every state over an accepted step); `false` uses SCPLib's optimality test only.
A `DomainError` (e.g. p ≤ 0 in a candidate; under `EnsembleThreads` it arrives wrapped in a
`CompositeException`/`TaskFailedException`) is caught and reported as status `:DomainError`; a solve
that stops before its first iterate (`:CPFailed` at iteration 1) gives the same NaN row.
"""
function run_case(cfg, N::Int; step_rule::Bool = true, maxiter::Int = 30, Δ0 = cfg.Δ0,
                  verbosity::Int = 0, guess = initial_guess(N))
    x_ref, u_ref = guess[1], guess[2]
    prob = make_problem(N, x_ref, u_ref)
    algo = make_algo(cfg, N; Δ0 = Δ0)
    sol = try
        SCPLib.solve!(algo, prob, copy(x_ref), copy(u_ref); maxiter = maxiter, tol_feas = 1e-6,
                      tol_step = step_rule ? 1e-3 : nothing, verbosity = verbosity)
    catch err
        is_domain_error(err) || rethrow()
        nothing
    end
    if isnothing(sol) || sol.n_iter == 0
        return (; cfg.name, N, Δ0, status = isnothing(sol) ? :DomainError : sol.status,
                converged_by = missing, n_iter = missing, mf_kg = NaN, max_defect = NaN, mee_err = NaN,
                dr_km = NaN, dv_ms = NaN, excess_Γ = NaN, time = NaN, sol = nothing, prob, algo)
    end
    sols, g_dyn = SCPLib.get_trajectory(prob, sol.x, sol.u)
    rv_end = mee2rv(Array(sols[end])[1:6, end], params.μ)          # propagated end of the last segment
    return (; cfg.name, N, Δ0, sol.status, converged_by = get(sol.info, :converged_by, missing),
            sol.n_iter, mf_kg = sol.x[7, end] * MASS, max_defect = maximum(abs, g_dyn),
            mee_err = maximum(abs, sol.x[1:6, end] - meef),
            dr_km = norm(rv_end[1:3] - rf) * LU, dv_ms = norm(rv_end[4:6] - vf) * VU * 1e3,
            excess_Γ = max_excess_throttle(sol.u),
            time = sol.info[:cpu_times][:time_total], sol, prob, algo)
end

"""Whether `err` is a `DomainError`, possibly wrapped by a threaded ensemble solve"""
is_domain_error(err) = err isa DomainError ||
    (err isa TaskFailedException && is_domain_error(err.task.exception)) ||
    (err isa CompositeException && any(is_domain_error, err.exceptions))

"""
`max_k (Γ_k − ‖u[1:3, k]‖)`: how far the norm slack Γ (which drives the mass flow) exceeds the
thrust. The relaxation `‖u‖ ≤ Γ` is lossless at an optimum, so a large value marks mass burned
without thrust, i.e. an iterate that is not a meaningful transfer.
"""
max_excess_throttle(u) = maximum(u[4, k] - norm(u[1:3, k]) for k in axes(u, 2))

"""
Print one row per result of `run_case`: final mass, max dynamics defect, terminal error (MEE node
`N`, and the propagated end of the last segment vs Table 4's rf/vf), `max(Γ − ‖u‖)`, run time
"""
function print_results(results)
    @printf("%-14s %4s %5s  %-15s %-8s %3s  %8s  %8s  %8s  %8s  %8s  %8s  %6s\n", "run", "N", "Δ0", "status",
            "conv. by", "it", "m_f (kg)", "max|def|", "MEE err", "Δr (km)", "Δv (m/s)", "Γ−‖u‖", "time")
    for r in results
        @printf("%-14s %4d %5.2f  %-15s %-8s %3s  %8.2f  %8.1e  %8.1e  %8.1e  %8.1e  %8.1e  %6.1f\n", r.name,
                r.N, r.Δ0, r.status, coalesce(r.converged_by, "-"), coalesce(r.n_iter, "-"), r.mf_kg,
                r.max_defect, r.mee_err, r.dr_km, r.dv_ms, r.excess_Γ, r.time)
    end
end


# -------------------- helpers for checks and plots -------------------- #
"""Cartesian position of the MEE columns of `mee`"""
positions(mee::AbstractMatrix) = hcat([mee2rv(collect(mee[1:6, j]), params.μ)[1:3] for j in axes(mee, 2)]...)

"""One revolution of the orbit with elements `mee[1:5]` (only L varies on a coast)"""
orbit_positions(mee) = positions(hcat([[mee[1:5]; L] for L in LinRange(0, 2π, 300)]...))

"""Gap `(Δr in AU, Δv in m/s)` between Table 4's target and the ephemeris target of `msfwd_dionysus.jl`"""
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
