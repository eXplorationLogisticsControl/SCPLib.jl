# Diagnostic for the Fig. 13 comparison of the Earth–Dionysus example (issue #19): does a σ column
# in the segment map (as in the paper's DA map T(δz, δu, δσ)) explain why the paper's Fig. 13 radii
# are ~3-4x smaller than SCPLib's fixed-time radii? Computes ν at the SD-x N = 200 solution with and
# without a time-dilation control σ (u[5], dynamics σ f on τ ∈ [0, 1]).
# Result (2026-12-25): the σ column changes the radii by < 1 %; the factor ~4 is the final δ_s.
# Run from `examples/`:  julia -t auto --project=. ../dev/benchmarks/dionysus_sdtr_sigma_column.jl

using Clarabel, JuMP, LinearAlgebra, OrdinaryDiffEq, Printf, Statistics
import AstrodynamicsCore: Planet, eph, kep2rv, ma2ta, mee2rv, rv2mee
include(joinpath(@__DIR__, "../../src/SCPLib.jl"))
include(joinpath(@__DIR__, "../../examples/dionysus/dionysus_sdtr_setup.jl"))

N = 200
r = run_case(CONFIGS[1], N)
@printf("SD-x: %s, %d it, m_f = %.2f kg, δ_s(last) = %.4g\n", r.status, r.n_iter, r.mf_kg, r.sol.info[:δ_s][end])
x, u = r.sol.x, r.sol.u

ν_fixed = SCPLib.set_nonlinearity_index!(r.prob, x, u)[1:nx, :]

function eom_sigma!(dx, x, pu, t)
    eom_mee!(dx, x, (; params = pu.params, u = pu.u[1:4]), t)
    dx .*= pu.u[5]
    return nothing
end
u_σ = [u; fill(tof, 1, N - 1)]
prob_σ = SCPLib.ContinuousProblem(Clarabel.Optimizer, eom_sigma!, params, (x, u) -> -x[7, end],
                                  LinRange(0.0, 1.0, N), copy(x), copy(u_σ);
                                  ode_method = Vern7(), ode_ensemble_method = SciMLBase.EnsembleThreads())
νσ_all = SCPLib.set_nonlinearity_index!(prob_σ, x, u_σ)
ν_sigma = νσ_all[1:nx, :]

δ_s = r.sol.info[:δ_s][end]
labels = ("p", "f", "g", "h", "k", "L", "m")
println("\nradius δ_s/ν per element over nodes 1:N-1 (no shape clamp), δ_s = $δ_s")
@printf("%-3s  %-22s  %-22s  %s\n", "", "fixed time (min–max)", "with σ column (min–max)", "median ratio fixed/σ")
for j in 1:nx
    a = δ_s ./ ν_fixed[j, 1:N-1]; b = δ_s ./ ν_sigma[j, 1:N-1]
    @printf("%-3s  %9.3g – %-9.3g  %9.3g – %-9.3g  %6.2f\n", labels[j], minimum(a), maximum(a), minimum(b), maximum(b), median(a ./ b))
end
bσ = δ_s ./ νσ_all[nx + 5, 1:N-1]
@printf("σ    radius (TU): %.3g – %.3g; tied σ effective radius (min) = %.3g TU = %.3g d\n",
        minimum(bσ), maximum(bσ), minimum(bσ), minimum(bσ) * TU / 86400)
println("paper Fig. 13 ranges: p 0.01–0.055, f 0.015–0.065, g 0.015–0.05, h 20–140, k 5–35, L 0.02–0.05, m 0.1–0.6, σ 0.1–0.35")
