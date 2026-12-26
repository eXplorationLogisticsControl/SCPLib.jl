# State-dependent trust region

`SCvxStar` and `SCvx` can size the trust region of each variable at each node from the local
nonlinearity of the dynamics, following Bernardini, Baresi & Armellin (2024), *State-dependent
trust region for successive convex programming for autonomous spacecraft*, Astrodynamics 8(4).
Radii are small where the linearization is poor and large where the dynamics are close to linear.
The ratio test then scales one scalar, `δ_s`, instead of the radii themselves.

```julia
algo = SCPLib.SCvxStar(nx, N; trust_region_type = :state_dependent)
solution = SCPLib.solve!(algo, prob, x_ref, u_ref)
```

## Method

For shooting segment `k`, let `z = [x_k; u_k]` be the `n = nx + nu` decision variables that enter
it. The first- and second-order sensitivities of the segment end state are

```math
\Phi_{ij} = \frac{\partial x_{k+1,i}}{\partial z_j}, \qquad
\Psi_{ijl} = \frac{\partial^2 x_{k+1,i}}{\partial z_j \, \partial z_l}.
```

`Φ` is the usual state-transition matrix `[Φ_A Φ_B]`. `Ψ` is the second-order state-transition
tensor (STT), integrated from its variational equations. The nonlinearity index of variable `j`
in segment `k` is (paper Eq. (28))

```math
\nu_{jk} = \frac{\sum_i \sum_l |\Psi_{ijl}|}{\sum_i |\Phi_{ij}|},
```

and the radius of variable `j` at node `k` is

```math
\Delta_{jk} = \operatorname{clamp}\!\bigl(\delta_s \cdot \operatorname{clamp}(1/\nu_{jk},\, r_{\min},\, r_{\max}),\; \Delta_{\min},\, \Delta_{\max}\bigr).
```

- `ν = 0` (linear dependence, or a variable that does not enter the segment) gives the shape `r_max`.
- `ν = Inf` (zero first-order sensitivity with non-zero curvature) gives `r_min`, with a one-time
  warning.
- The state at the last node `N` has no outgoing segment and copies the shape of node `N-1`.

The shape `1/ν` is recomputed on every relinearization, i.e. after every accepted step. Between
relinearizations only `δ_s` moves. The ratio test shrinks it by `alphas[1]` or expands it by
`alphas[2]`, as it scales the uniform radius `Δ`, with the refinements below.

`δ_s` is shared by the state and control trust regions and kept within `δ_bounds`. For a given
shape, only part of that range moves any radius (outside it every radius sits at `Δ_min` or
`Δ_max`). A shrink or expand scales `δ_s` within that part until some radius changes, and the
at-bound and ceiling tests (collapse, `:stationary` steps) use its ends, so a step never repeats an
identical subproblem. `δ_s` itself is not clamped into that part, so it carries over unchanged when
the shape changes at the next relinearization.

## Settings

| Keyword (`SCvxStar` / `SCvx`) | Default | Meaning |
| --- | --- | --- |
| `trust_region_type` | `:uniform` | `:state_dependent` enables this mode |
| `Δ0` | `1.0` | initial `δ_s` (must be a positive finite scalar in this mode) |
| `δ_bounds` | `Δ_bounds` | bounds on `δ_s` |
| `tr_shape_bounds` | `(1e-3, 1e3)` | bounds `(r_min, r_max)` on the shape `1/ν` |
| `Δ_bounds` | algorithm default | bounds on every radius |
| `use_trustregion_control` | `false` | also bound the controls `u` |
| `tr_u_rows` | `nothing` (all rows) | rows of `u` bounded by the control trust region |
| `Δ0_u` | — | ignored in this mode (one `δ_s` is shared), with a warning |

`ContinuousProblem` gets three more keywords:
- `stt_reltol` and `stt_abstol`, the ODE tolerances of the STT pass. They default to
  `max(ode_reltol, 1e-8)` and `max(ode_abstol, 1e-8)`. The shape is a heuristic, so it is
  integrated more loosely than the first-order linearization.
- `eom_stt!`, the right-hand side of the STT equations. By default (`nothing`) it is built from
  the `eom` with ForwardDiff (`get_continuous_stt_eom`) the first time it is needed.

The paper bounds the states and the time-dilation control σ, but not the thrust. To do the same,
put σ in a control row and select only that row:

```julia
algo = SCPLib.SCvxStar(nx, N; trust_region_type = :state_dependent,
                       use_trustregion_control = true, tr_u_rows = [σ_row])
```

Without `use_trustregion_control`, the controls (including σ) are unbounded; `solve!` warns about
this when `nu > 0`.

The paper stops once an accepted step is small: at most `1e-3` in every state and `1e-2` in σ
(Algorithm 1, Table 1). `solve!` applies the same test with `tol_step` (states) and `tol_step_u`
(control rows), each a scalar or a vector with one entry per row (`Inf` skips a row). It also
requires the step to be an accepted ratio step (not a restoration step) with `χ ≤ tol_feas`, and it
compares with `≤` where the paper uses `<`:

```julia
sol = SCPLib.solve!(algo, prob, x_ref, u_ref; tol_step = 1e-3,
                    tol_step_u = [i == σ_row ? 1e-2 : Inf for i in 1:nu])
```

The solve then returns `:Optimal` with `solution.info[:converged_by] == :step`. This test is
weaker than SCPLib's default optimality test: a small trust region also gives small steps. See
the bottleneck caveat below.

## Output

- The iteration log shows `δ_s` in the trust-region column.
- `solution.info[:δ_s]` holds `δ_s` at each stored iteration.
- `solution.info[:Δ]` holds the state radii (`nx × N`) used at each iteration.
- `prob.lincache.ν` holds the nonlinearity index of the last relinearization.

## Supported problems

- `ContinuousProblem` with `shooting_method = :multiple` only. `ImpulsiveProblem`, `MixedProblem`
  and forward-backward problems are rejected when `solve!` is called;
  `SCvxStar(...; shooting_method = :forwardbackward)` is rejected at construction.
- `SCvxStar` and `SCvx` only. `ProxLinear` and `FixedTRWSCP` have no adaptive trust region.
- The first-order linearization is unchanged, including user-supplied `eom_aug!`. The nonlinearity
  index comes from a separate STT propagation (of `eom_stt!`, by default built from the eom passed
  to `ContinuousProblem` with ForwardDiff). It runs only on relinearization.
- A user-supplied `set_dynamics_cache!` still gets `ν` computed. A user-supplied
  `set_linearized_constraints!` replaces the whole default, so it must call
  `SCPLib.set_nonlinearity_index!(prob, x_ref, u_ref)` itself. Otherwise `ν` stays stale (`NaN`)
  and `solve!` raises an error.

## Cost

The STT has `nx (1 + n + n²)` entries, against `nx (1 + n)` for the first-order propagation, and
its right-hand side needs the Hessian of the dynamics. For the CR3BP (`nx = 6`, `nu = 4`) one
segment costs about 15× the first-order propagation. Each accepted step pays one extra
propagation. On the CR3BP transfer below (`N = 100`, SCvx*, `tol_feas = 1e-5`, default
`tol_opt = 1e-4`), the state-dependent mode converges in 16 iterations instead of 45, but takes
about 2.1 s instead of 0.7 s of warm wall time; the extra time is almost all in the reference
update. `dev/benchmarks/cr3bp_sdtr.jl` reproduces this. (With the tighter tolerances of the
example, `tol_opt = tol_feas = 1e-6`, it is 19 iterations instead of 45.)

## Caveats

- **Units.** `ν_jk` sums `|Ψ_ijl|` over variables `l` with different units, so it depends on the
  scaling of the variables. Nondimensionalize states and controls.
- **Mesh.** `ν` depends on the segment length, so clustered meshes get larger radii where the
  nodes are dense.
- **Tied variables.** A variable that is shared by all segments through equality constraints,
  e.g. a time-dilation control σ copied into every control column, gets the smallest of its
  per-segment radii. This matches the paper, which bounds its single σ by one constraint per node
  (Eq. (34)). A single segment where the first-order sensitivity to σ nearly vanishes (for
  example, a trajectory that starts at an equilibrium) can then freeze σ for the whole solve.
- **Bottleneck nodes.** The step is limited by the nodes with the largest `ν`. When their radii
  are much smaller than the rest, the predicted decrease can become as small as the merit-function
  noise from integration tolerances. The ratio test then stays in its "keep" band and the solve
  advances in very small steps. On the pendulum swing-up of the paper (§4.1), together with the
  tied σ above, this stops the state-dependent mode from meeting SCPLib's default optimality
  test: none of 16 runs
  (SCvx*/SCvx, fixed and free time, `Δ0` from 0.01 to 10) converges in 300 iterations, while the
  uniform mode converges in 14 of them (22–162 iterations); see
  `dev/benchmarks/pendulum_sdtr.jl`. Narrower `tr_shape_bounds`, e.g. `(0.1, 10)`, help in some of
  these cases but not all. With the paper's step-size stopping rule (`tol_step`, `tol_step_u`
  above), SCvx in this mode stops after 25 iterations with J ≈ 4.55 (free time) and 4.53 (fixed
  time). The paper reports 21 iterations and J = 4.537 / 4.534. SCvx* needs 46 iterations (free
  time). See `dev/benchmarks/pendulum_paper_criterion.jl`.
- **Constraints.** Only the dynamics drive `ν`. The nonlinearity of `g_noncvx` and `h_noncvx` is
  ignored.

## Example

`examples/cr3bp/ex_scvxstar_cr3bp_state_dependent_tr.jl` solves the L2 halo-to-halo low-thrust
transfer of the [Basic OCP](../ocp_basic_cr3bp.md) tutorial in both modes. It then plots the radii
along the converged trajectory (compare paper Figs. 13 and 18).

```julia
algo = SCPLib.SCvxStar(nx, N; w0 = 1e4, trust_region_type = :state_dependent)
solution = SCPLib.solve!(algo, prob, x_ref, u_ref; tol_opt = 1e-6, tol_feas = 1e-6, maxiter = 100)

Δ_last = solution.info[:Δ][end]     # state radii at the last iteration, nx × N
```

![State-dependent trust region on the CR3BP transfer](../assets/cr3bp_state_dependent_tr.png)

The smallest position radius drops from about 5 at the ends of the transfer to about 0.17 in the
middle (a factor of about 30), where the trajectory passes closest to the Moon. The velocity radii
mostly sit at `Δ_max = 10` and dip only there, to about 4 at the lowest.
