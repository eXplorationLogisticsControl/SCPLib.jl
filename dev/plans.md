# Branch `19-state-dependent-trust-region` (issue #19)

## Status w.r.t. `main` (2026-12-25)

- Rebased onto `main` @ `d6f8c66`, then the original 7 commits were squashed into 2. The CUT
  add/remove is gone; authorship and dates are kept. The pre-squash history is in the local
  branch `backup/19-pre-squash`. Force-pushed on 2026-12-25 (remote = `b125ee6` at that time).
- Commits on top of `main`:
  - `Move dynamics into src/dynamics/`
  - `Add ForwardDiff-through-ODE STM utilities (naive & slow)`: `get_stm_x_adode`,
    `get_stm_u_adode`, `get_stm_adode` in `src/dynamics/stm_utils.jl`, tests, `DiffResults` dep.
  - Step 0 (below): unused tuple cache methods removed; `get_stt_adode` oracle added.
  - Step 1 (below): STT variational equations (`src/dynamics/stt.jl`, `test/test_stt.jl`).
  - Review fixes for steps 0–1.
  - Step 2: nonlinearity index from a separate STT pass.
  - Step 3: state-dependent trust-region struct and logic.
  - Review fixes for steps 2–3.
  - Step 4: state-dependent mode in `solve!` (SCvx, SCvx*).
  - Step 5: solver-level tests and benchmark scripts (`dev/benchmarks/`).
  - Step 6: docs page and CR3BP example.
  - Paper recheck; step 7: step-size stopping test (`tol_step`, `tol_step_u`), strict pendulum test.
  - (Steps 2–7 are local, not yet pushed.)
- **All steps are implemented.** The pendulum benchmark does not meet SCPLib's default optimality
  test, but with the paper's step-size stopping rule (step 7) it reproduces the paper. See "Paper
  recheck" under "Step 5 benchmark findings", "Step 7", and "Handoff notes" at the end.

---

## Plan: state-dependent trust region (Bernardini, Baresi & Armellin 2024)

### The method in one page

For each shooting segment `k`, with the decision variables entering it written `z = [x_k; u_k]`
(`n = nx + nu`), take the second-order expansion of the segment end state `x_{k+1}(z)`:

- first order: `Φ[i,j] = ∂x_{k+1,i}/∂z_j` (`nx × n`, i.e. `[Φ_A Φ_B]`, which SCPLib already computes)
- second order: `Ψ[i,j,l] = ∂²x_{k+1,i}/∂z_j∂z_l` (`nx × n × n`, the state-transition tensor, STT).
  This is the full second derivative, not a DA polynomial coefficient (that would carry a ½ on the
  diagonal terms).

Nonlinearity index of variable `j` at node `k` (paper Eq. (28)/(30)):

    ν[k,j] = Σ_i Σ_l |Ψ[i,j,l]|  /  Σ_i |Φ[i,j]|

State-dependent radius (Eqs. (31)–(35)): `Δ[j,k] = δ_s / ν[k,j]`. `δ_s` is **one** scalar (the
largest nonlinearity accepted), shared by the state and σ trust regions, and replaces the scalar
`Δ` of the standard adaptive trust region. The ρ-test shrinks or expands `δ_s` exactly as SCPLib
scales `Δ` today (Algorithm 1). The *shape* `1/ν` is recomputed only when the reference changes,
i.e. on every relinearization.

### Decisions (agreed 2026-12-25)

| Topic | Decision |
|---|---|
| Second-order sensitivities | STT variational equations (ForwardDiff Hessian of `f` by default; user-supplied option later) |
| Problem types | `ContinuousProblem` with `shooting_method = :multiple` only. Impulsive/mixed/forward-backward later |
| Variables | States `x` always. Controls `u` too when `use_trustregion_control = true` (covers σ when it is a control column, as in the paper), restricted to selected rows (see 5 below) |
| Algorithms | `SCvxStar` and `SCvx` (both go through `trust_region.jl`) |

### Design choices (revised after the adversarial review; flag if you disagree)

1. **Literal Eq. (28).** The numerator sums `|Ψ[i,j,l]|` over *all* `l`. The denominator is the
   entry-wise 1-norm `Σ_i |Φ[i,j]|`. The reviewer confirmed both readings against the paper.
2. **Two-sided bounded shape.** Use `shape[j,k] = clamp(1/ν[k,j], r_min, r_max)`:
   - `ν = 0` (linear dependence), and `0/0` (a variable that does not enter the segment), give `r_max`.
   - `ν = Inf` (zero first-order sensitivity with non-zero curvature) gives `r_min`, with a
     one-time warning.
   - Any other non-finite value is an error. **`NaN` must never reach `Δ`**: it is the
     mixed-problem "unused slot" marker.

   The upper bound keeps `δ_s → 0` shrinking every radius. The lower bound stops one degenerate
   column from freezing a variable. Example: the pendulum starts at the equilibrium with `u = 0`,
   so `∂x/∂σ = 0` while `∂²x/∂σ∂·` is not. Because σ is tied across segments, freezing it in one
   segment would freeze it everywhere. Bounding the shape on both sides also keeps the
   per-iteration norms uniformly equivalent, which the SCvx/SCvx* convergence argument needs.
   New kwargs: `tr_shape_bounds = (r_min, r_max)`.
3. **`δ_s` has its own bounds**, `δ_bounds`, separate from the radius bounds `Δ_bounds`; they
   are in different units. Radii are `Δ = clamp.(δ_s .* shape, Δ_bounds...)`.
   - At the ceiling: `δ_s ≥ δ_max` **or** every used radius `≥ Δ_max`.
   - At the lower bound: `δ_s ≤ δ_min` **or** every used radius `≤ Δ_min`.

   Without the "or" clauses, an expand (or shrink) that only moves `δ_s` inside the clamp
   re-solves the identical subproblem many times.
4. **One `δ_s`** for both `tr` and `tr_u`, as in the paper's Eqs. (33)–(35). In this mode `Δ0` is
   the initial `δ_s`, and `Δ0_u` is ignored with a warning if set. A Vector or Matrix `Δ0` is
   rejected. In this mode the `Δ0` default becomes the paper's `1.0`.
5. **Control-row mask.** The paper bounds the states and σ, not the thrust. Add
   `tr_u_rows::Union{Nothing,Vector{Int}}` (default `nothing`, meaning all rows). Constraints are
   built only for the selected rows, never by passing `Inf`. In state-dependent mode, with
   `use_trustregion_control = false` and `nu > 0`, warn that u (and σ) are unbounded.
6. **Last node `N`.** `x_N` has no outgoing segment: it enters the dynamics constraint only
   linearly. It copies node `N-1`'s shape. `tr_u` column `N` is never used (u has `N-1` columns),
   so no rule applies there.
7. **A separate Ψ pass; Φ unchanged.** In state-dependent mode the existing first-order
   propagation (`eom_aug!`, with any user-supplied analytic Jacobians) runs unchanged. On reference
   updates only, an *additional* STT propagation gives Ψ. Reasons:
   - The linearization is identical in both modes, so a `shape ≡ 1` run can reproduce uniform
     mode exactly (the invariance test).
   - User `eom_aug!` paths are not bypassed.
   - The big Ψ block cannot tighten the step size of the Φ propagation. The Ψ pass gets its own
     looser tolerances (`stt_reltol`, `stt_abstol`), since the shape is a heuristic.

   The cost is one extra propagation per accepted step.
8. **Flag lifecycle.** Every `solve!` (all four algorithms) sets
   `prob.compute_nonlinearity_index` explicitly on entry: `true` only for SCvx/SCvx* in
   state-dependent mode, `false` otherwise. This keeps the flag from leaking into a later solve
   with another algorithm. The exported `get_trajectory_augmented` keeps its current return layout.
9. **Units / mesh caveats (documented, not solved).**
   - `ν[k,j]` has units `1/[z_l]` summed over mixed `l`, so nondimensionalize the variables.
   - `ν` depends on segment length, so clustered meshes get larger radii where nodes are dense.
   - σ tied across segments effectively takes the smallest radius over all segments.
   - Only dynamics drive `ν`; `g_noncvx`/`h_noncvx` nonlinearity is ignored in v1.

### Implementation steps

**0. Branch cleanup** ✅
- Squash away the CUT add/remove (done, see status).
- Delete the unused `stms::Vector{Tuple}` cache methods in `src/linearization.jl`: buggy, and
  they did not dispatch.
- Add `get_stt_adode` (nested ForwardDiff through the solve) in `stm_utils.jl` as a **test
  oracle** for the STT. Test it against the first-order helper and central differences of `Φ`.

**1. STT variational equations (`src/dynamics/stt.jl`)** ✅
- `get_continuous_stt_eom(eom, nx, nu)` returns `eom_stt!(dy, y, p, t)` with
  `y = [x; vec(Φ); vec(Ψ)]`, `Φ` (`nx×n`), `Ψ` (`nx×n×n`), `p = (; params, u)`. It supports
  in-place `eom!(dx, x, p, t)` and out-of-place `eom(x, p, t)`. With `y_aug = [x; u]` and `u' = 0`:

      Φ' = F_y Φ_y = f_x Φ + [0 f_u]
      Ψ'[i,a,b] = Σ_α f_x[i,α] Ψ[α,a,b] + Σ_{α,β} F_yy[i,α,β] Φ_y[α,a] Φ_y[β,b]

  Here `F_y = [f_x f_u]`, `Φ_y = [Φ; 0 I]`, initial `Φ = [I 0]`, `Ψ = 0`. ForwardDiff
  (Jacobian of the Jacobian) gives `F_yy`. Work buffers take the dual eltype, and the closure
  captures no shared buffers, so it is safe with `EnsembleThreads`.
- `init_continuous_stt_state(x0, nx, nu)` and `unpack_continuous_stt_state(y, nx, nu) -> (x, Φ, Ψ)`.
- Tests compare the equations against the `get_stt_adode` oracle and the existing STM path. The
  test dynamics have the control inside `cos` plus a time-dilation control, so the `f_xu`, `f_uu`
  and σ-cross blocks of `F_yy` are all non-zero.
- Measured warm cost (CR3BP with `nx=6, nu=3`, so 546 entries vs 60 for the STM; Vern7; one segment):

  | Tolerance | Segment | STT | STM |
  |---|---|---|---|
  | 1e-12 | 0.5 TU | 9.3 ms, 33 steps | 0.63 ms, 24 steps |
  | 1e-8 | 0.5 TU | 2.5 ms, 12 steps | 0.13 ms, 9 steps |

  That is roughly 15–20× per segment, and the Ψ block adds steps. After the review fix that
  fuses `f`, `F_y`, `F_yy` into one nested pass: 6.0 ms at 1e-12 and 2.1 ms at 1e-8 (≈15×). This supports choice 7: run Ψ
  in a separate pass with looser tolerances. The F_yy evaluation (nested duals) dominates; a
  hand-written or symmetric-only Hessian is the obvious optimisation.

**2. Linearization cache and the Ψ pass (`src/linearization.jl`, `src/continuous_problem.jl`, `src/nlconstraints.jl`)** ✅
- `MultipleShootingCache`: add `ν::Union{Nothing,Matrix{Float64}}` (`(nx+nu) × (N-1)`).
- `ContinuousProblem`: add fields `eom_stt!` (kwarg, built lazily by `get_continuous_stt_eom`),
  `stt_reltol`, `stt_abstol` and `compute_nonlinearity_index::Bool = false`.
- New public `set_nonlinearity_index!(prob, x_ref, u_ref)`:
  - fill `lincache.ν` with `NaN`;
  - run the ensemble STT propagation (same `prob_func` pattern as `get_trajectory_augmented`);
  - write `ν[:,k] = nonlinearity_index(Φ, Ψ)`.

  Call it from `set_linearized_constraints!` when the flag is on. User overrides of
  `set_dynamics_cache!`/`set_linearized_constraints!` can call it themselves. After
  relinearization, `solve!` errors if `ν` still holds `NaN` (catches a stale or missing `ν`).
- New pure function `nonlinearity_index(Φ, Ψ) -> Vector` (Eq. (28)), unit-tested on its own,
  including the `0/0` and `x/0` columns.

**3. Trust-region struct and logic (`src/trust_region.jl`)** ✅
- `TrustRegions`: add `δ_s::Float64` and `shape::Matrix{Float64}`, plus an outer
  `TrustRegions(Δ, Δ_type)` constructor so the existing outer constructors keep working.
  Repurpose `:StateDependent`, and drop the unused `x_dependent` flag of the matrix constructor.
- `set_trust_region_shape!(algo, prob)`:
  - build `shape` for `tr` (rows `1:nx` of `ν`, node-`N` rule) and for `tr_u` (rows `nx+1:end`,
    masked by `tr_u_rows`);
  - refresh `Δ` by **allocating a new matrix** (`solution.info[:Δ]` pushes by reference).
- Make these mode-aware:
  - `update_trust_region!`: scale `δ_s` within `δ_bounds`, refresh `Δ`, and return whether any
    radius changed.
  - `clamp_trust_region!`, `trust_region_at_lower_bound`, `trust_region_at_ceiling`: use the
    "or" definitions in 3 above.
  - `trust_region_dual_bound`: per-entry ceiling `clamp(δ_max * shape, Δ_bounds...)`.
  - `add_control_trust_region!`: only the `tr_u_rows`.
  - `ensure_trust_region_control!`: build the state-dependent `tr_u` in this mode.
  - `Base.show` of `TrustRegions` and of both algorithms (they print `tr.Δ[1,1]`): print the mode
    and `δ_s`.
- Uniform mode must produce identical iterate histories (see tests).

*As implemented (steps 2–3), where it differs from or adds to the text above:*
- `nonlinearity_index` maps `0/0 → 0` (not `NaN`, which is the stale marker) and `x/0 → Inf`;
  non-finite `Φ`/`Ψ` throws. The `clamp(1/ν, r_min, r_max)` rule then gives `r_max` / `r_min`.
- `set_linearized_constraints!` NaN-fills `ν` **before** dispatching (so a full override that
  forgets the hook leaves `ν` stale), and computes it in the default path also when only
  `set_dynamics_cache!` is overridden. The "errors if `ν` holds NaN" check lives in
  `set_trust_region_shape!`, which step 4 calls right after relinearization.
- A failed STT segment (`retcode`) throws instead of leaving a stale column.
- Defaults: `stt_reltol/abstol = max(ode tol, 1e-8)`, `δ_bounds = Δ_bounds`,
  `tr_shape_bounds = (1e-3, 1e3)` (accepted by the user for now, 2026-12-25; may be tuned
  with the pendulum benchmark in step 5).
  `δ_bounds`, `tr_shape_bounds` and `Δ_bounds` are validated (`0 < lo ≤ hi < Inf`) only in
  state-dependent mode; `Δ0` there must be a positive finite scalar.
- **Effective `δ_s` range (after the code review, refines choice 3).** `δ_s` is kept in
  `effective_scale_bounds(algo) = [max(δ_min, min_j Δ_min/shape_j), min(δ_max, max_j Δ_max/shape_j)]`
  over the used entries (pinned to one value in `δ_bounds` if that range is empty). Outside it every
  radius is saturated, so clamping there never changes the radii. `set_trust_region_shape!` and
  `clamp_trust_region!` clamp into it; `update_trust_region!` scales within it, and keeps scaling
  until some radius changes or the end is reached (only matters when the shape spread exceeds
  `Δ_max/Δ_min`, which leaves gaps); the at-bound/ceiling predicates test its ends (plus the
  radius "or" clauses) and the dual-bound ceiling uses its upper end. With shape ≡ 1 and
  `δ_bounds = Δ_bounds` all of this reduces to uniform mode.
- The algorithm kwargs and struct fields (`trust_region_type`, `δ_bounds`, `tr_shape_bounds`,
  `tr_u_rows`) were added in step 3, since the trust-region logic reads them;
  `build_trust_regions` validates them for both algorithms. The mode is stored once, as
  `algo.tr.Δ_type == :StateDependent`. Until step 4, `solve!` errors in this mode.
- `tr_u_rows` also works in uniform mode. It is implemented with `NaN` radii (the existing
  unused-slot marker), so every predicate, the dual bound and `trust_region_active` skip those
  rows; `add_control_trust_region!` switches to a `[k, i]` `SparseAxisArray` only when a `NaN`
  is present, so unmasked uniform runs build the same constraints as before.
- In state-dependent mode, column `N` of `tr_u` is `NaN` (unused).
- `show(::SCvxStar)` no longer fails when `w` is still `nothing` (pre-existing bug).
- Uniform-mode regression: iterate histories (`x`, `u`, references, `Δ`, `tr_u.Δ`, TR-active
  flag at every iteration) of 23 existing test files are bit-identical before/after step 3.

**4. Algorithms (`src/algorithms/scvxstar.jl`, `src/algorithms/scvx.jl`; flag reset also in `fixedtrw.jl`, `proxlinear.jl`)**
- New kwargs: `trust_region_type::Symbol = :uniform` (or `:state_dependent`), `δ_bounds`,
  `tr_shape_bounds`, `tr_u_rows`.
- In `solve!`: validate (`ContinuousProblem`, `:multiple`, scalar `Δ0`) and set the flag
  (choice 8).
- In the reference-update branch, call `set_trust_region_shape!(algo, prob)` between
  `set_linearized_constraints!` and `set_trust_region_constraints!` (scvxstar.jl ~L461–462,
  scvx.jl ~L319–320). The TR-only branch needs no change: the shape is stored and only `δ_s`
  moves.
- Iteration printout: show `δ_s` in the Δ column. Also store `solution.info[:δ_s]`.

**5. Tests (`test/`)**
- `test_stt.jl` (step 1): STT equations vs the oracle, and a layout check that `Φ_A`/`Φ_B` from
  the STT equal those from `eom_aug!`.
- `test_nonlinearity_index.jl`:
  - a linear system gives `ν = 0` and shape `r_max`;
  - a hand-computed small example;
  - the `0/0` and `x/0` columns;
  - the node-`N` rule.
- `test_trust_region_state_dependent.jl` (unit level, no solver):
  - `δ_s` scaling and clamping;
  - at-bound and ceiling predicates, including the clamp-saturated "or" cases;
  - the dual bound;
  - `solution.info[:Δ]` entries are distinct objects.
- Invariance: in state-dependent mode with the shape forced to `≡ 1`, `δ_bounds = Δ_bounds` and
  `Δ0 = δ_s0`, the iterate history (`x`, `u`, `ρ`, `Δ`) equals uniform mode exactly.
- Regression: compare uniform-mode iterate histories before and after the change on 2–3 existing
  tests, not just pass/fail.
- Flag lifecycle: a state-dependent solve followed by a uniform solve on the same problem. The
  second solve must not run the STT pass.
- Pendulum benchmark (paper §4.1, Eq. (36)), fully specified:
  - dynamics `θ' = σψ`, `ψ' = σ(-sin θ + 0.5u)` on `τ ∈ [0,1]`, `g/l = 1`, `T_max = 0.5`;
  - boundary conditions `(0,0) → (π,0)`, `|u| ≤ 1`;
  - objective `σ Σ ũ_k` with slack `|u_k| ≤ ũ_k ≤ 1` (in a linearized form for the free-time case);
  - initial guess: linear states, `u = 0`, `σ = 5π`; N = 100; Clarabel;
  - paper settings: `rhos = (0, 0.25, 0.9)`, `alphas = (2, 2)`, `δ_s0 = 1`.

  Checks:
  - the free-time case converges with cost ≈ 4.53 (loose, since the paper uses a different SCvx
    variant);
  - the fixed-time case (`σ = 5π`) is compared against SCPLib's own uniform-mode result;
  - record iteration counts for uniform vs state-dependent mode, over a sweep of initial `Δ0`
    (the paper's Table 2 shows uniform mode failing for some Δ).
- Benchmark gate (not a CI test): CR3BP with N = 100, wall-time of state-dependent vs uniform
  mode, reported in the PR.

**6. Docs and examples**
- Docs page `docs/src/advanced/state_dependent_trust_region.md`: method, kwargs, supported
  problems, and the caveats in choice 9.
- Example: CR3BP transfer in state-dependent vs uniform mode, plotting radii along the trajectory
  (cf. paper Figs. 13, 18).

*As implemented (steps 4–6):*
- `prepare_trust_region_mode!(algo, prob; verbosity)` runs first in `solve!` of SCvx/SCvx*: it
  clears the flag, validates (`ContinuousProblem`, `:multiple`; `ArgumentError` otherwise), warns
  (choice 5) when `nu > 0` without a control TR (replacing the generic "TR only bounds x" warning
  in this mode), then sets the flag. `set_nonlinearity_index_flag!(prob, flag)` dispatches: a no-op
  for `false` and an `ArgumentError` for `true` on the other problem types. FixedTRW and ProxLinear
  call it with `false` on entry. `SCvxStar(...; shooting_method = :forwardbackward)` with
  `:state_dependent` is rejected at construction.
- `set_trust_region_shape!` sits between `set_linearized_constraints!` and
  `set_trust_region_constraints!` in the reference-update branch (no-op in uniform mode).
- The log header shows `δ_s` instead of `r_i` and prints the `δ_s` value; `solution.info[:δ_s]`
  exists only in this mode. The collapse warning names `δ_s` in this mode.
- Uniform-mode regression: iterate histories (`x`, `u`, references, `tr.Δ`, `tr_u.Δ`, TR-active
  flag) of 22 test files (1006 iterations) are bit-identical between `4d23904` and step 4.
- Tests (`test/test_scp_state_dependent.jl`): shape ≡ 1 invariance (`tr_shape_bounds = (1, 1)`)
  vs uniform for SCvx* and SCvx (x, u, J0, ΔJ, accept, Δ, tr_u.Δ identical); `solution.info`
  entries never change after they are pushed, and radii equal `clamp(δ_s·shape)` at every callback;
  validation; flag lifecycle (SD solve, then SCvx/FixedTRW/ProxLinear solves clear the flag and run
  no STT pass, checked with a sentinel `ν`); log output; pendulum sanity checks (below).
- The unit tests planned for `test_nonlinearity_index.jl` / `test_trust_region_state_dependent.jl`
  already existed from steps 2–3.
- `examples/Project.toml` and `docs/Project.toml` lacked `DiffResults` (a root dependency since
  the STM-utilities commit), so no example loaded on this branch; added.
- Docs: `docs/src/advanced/state_dependent_trust_region.md` (+ STT section in
  `api_problems.md`). `docs/build` (tracked) was not rebuilt.

*Step 5 benchmark findings (2026-12-25):*
- **CR3BP gate** (`dev/benchmarks/cr3bp_sdtr.jl`, N = 100, SCvx*, warm): uniform 45 iterations,
  0.73 s; state-dependent 16 iterations, 2.07 s (1.88 s in reference updates); with a control TR
  16 iterations, 1.70 s. Same optimum (J = 8.21113).
- **Pendulum** (`dev/benchmarks/pendulum_sdtr.jl`, paper settings, `tr_u_rows = [σ]`, N = 100,
  maxiter 300, tol_opt 1e-6). The plan expected the free-time case to converge with J ≈ 4.53.
  **It does not converge in 300 iterations in state-dependent mode**, for any Δ0 ∈ {0.01, 0.1, 1, 10},
  free or fixed time, SCvx* or SCvx (status `:Feasible`, J = 4.42–4.89). Uniform mode converges
  in 22–70 iterations except at Δ0 = 10 (162 iterations once, no convergence in 2 of 4 cases), J = 4.37–5.22 (several
  local minima). (The cost here is c(1) = σ∫ũ dτ via an integral state; it need not match the
  paper's discretization of σΣũ_k.) The state-dependent fixed-time J (4.42 with SCvx, Δ0 = 0.1,
  150 iterations) is within 0.002 of the uniform result, which is what the CI test checks.
  Two causes, diagnosed by instrumenting the solves:
  1. **Tied σ.** σ is copied into every control column and tied by equality constraints, so its
     effective radius is the minimum over segments of `δ_s/ν_σ,k`. The first segment starts at the
     equilibrium (θ = ψ = 0, u = 0), where `∂x/∂σ ≈ 0`: `ν_σ,1 = Inf` at the initial guess
     (shape r_min = 1e-3) and ≈ 3500 later. σ is effectively frozen near 5π. A prototype that
     gives tied rows one shape from the ratio of sums `Σ_k Σ_il |Ψ_k[i,σ,l]| / Σ_k Σ_i |Φ_k[i,σ]|`
     (which is Eq. (28) applied to σ as one variable of the stacked map) let free-time SCvx*
     converge for Δ0 = 0.1 and 1 (62 / 64 iterations, J = 4.37 / 4.39), but not SCvx, and does
     nothing for the fixed-time case.
  2. **Bottleneck nodes / "keep" band.** A few θ nodes with large ν (e.g. nodes 29, 30, 51)
     get radii ~7× below the mean θ radius and limit every step. The predicted decrease drops to
     ~4e-5, the size of the merit noise from integration-level defects (`w Σ|g|`, |g| ~ 1e-9 over
     297 entries), so ρ stays ≈ 0.4–0.85, inside (ρ₂, ρ₃) = (0.25, 0.9): δ_s neither shrinks nor
     expands and the solve creeps. SCPLib's default ρ thresholds do not fix it.
  `tr_shape_bounds = (0.1, 10)` helps some cases (free-time SCvx* converges for Δ0 = 1, 10;
  fixed-time SCvx for Δ0 = 0.1, 10) but fixed-time SCvx* still never converges; (1e-2, 1e2) is
  close to the default. The default `(1e-3, 1e3)` was therefore left unchanged.
- **Open decisions:** superseded by "Paper recheck" below.

*Paper recheck (2026-12-25), from the full text (`dev/ref/Bernardini et al. 2024 - …pdf`, untracked):*
- **ν matches.** Eq. (28)/(30): `ν_ij = Σ_i Σ_k |a_ij,k| / Σ_i |φ_ij|`, where `a_ij,k` is the
  coefficient of `δz_k` in the first-order expansion of the STM entry `φ_ij`, i.e. `Ψ[i,j,k]` (no ½).
  Same as `nonlinearity_index`. Radii Eq. (32)–(33): `Δ_ij = 1/ν_ij`, constraint
  `|z_ij − ẑ_ij| ≤ δ_s Δ_ij`, with `δ_s0 = 1` and **no clamp on the shape** (SCPLib adds
  `tr_shape_bounds` and `Δ_bounds`).
- **σ's radius is the minimum over segments, as in SCPLib.** σ is one variable. ν is computed for
  σ in every segment map `T(δz_i, δu_i, δσ)`, and Eq. (34) imposes `|σ − σ̂| ≤ δ_s Δσ_i` *for every
  node i*. So σ's effective radius is `δ_s min_i Δσ_i`, which is what the tied `u[3,k] == u[3,1]` rows
  give in SCPLib. The paper's σ is nearly frozen too: Fig. 6 shows σ between 15.68 and 15.715 over 20
  iterations, and the free-time DACX result is tf = 15.680 (5π = 15.708). **The ratio-of-sums
  prototype would therefore depart from the paper.** It is an extension, not a fix.
- **Pendulum cost.** Eq. (36a): `J = ∫ ‖u‖ dν`, with dynamics Eq. (29) (g/l = 1, T_max = 0.5) and
  (36e) `0 ≤ u ≤ 1` (the norm slack ũ). Discretized in Eq. (14) as `J = σ Σ_{i=1}^{N-1} ũ_i` (no Δτ
  written) and linearized in Eq. (15)/(35a) as `L = Σ σ̂ ũ_i + Σ σ ũ̂_i` (constant dropped). The
  reported values (DACX 4.537 / 4.534; GPOPS-II 3.749 free time, 3.952 fixed time) are on the
  `∫|u| dt` scale, so SCPLib's `c(1) = σ∫ũ dτ` is comparable. GPOPS-II finds lower costs, so DACX's
  4.53, like SCPLib's 4.37–5.2, is a local minimum. Differences: SCPLib's map also has the integral
  state c and the slack ũ, which add small terms to `ν_σ`. N is not given for Tables 2–3 (the Fig. 7
  sweep uses N = 50–200 and δ_s0 = 0.1–1). The initial guess is the same as SCPLib's (linear θ, ψ = 0,
  u = 0, σ = 5π).
- **The real difference is the stopping rule.** Algorithm 1 / Table 1: stop when the accepted step
  is small, `max|ẑ − z*| < tol_z = 1e-3` and `|σ̂ − σ*| < tol_σ = 1e-2`, with N_max = 30. Other
  settings: ρ = (0, 0.25, 0.9), α = 2 for shrink and expand, λ = 1e3, `γ` = ess sup (∞-norm) of the
  defects. Small radii make small steps, so this rule is much weaker than SCPLib's `tol_opt`. Judged
  by it (`dev/benchmarks/pendulum_paper_criterion.jl`, δ_s0 = 1, N = 100), **SCPLib reproduces the
  paper**:

  | Run | Paper rule met | J there | σ | Paper (DACX) |
  |---|---|---|---|---|
  | SCvx, state-dependent, free time | it 25 | 4.548 | 15.652 | 21 it, 4.537, 15.680 |
  | SCvx, state-dependent, fixed time | it 25 | 4.531 | 5π | 21 it, 4.534 |
  | SCvx*, state-dependent, free / fixed | it 46 / 53 | 4.589 / 4.570 | | |
  | SCvx, uniform, free / fixed | it 28 / 25 | 4.385 / 4.400 | | |

  With SCPLib's optimality test, the same state-dependent runs creep to 300 iterations (cause 2
  above). The paper's own SCvx baseline (Tables 2–3: free time converges for Δ = 2, 5 only, and
  costs 5.07–5.24) is worse than SCPLib's uniform mode. The benefit the paper claims for the pendulum
  is robustness: Fig. 7 reports 0 failures in 100 runs vs 10 % for SCvx.
- **Open decisions (for the user), revised** (answered 2026-12-25, see "Step 7" below):
  1. Add a step-size stopping option to SCvx/SCvx* (e.g. `tol_step` on the accepted
     `max|Δx|` (+ a separate tolerance for selected control rows like σ), stopping with a status such as
     `:StepTolerance`), so the paper's setup can be reproduced? This is the change that makes the
     pendulum "converge" as in the paper.
  2. Make the pendulum CI test strict once (1) exists (require the paper rule to be met within
     ~30–50 iterations, J ≈ 4.53 ± 0.05), and drop the `@test_broken`? Or keep the current
     feasibility/cost-band test and document that SCPLib's optimality test is stricter.
  3. Tied-row aggregation (ratio of sums): optional extension beyond the paper. Recommend not doing
     it unless σ freezing hurts a real problem.
  4. `tr_shape_bounds` default `(1e-3, 1e3)`: the paper has no clamp. Recommend keeping it, since it
     guards `ν = 0` / `Inf`.

### Step 7: step-size stopping test (decisions of 2026-12-25)

User decisions on the revised open questions: (1) add a step-size stopping option — yes;
(2) make the pendulum test strict — yes; (3) tied-row aggregation — skipped (after an
explanation; it departs from the paper); (4) keep `tr_shape_bounds = (1e-3, 1e3)`.

As implemented:
- `solve!(::SCvx)` and `solve!(::SCvxStar)` take `tol_step` (states) and `tol_step_u` (control
  rows), each `nothing` (default; that block is not checked), a scalar (all rows), or a vector with
  one entry per row (`Inf` skips a row). Validated on entry (`step_tolerance_vector`, `ArgumentError`
  on a negative / `NaN` entry or a wrong length). The test is on when either is given.
- It fires on an accepted **ratio** step (not a restoration step) with `χ ≤ tol_feas` and
  `max_k |x[i,k] − x_ref[i,k]| ≤ tol_step[i]` for every state and the same for the control rows
  (`step_within_tolerance`; `NaN` slots are skipped), compared against the reference the step
  replaces. It returns `:Optimal` with `info[:converged_by] = :step`. The existing tests take
  precedence (`:ratio`, `:null`, `:tol_J0`, `:small_step`, then `:step`). This follows the
  `small_step_convergence` precedent: an opt-in test that is not a stationarity certificate.
  The log prints the tolerances only when the test is on, so the default log is unchanged.
- Not added to `ProxLinear` / `FixedTRWSCP` (state-dependent scope is SCvx/SCvx* only).
- Pendulum test made strict (`test_sdtr_pendulum_benchmark`): paper settings and rule
  (`tol_step = [1e-3, 1e-3, Inf]`, `tol_step_u = [Inf, Inf, 1e-2]`, the integral state c unchecked).
  SCvx fixed time 25 iterations, J = 4.531 (|J − 4.534| ≤ 0.05); SCvx free time 25, J = 4.548,
  σ = 15.652 (|J − 4.537| ≤ 0.05); SCvx* free time 46, J = 4.589 (band 4.45–4.65), all
  `:Optimal` by `:step`, within `maxiter` 30 / 30 / 60. `@test_broken` removed. The uniform-mode
  comparison run was dropped.
- Generic tests in `test/test_scp_globalization.jl` (`test_step_tolerance`): helpers, scalar /
  vector / x-only / u-only / both, both blocks must pass, restoration step not tested, regular
  tests keep precedence, validation.
- Docs: `converged_by` table and warning in `docs/src/algorithms/scvxstar.md`, the SCvx page, the
  state-dependent page (settings and caveat).

### Adversarial review of step 7 (2026-12-25): disposition

The reviewer found no correctness bugs. Checks that passed:
- **Default path:** with both keywords `nothing`, the log and iterate histories of `HEAD^` and
  `HEAD` are identical, apart from CPU times (4 configurations, incl. the state-dependent pendulum).
- **Comparison target:** the step is compared with the reference it replaces.
- **Shapes:** forward-backward SCvx*, a `MixedProblem` with `NaN` slots, and Adjoint references.
- **Precedence:** `:null` and `:step` cannot both fire.
- **Pendulum numbers:** match those recorded above.
- **Mutation testing:** 11 mutants, 3 survived (M1, M2, M7 below).

| Finding | Disposition |
|---|---|
| Test gap: dropping `χ ≤ tol_feas` survives (toy χ ≈ 1e-20) | Fixed: `dx = u + u³` toy with `tol_feas = 1e-12`, `tol_step = Inf` must not stop by `:step`. Kills M1 |
| Test gap: dropping `accept` survives | Fixed: wrong-sign-cache toy, every ratio step rejected, `tol_feas = 1.0`; must not stop by `:step`. Kills M2 |
| Test gap: `:step` first in the `converged_by` chain survives | Fixed: `tol_J0 = 10` with `tol_step = Inf` must report `:tol_J0`. Kills M7. The old "precedence" block re-commented (zero tolerance) |
| Doc: an all-`Inf` test (or `tol_step_u` with `nu = 0`) checks nothing; forward-backward `x` has only the end nodes | Documented in both docstrings (no warning added) |
| Doc: state-dependent page said `solve!` "does the same" as the paper | Fixed: says it also requires an accepted ratio step with `χ ≤ tol_feas` and uses `≤` where the paper uses `<` |
| Nit: `tol_step = true` accepted as 1.0; validation ran after `prepare_trust_region_mode!` | Fixed: `Bool` (scalar or vector) → `ArgumentError`; validation moved first. A `Vector{Any}` / matrix still raises a `TypeError` from the keyword type (accepted) |
| Nit: `@test sol.n_iter <= maxiter` in the pendulum test cannot fail | Removed (the bound is the `maxiter` passed to `solve!`) |

### Adversarial review of steps 4–5 code (2026-12-25): disposition

The reviewer confirmed, by probes: uniform-mode iterates *and* `verbosity = 1` log output are
bit-identical to `4d23904` (10 pendulum configurations); at every iteration the x trust-region
constraints in the model equal `algo.tr.Δ` and the shape matches the current ν (SCvx and SCvx*);
validation and flag lifecycle; repeated solves, lazily built / given `tr_u`, `l1_penalty`,
`store_iterates = false`, `set_dynamics_cache!` and `set_linearized_constraints!` overrides; the
CR3BP benchmark numbers. Mutation testing: 18 mutants, 4 survived (M2, M3/M3b, M8; below).

| Finding | Disposition |
|---|---|
| `dev/benchmarks/pendulum_sdtr.jl` crashed (`verbosity` undefined) | Already fixed in step 6. (It still runs the solver test file first, ~45 s; accepted) |
| **Design:** clamping `δ_s` into `effective_scale_bounds` on every shape refresh loses the scale: one near-linear reference (all radii at Δ_max) pulls `δ_s` down for good, e.g. 1 → 0.01, and the next shape gets 100× smaller radii | Fixed: `δ_s` is clamped only into `δ_bounds` (refines the step-3 "effective range" note). `update_trust_region!` starts a shrink from `min(δ_s, δ_hi)` and an expand from `max(δ_s, δ_lo)` (same radii), returns `false` when below/above the range; the predicates test `min(δ_s, δ_hi) ≤ δ_lo` / `max(δ_s, δ_lo) ≥ δ_hi`, which also covers the pinned case. Unit tests updated + a carry-over test. Pendulum results unchanged; uniform histories still bit-identical |
| Test gap: the constraints were never checked to use the refreshed radii (M2: shape refreshed after the constraints, survives in SCvx*) | Fixed: the callback reads the radii back from the model (x constraints, and σ's masked `[k, i]` constraint) and compares with `info[:Δ][end]` / `δ_s · shape`. Kills M2 |
| Test gap: the shape was never checked to be refreshed on every relinearization (M3: refreshed only at `it == 1`) | Fixed: the callback compares `tr.shape` and σ's `tr_u.shape` with the shape of the current `prob.lincache.ν`. Kills M3 |
| Test gap: the pendulum test passes without convergence | Kept the feasibility/cost checks and added `@test_broken status == :Optimal` for both SD solves, so CI reports it and flags it once it is fixed; docstring corrected. Root cause is the open decision above |
| Test gap: the log check would not see a wrong δ_s column (M8) | Fixed: checks the printed value (`Δ0 = 0.37` → `3.70e-01` in the trust-region column). Kills M8 |
| Nit: SCvx*'s `ng`/`nh` asserts ran before the flag reset | Fixed (reset first). A mid-solve error still leaves the flag set until the next `solve!` resets it; accepted |

### Adversarial review of step 6 (docs, example) (2026-12-25): disposition

The reviewer re-ran the example (19 vs 45 iterations, same J, byte-identical figure), both
benchmarks, and the docs build (only the known `example_hypersensitive.md` warnings), and checked
the formulas, the settings table, outputs, hooks, the STT size/cost ratio (13.7× measured) and the
post-`4aa6542` docstrings against the code.

| Finding | Disposition |
|---|---|
| Cost section quoted the benchmark's 16 vs 45 iterations as "the transfer below" (the example, at tighter tolerances, gives 19 vs 45) | Fixed: benchmark tolerances named, example's 19 vs 45 added |
| "Slower than uniform" understated the pendulum (0 of 16 SD runs converge; uniform 14 of 16); "narrower bounds reduce the effect" overstated | Fixed: numbers stated, "help in some cases but not all" |
| "Velocity radii sit at Δ_max" — they dip to ≈ 4 mid-transfer | Fixed |
| "Shrink by about an order of magnitude" — the minimum position radius drops ≈ 30× | Fixed |
| `eom_stt!` keyword not mentioned; "ν always from ForwardDiff" | Fixed |
| Forward-backward with `SCvxStar(...; shooting_method = :forwardbackward)` is rejected at construction, not at `solve!` | Fixed |
| "exactly as the uniform radius is updated" | Reworded ("with the refinements below") |
| Example: the δ_s/Δ legend hid the uniform tail; the χ panel had no legend | Fixed (legends moved/added, figure regenerated) |
| At-bound/ceiling docstrings said "at the end" (code: at or beyond, or a single-point range) | Fixed |
| `tol_tr_dual` docstrings said "up to `Δ_bounds[2]`" (state-dependent: per-entry ceiling) | Fixed |

### Later (out of scope for v1)
- Impulsive / mixed problems: second-order terms through the impulse map (`Φ_A ⋅ B(u)`).
- Forward-backward shooting.
- `ν` contributions from `g_noncvx` / `h_noncvx`.
- User-supplied analytic `f_yy`; exploiting STT symmetry (`Ψ[i,a,b] = Ψ[i,b,a]`).
- Per-variable scaling of `ν`.
- Tied-row aggregation (one σ radius from the ratio of sums over segments; departs from the paper,
  skipped 2026-12-25).
- `FixedTRW` with fixed `δ_s`.

### Adversarial review of the plan (2026-12-25): disposition

| Finding | Disposition |
|---|---|
| B1 `ν = Inf` / NaN (zero Φ column with non-zero Ψ) freezes the variable; NaN is the mixed-problem marker | Accepted → choice 2 (two-sided clamp, warn on Inf, never NaN) |
| B2 Pendulum test underspecified; 4.534 is the free-time value | Accepted → step 5 pendulum spec |
| B3 at-ceiling/at-lower-bound on `δ_s` alone repeats identical solves; δ_s and Δ share bounds | Accepted → choice 3 (`δ_bounds`, "or" predicates) |
| S1 paper uses one `δ_s` for z and σ | Accepted → choice 4 |
| S2 paper bounds σ but not thrust; `use_trustregion_control` is all-or-nothing | Accepted → choice 5 (`tr_u_rows`) |
| S3 the prob flag leaks into later solves | Accepted → choice 8 |
| S4 AD-built STT breaks out-of-place `eom`, bypasses user `eom_aug!`, nested-AD buffer eltype | Accepted → choice 7 (separate Ψ pass) + step 1 (in-place and out-of-place, dual-eltype buffers). Kept the STT equations, not FD of `eom_aug!` (agreed decision) |
| S5 STT cost; tolerance on big Ψ also perturbs Φ; thread safety | Accepted → choice 7 (own tolerances), benchmark gate, no shared buffers |
| S6 `ensure_trust_region_control!` builds a uniform `tr_u` | Accepted → step 3 |
| S7 stale `ν` undetected; overrides need a public hook | Accepted → step 2 (NaN-fill, `set_nonlinearity_index!`) |
| S8 `solution.info[:Δ]` aliasing | Accepted → step 3 (allocate) + test |
| S9 test gaps (linear-in-u dynamics, symmetry check weak, no layout/invariance tests) | Accepted → steps 1 and 5 |
| Nits (line refs, algorithm `show`, outer constructor, `δ_s` default, docs caveats, `tr_u` column N) | Accepted → folded in above |

### Adversarial review of steps 0–1 code (2026-12-25): disposition

The reviewer confirmed the math, index order, oracle, tolerances (errors ~1e-14 to 3e-13 vs
tolerances of 1e-8/1e-7), types, small sizes and thread safety by running probes. Mutation
testing: every injected bug was caught except a j↔l swap of Ψ, which no test can detect because
Ψ is symmetric in those indices; it does not matter for Φ_A/Φ_B or ν.

| Finding | Disposition |
|---|---|
| `test_stm_utils.jl` closures destructure `(; params, u) = pu`, which overwrites the enclosing function's locals (boxed captures) | Fixed (`μ_, u_ = pu.params.μ, pu.u`). About 20 other test files on `main` do the same to `params`; harmless today (same value), left alone |
| RHS computed `F_y` twice and `f` three times; slice copies | Fixed: one fused nested `jacobian!` gives `f`, `F_y`, `F_yy`; `@views`. This exposed the same closure-capture trap again (inner `res` overwrote outer `res`), caught by tests and fixed |
| `eom::Function` rejects callable structs | Fixed (untyped) |
| `isinplace` misdetects an out-of-place eom with a 4-arg method | Fixed: `inplace` keyword override, documented |
| `similar` buffer uninitialised for in-place eom | Fixed (`zeros`) |
| `init_continuous_stt_state` hard-codes Float64 | Fixed (`float(eltype(x0))`) |
| `get_stt_adode` ignores `params.u` | Documented |
| Missing tests: time-dependent eom, `nu = 0`, `EnsembleThreads` | Added (`test_stt_time_dependent_nu0_threads`) |
| `promote_type` fails for an untyped `u = []` | Not fixed (SCPLib always builds `Float64` control buffers) |

### Adversarial review of steps 2–3 code (2026-12-25): disposition

The reviewer confirmed Eq. (28) (pure, analytic, oracle with `Vern7`/`Tsit5`, Adjoint `x_ref`),
the shape rules, every path NaN can take (never reaches a JuMP constraint; predicates, change
detection, dual bound and `trust_region_active` skip it), `SparseAxisArray` indexing/deletion,
uniform `tr_u_rows` end to end (continuous and mixed, repeated solves), the shape ≡ 1 invariance
precondition, threads and `u_bias`. Mutation testing: 13 mutants, 6 survived (below).

| Finding | Disposition |
|---|---|
| **Bug:** shrinking `δ_s` while every radius sits at `Δ_max` (e.g. linear dynamics: shape `r_max = 1e3` with the SCvx* defaults) moves no radius, returns `false`, and the predicates say "not at bound" → `solve!` would re-solve the same subproblem ~6 times. Mirror case for expand at `Δ_min` | Fixed: effective `δ_s` range + scale-until-change loop (see "As implemented"). Tests for both saturated cases, the SCvx*-defaults case, the pinned case and the gap case |
| Uniform mode now rejected `Δ_bounds = (0.0, …)` (δ_bounds defaulted to Δ_bounds and was checked in both modes) | Fixed: bounds checked only in state-dependent mode; test |
| A user Matrix `Δ0_u` got NaN rows written into it by the row mask (aliasing) | Fixed: the Matrix constructor copies; test |
| Choice-5 warning (state-dependent, `nu > 0`, no control TR) missing | Deferred to step 4 (`solve!`, where `nu` is known) |
| `set_trust_region_shape!` relied on `ensure_trust_region_control!` having run | Fixed: it calls it; test with a lazily built `tr_u` |
| `ImpulsiveProblem`/`MixedProblem` have no `compute_nonlinearity_index` field | Step 4: set the flag through a dispatching setter (like `nonlinearity_index_requested`) |
| `Δ0 = NaN` accepted in state-dependent mode | Fixed: must be positive and finite; test |
| Test gaps: STT tolerances never checked as used; tspan never checked (autonomous eoms only); retcode error untested; NaN re-fill of an existing ν untested; tr_u-only change detection untested | Fixed: tolerance test (loose STT changes ν, loose ODE does not), time-dependent eom on a non-uniform mesh vs oracle, blow-up eom → error, override test starts from a finite ν, tr_u-only shrink test. (The 6th survivor, a redundant `δ_s` sync, became moot) |
| `tr_u_rows` silently ignored without the control TR, unchecked until solve | Fixed: warning, and range-checked at construction when `nu` is given |
| A masked row cannot be unmasked later in uniform mode | Documented (`mask_control_trust_region_rows!`) |
| `maxlog = 1` warning fires once per session, not per solve | Accepted (noted) |
| `Rodas5()` autodiff fails in both passes | Not a regression; `Rodas5(autodiff = false)` works |

Uniform-mode iterate histories are still bit-identical to before step 3 after these fixes.

### Handoff notes (after step 6, 2026-12-25)

- **State:** branch `19-state-dependent-trust-region`. Steps 0–6 are done, each adversarially
  reviewed, with dispositions recorded above. Local commits from `0b34f57` (step 4) onward are not
  pushed; the user pushes. `docs/build` is tracked but stale; CI rebuilds it, so leave it alone. The paper PDF is
  in `dev/ref/` (untracked, 6 MB).
- **Next steps, in order:**
  1. Step 7 (step-size stopping, strict pendulum test) is done and reviewed (disposition above).
     All open decisions are settled (tied-row aggregation skipped).
  2. Before merge: run the full suite and check that the docs build (`julia --project=docs docs/make.jl`).
     Don't commit `docs/build`: the `docs` workflow rebuilds it from source on push to `main` and
     deploys that build to GitHub Pages (the tracked copy is stale). Then open the PR to `main`
     (the user pushes).
  3. Later items (out of scope for v1) are listed under "Later" above.
- **Workflow the user asked for:** for each step, implement it, commit it, then run an
  adversarial review (a fresh agent given the code and spec, not your conclusions). Fix the
  findings, commit, and record the disposition in this file. Don't push; the user pushes.
- **Running tests:** run from `test/` with `julia --project=.. runtests.jl`, which takes about
  5–6 min in total. A single file:
  `julia --project=.. -e 'using Test; include("../src/SCPLib.jl"); verbosity=0; get_plot=false; include("test_scp_state_dependent.jl")'`.
  Filter out the `Replacing docs` warnings. The first load compiles for about 1–2 min.
  Expected: everything passes (no `@test_broken` left since step 7).
- **Benchmarks** (not CI; run from the repo root with `julia --project=. dev/benchmarks/<file>`):
  `pendulum_sdtr.jl` (Δ0 sweep, ≈ 4 min), `pendulum_paper_criterion.jl` (paper stopping rule,
  ≈ 2 min), `cr3bp_sdtr.jl` (wall-time gate).
- **Uniform-mode regression harness** (used for steps 3 and 4; it lived in the session scratchpad,
  so re-create it): record `(x, u, x_ref, u_ref, tr.Δ, tr_u.Δ, tr_active)` at every iteration of
  the 22 existing solver test files by adding a more specific `trust_region_limiting` method that logs
  and `invoke`s the generic one. `serialize` the log, and compare before/after with `isequal`.
  Last result: bit-identical between `4d23904` and `02a5882` (1006 iterations).
- **Julia closure-capture trap (hit 3 times so far):** if a closure assigns a name that is also a
  local of the enclosing function (`res = …`, or `(; params, u) = pu`), it overwrites that local
  (boxed capture). Use distinct names inside closures.
- **Where the mode hooks in:** `prepare_trust_region_mode!` (validation + flag) at the top of
  `solve!`; `set_trust_region_shape!` between `set_linearized_constraints!` and
  `set_trust_region_constraints!` on every relinearization; `update_trust_region!` scales `δ_s`.
  `δ_s` is clamped only into `δ_bounds` (see the steps 4–5 review disposition).
  `trust_region_display_size` / `iteration_header` handle the log.

---

## Plan: Earth–Dionysus transfer of the paper (§4.2) (2026-12-25)

Goal: reproduce §4.2 of Bernardini, Baresi & Armellin (2024) with SCPLib's state-dependent trust
region and compare it with the uniform trust region. Paper: DACX reaches **2719.34 kg in 21
iterations** (indirect 2720.07 kg, GPOPS-II 2710.81 kg). The existing `msfwd_dionysus.jl`
(SCvx*, uniform, N = 41, straight-line guess) ends `:Feasible` at 1985.9 kg after 149 iterations.

### User decisions (2026-12-25)

| Topic | Decision |
|---|---|
| Time of flight | Fixed, σ = 3534 d (Table 4). No σ control row, so no σ trust region and no `tol_step_u` |
| Algorithm | `SCvx` (closest to Algorithm 1). `SCvxStar` maybe later, on request |
| Boundary values | Table 4's r0, v0, rf, vf (not the ephemeris); report how far the ephemeris target is |
| Fig. 14-style sweep | Skip unless the main runs make it interesting (the plan review made it so; see "Expected outcome") |
| Workflow | Adversarial review of this plan, then commit + adversarial code review per step |

### Formulation (as in the paper's Eqs. (1), (16), (35), fixed time)

- State `x = [p, f, g, h, k, L, m]` (MEE + mass, m normalized by m0 = 4000 kg), control
  `u = [u_r, u_t, u_n, Γ]` (RTN throttle and its norm slack). Dynamics: the MEE Gauss equations with
  acceleration `(c1/m) u[1:3]`, `c1 = (T_max/1e3) / (m0 · LU/TU²)` (T in kN since LU is in km;
  0.013491), and `ṁ = −c2 Γ`, `c2 = (T_max/1e3) / (Isp g0/1e3) / (m0/TU)` (0.013653). Same
  `eom_mee!` as `msfwd_dionysus.jl`.
- Units: Table 4, LU = 149 597 870.7 km, TU = 5 022 642.8917 s, so μ_sun = 1 in these units
  (`sqrt(LU³/μ_sun)` with μ_sun = 132 712 440 018 km³/s² gives TU to 7e-11 relative); g0 = 9.81.
  tof = 3534 d = 60.792 TU.
- Constraints: `‖u[1:3]‖ ≤ Γ ≤ 1` (SOC), `x[:,1] = [mee(r0,v0); 1]`, `x[1:6,N] = mee(rf,vf)` with
  `L_f += 2π·5` (linear in MEE, as Eq. (16d) — so **no `g_noncvx`**, `prob.ng = 0`), and the mass
  bounds `m_min ≤ m ≤ 1` at every node (the paper bounds only `z_N`, Eq. (35d); equivalent since
  `ṁ ≤ 0`). The paper caps the mass trust region at 1 and at the dry mass (p. 15); the model
  constraints give the same feasible set. Table 4 gives no dry mass: use `m_min = 0.1` (as
  `msfwd_dionysus.jl`); it should not be active (the answer is ≈ 0.68).
  No monotonic-L or `p ≥ 0.8` constraints (the paper has none); add them only if a run needs them,
  and record it.
- Cost: maximize `m_N` (`objective = −x[7,N]`). With fixed time and `ṁ = −c2 Γ`, this is the
  paper's `σ Σ Γ_i` up to the factor `1/c2 ≈ 73` and a constant. The penalty is SCvx's l1 norm of
  the defects (the paper: ess sup). The reviewer checked that the paper's cost scaling gives the
  same SD-x run (22 iterations, 2713.00 kg at N = 100).
- Revolutions: the paper's Fig. 10 guess has 6 arcs, i.e. L goes from L0 ≈ 1.5955 rad to
  `L_f + 2π·5` (L_f ≈ 2.3669), ≈ 5.1 revolutions. Confirmed by the guess timing (below).
- Integrator: `Vern7()`, `EnsembleThreads()`, default tolerances (as the existing example).
  Record the thread count.

### Initial guess (Algorithm 2, interpreted)

1. `N_arc = 6`. Arc states `x_i`, i = 1…6: `(p, f, g, h, k)` linearly spaced from mee0 to meef
   (so arc 1 is the Earth orbit, arc 6 Dionysus' orbit).
2. Arc i coasts (Keplerian: only L moves) from `L_start` to `L_end`: arc 1 from L0 to 2π; arc i
   (2…5) from 2π(i−1) to 2πi; arc 6 from 10π to `L_f + 10π`. The coast time of each arc comes from
   Kepler's equation on that arc's orbit. Assert `L0, L_f ∈ (−π, π]` handling is right (`L_f > L0`
   after adding 10π, and `L0 < 2π`).
3. Join the arcs in time and rescale linearly by `tof/T_guess`, then sample at N equally spaced
   nodes (elements piecewise constant per arc, L interpolated from a dense sample of each arc).
   Nodes 1 and N are set exactly to the boundary values, so the first step is a ratio step.
4. Mass `m = 1`, `u = 0` at every node (as §4.3: "control profile is set to zero as done in the
   previous scenarios").

Reviewer check: the six arcs last 273.9, 433.4, 526.6, 659.6, 860.8, 769.4 d (T_guess = 3523.7 d,
factor 1.0029), and the arc ends (274, 707, 1234, 1894, 2755 d) line up with the ends of the thrust
arcs in Fig. 11b (≈ 300, 750, 1270, 1890, 2760 d). N_rev = 5 or 7 arcs would need factors 1.22 / 0.85.
So this reading is very likely the paper's.

### Runs and settings

- **Headline N = 200, plus N = 100.** The reviewer's SD-x reaches 2719.39 kg (16 iterations) at
  N = 200 but 2713.00 kg (22) at N = 100, so the 6 kg gap at N = 100 is the mesh, not the method.
- Paper settings (Table 1, assumed for §4.2), **for every run**: `rhos = (0.0, 0.25, 0.9)`,
  `alphas = (2.0, 2.0)` (the SCvx defaults differ), `w = 1e3` (λ), `maxiter = 30`, stop on the step
  rule `tol_step = 1e-3` on all 7 states (normalized; the mass is part of z), `tol_feas = 1e-6`.
- Runs (all SCvx, same guess, each `solve!` given `copy(x_guess), copy(u_guess)` because `solve!`
  writes into the reference it is passed):

  | Run | `trust_region_type` | Control TR | Δ0 |
  |---|---|---|---|
  | SD-x (paper) | `:state_dependent` | off (warning expected) | δ_s0 = 1 |
  | SD-xu | `:state_dependent` | on, all 4 rows (`tr_u_rows = nothing`) | δ_s0 = 1 |
  | U-x | `:uniform` | off | 0.1 and 1 |
  | U-xu | `:uniform` | on, `Δ0_u = Δ0` | 0.1 and 1 |

- **A stop by the step rule is not convergence.** Each run is also repeated without `tol_step`
  (`tol_opt` default 1e-6, `maxiter = 200`), and the table reports both: the step-rule stop
  (iterations, mass) and whether/where it becomes stationary (`converged_by`, iterations, mass,
  final trust-region size, trust region active). Reviewer example: U-xu stops by `:step` at 2516 kg
  while still creeping (TR 1.95e-4, ρ ≈ 0.29).
- Report per run: status, `converged_by`, iterations, final mass (kg), max dynamics defect, max
  terminal error (MEE and Cartesian after `mee2rv`), wall time from `info[:cpu_times][:time_total]`.
  Warm-up: one short solve (`maxiter = 2`, fresh copies) per configuration first, so compilation
  is not counted. The paper's 48 s (MATLAB/DA) is not comparable.
- Also report the gap between Table 4's rf/vf and the ephemeris target of `msfwd_dionysus.jl`
  (reviewer: 0.064 AU, 449 m/s; the orbit's closest point to rf is 7.9 d later and still 0.0028 AU,
  22 m/s off). **So `msfwd_dionysus.jl` is a different problem** (other target, SCvx*, `g_noncvx`
  rendezvous, p/L constraints, mass guess, N = 41); its 1986 kg is not attributed to any one cause.
- **Expected outcome (from the review):** at the paper's settings uniform (U-x) and state-dependent
  (SD-x) reach about the same mass in about the same number of iterations (N = 100: 2713–2715 kg,
  20–23 iterations). The paper's claim is robustness (Fig. 14: uniform 90 %, DACX 100 % success),
  which only a sweep tests. **So the Fig. 14-style sweep is in scope** (cheap: ≈ 15–25 s per run):
  N ∈ {50, 100, 200} × Δ0 ∈ {0.1, 0.5, 1} for SD-x and U-x, as `dev/benchmarks/dionysus_sdtr.jl`.
  "Success" = step-rule stop within 30 iterations with χ ≤ tol_feas; also report the mass and
  whether the run is stationary when rerun without `tol_step`.

### Plots (`examples/dionysus/plots/`)

- Guess vs Fig. 10: 3D trajectory of the guess (arcs), initial/final orbits.
- Fig. 11: solution trajectory (thrust arcs highlighted) and control (u_r, u_t, u_n, ‖u‖ vs days).
- Fig. 12: δ_s and ρ per iteration (SD runs; all candidates, including rejected ones), with the
  uniform Δ for comparison.
- Fig. 13: state-dependent radii `info[:Δ][end][j, k]` (not `algo.tr.Δ`, which is updated past the
  last subproblem on `MaxIterReached`) per element (p, f, g, h, k, L, m), as color on the XY
  projection of the nodes. No σ panel (fixed time). Paper's qualitative claims to check: small
  radii at pericenter nodes; h, k radii differ from L. Reviewer: at the guess, radii are in the
  paper's ranges (f 0.008–0.056, L 0.010–0.035, m 0.15–0.41 vs 0.01–0.055, 0.015–0.035, 0.1–0.5).

### Library change needed

ρ is not stored: `solution.info` has `ΔJ` (0 for a rejected step) but not `ΔL` or ρ, and the
callback is `callback(algo, solution, it, J0, χ)`. Plan: inside `if store_iterates`, push the raw
`rho_i`, `ΔL` and `step_kind` of **every** iteration (accepted or not) into new
`solution.info[:ρ]`, `info[:ΔL]`, `info[:step_kind]`, in `solve!(::SCvx)` and `solve!(::SCvxStar)`
(kept symmetric). ρ is meaningful only for `step_kind == :ratio` (`NaN` possible when ΔL = 0);
documented. Test: lengths match `info[:J0]`, ρ of `:ratio` steps equals ΔJ/ΔL of accepted ones,
rejected steps have ρ < rhos[1]. No log or iterate change.

### Steps (commit + adversarial review after each)

1. **Setup and guess**: new example file
   `examples/dionysus/ex_scvx_dionysus_state_dependent_tr.jl` with constants, Table 4 boundary
   values, MEE conversion, `L_f + 10π`, the Algorithm 2 guess and its plot; print the ephemeris gap
   and the time-rescale factor. No solves yet.
2. **`info[:ρ]` / `info[:ΔL]` / `info[:step_kind]`** in SCvx and SCvx* + test.
3. **Runs**: the configurations above at N = 200 and 100, step-rule and stationarity reruns,
   comparison table, Figs. 11–13 plots.
4. **Sweep** (`dev/benchmarks/dionysus_sdtr.jl`).
5. **Record** the results and discrepancies in this file; ask the user about docs.

### Risks / things that may need tuning (to record, not silently change)

- Without a control TR, the thrust enters nonlinearly (through `1/m` and the MEE matrix), so the
  ratio test may reject often (SD-x: 7 of 22 candidates rejected in the reviewer's run).
- SD-xu: at the guess the shape of u_r, u_t, u_n is only 0.11–0.40 (Γ: 15–42), so with δ_s ≈ 0.03
  the thrust direction moves by ~0.003–0.01 per iteration; expect `MaxIterReached` at 30
  (reviewer: 2110.8 kg, defect 0.022) and explain it.
- Measured ν at the guess (reviewer): L 0.58–2.1 and p, f, g 0.35–2.6 (shapes 0.4–2.8, no clipping);
  h, k 1e-4–4e-2 (shapes 27–1000, h clips at 1e3 at 7 nodes); m 0.05–0.13.
- At δ_s = 1 the p radius reaches ≈ 2 around p ≈ 1: a candidate with p ≤ 0 would throw a
  `DomainError` (`sqrt`) instead of being rejected. Not seen by the reviewer; if it happens, add a
  `p ≥ p_min` model constraint and record it.
- STT pass: 0.25 s per relinearization at N = 100 (not a bottleneck).

### Adversarial review of the plan (2026-12-25): disposition

The reviewer ran the plan's own setup (short scripts, not committed). Their numbers are
provisional until step 3 reproduces them.

| Finding | Disposition |
|---|---|
| N = 100 is 6 kg below the paper; N = 200 gives 2719.39 kg in 16 iterations | Accepted: N = 200 headline, N = 100 second row |
| Headline runs will show no SD advantage; the paper's claim is robustness (Fig. 14) | Accepted: expected outcome stated; sweep moved into scope (step 4) |
| A step-rule stop is not convergence (U-xu stops at 2516 kg while creeping) | Accepted: every run also rerun without `tol_step`; both reported |
| `info[:ρ]` must hold every candidate (Fig. 12 shows rejected ρ < 0), not the stored-iterate ΔJ rule | Accepted: raw ρ, ΔL, step_kind pushed every iteration under `store_iterates` |
| `solve!` overwrites the reference passed in (`scvx.jl:521-522`) | Accepted: fresh copies for every solve, warm-ups included |
| "If uniform reaches 2719 kg, the old example's 1986 kg is due to guess/mesh" is unsupported: different target (0.064 AU off), algorithm, constraints | Accepted: attribution dropped; differences recorded |
| Control-TR runs under-specified (`Δ0_u` default 0.1; SCvx default `rhos`/`alphas`); SD-xu fails | Accepted: `Δ0_u = Δ0`, paper `rhos`/`alphas` for all; SD-xu failure to be explained |
| Algorithm 2 reading confirmed by the arc timing; assert L range; exact end nodes | Accepted |
| Update risks with measured ν / STT time; p ≤ 0 `DomainError` risk | Accepted |
| Cost scale (1/c2) and l1 vs ess-sup penalty | Noted in the formulation |
| Fig. 13 should use `info[:Δ][end]` | Accepted |
| Nits: c1 in kN, TU check 7e-11, mass bound only at z_N in the paper, use `cpu_times` | Accepted |

### Adversarial review of step 1 (setup and guess, `e52b135`) (2026-12-25): disposition

No bugs. Verified: constants (μ − 1 = 1.3e-10, c1 = 0.013491, c2 = 0.013653), Table 4 transcription,
MEE round trip (≤ 2e-14) and conventions, the MEE dynamics against a Cartesian two-body + RTN thrust
propagation (3e-15), the arc durations against Kepler's equation (7e-11), node sampling edge cases
(N = 2, 3, 7), STT compatibility of `eom_mee!` with nested duals.

| Finding | Disposition |
|---|---|
| `n_arc` keyword breaks for any value other than 6 (`meef` carries 5 revolutions) | Fixed: keyword dropped, `const N_ARC = N_EXTRA_REV + 1` |
| The `L0 < 2π < …` assert is opaque | Fixed: `@assert L_f > 0` on the raw final L, with a message |
| Plan's ephemeris gap (0.064 AU, 449 m/s) vs the code's 0.0651 AU, 457.2 m/s | The code is right (recomputed independently); recorded with the results |
| Guess and problem could use different time grids | Fixed: `node_times(N)` used by both |
| `arcs = []` is `Vector{Any}` | Fixed (`map`) |
| `eom_mee!` allocates (57 per call) | Kept: the STT pass is not the bottleneck (see results) |
| Plot colors reversed vs Fig. 10 | Fixed: initial orbit blue, final green |
| `ephemeris_gap` docstring lacks units | Fixed |

The setup moved to `examples/dionysus/dionysus_sdtr_setup.jl` in step 3, so that the example and
`dev/benchmarks/dionysus_sdtr.jl` share it; the fixes were applied there.

### Adversarial review of step 2 (`info[:ρ]`, `2268b41`) (2026-12-25): disposition

No bugs. Verified: every exit path keeps the new keys in step with `:J0`/`:accept`/`n_iter` (only
`:CPFailed` exits before the push, and pushes nothing anywhere); 84 solves from 9 test files are
byte-identical to `HEAD^` (iterates, info, 560 log lines); 9 of 10 mutants killed.

| Finding | Disposition |
|---|---|
| Test gap: pushing the pre-reassignment `step_kind` (`:unresolved` instead of `:stationary`) survives | Fixed: ceiling case added (`Δ_bounds = (1e-8, 1e-5)`, `tol_tr_dual = 0`) for SCvx and SCvx*; the mutant now fails |
| Docs: "step kind after classification", incomplete list of kinds | Fixed: "the kind used for the decision", all five listed |
| "`:ΔJ` is 0 for a rejected step" imprecise | Fixed: "0 when the reference is kept" (docs and code comments) |
| "one entry per iteration" ambiguous (`:cpu_times` differs) | Fixed: "`solution.n_iter` entries, only with `store_iterates`" |
| FixedTRW / ProxLinear consistency, invariance test could compare ρ | Not done (outside the spec) |

### Adversarial review of step 3 (runs and plots, `f45c98f`) (2026-12-25): disposition

Verified: configurations (paper `rhos`/`alphas`/`w` for all, `Δ0_u = Δ0` for U-xu only, `tol_step`
on all 7 states), no state leaking between runs (fresh problem/algorithm, copies of the guess, the
guess unchanged after all runs), the reported quantities and units, `info[:Δ][end]` = the last
subproblem's radii, the Fig. 12 series, the sweep grid; SD-x reproduces deterministically.

| Finding | Disposition |
|---|---|
| **Bug:** the `DomainError` catch never fires under `EnsembleThreads` (wrapped in `CompositeException` → `TaskFailedException`) | Fixed: `is_domain_error` unwraps; checked on a p < 0 node with threads |
| **Bug:** SD-xu's 1415.58 kg is not a transfer: Γ − ‖u‖ reaches 0.80, ≈ 1270 kg burned without thrust. Γ enters only the (linear) mass flow, so its shape sits at the 1e3 clip (Γ effectively unbounded) while u_r, u_t, u_n move ≈ 0.003–0.01 per iteration; with w = 1e3 the subproblem lowers the mass to raise the c1/m acceleration and cut the defect penalty. The plan's "slow thrust direction" explanation was incomplete | Fixed: `max(Γ − ‖u‖)` column in both tables; explained in the results; thrust arcs colored by `‖u[1:3]‖`, not Γ |
| Sweep success counted only `converged_by = :step` | Fixed: any `:Optimal` within 30 iterations, with the breakdown printed (all 18 are `:step`) |
| `print_pairs` lacked step-rule time / defect; example table lacked the MEE terminal error | Fixed (added). "TR active" for the rerun is shown through `converged_by` (`ratio` = accepted step not bounded by the TR, `null` = stationary reference) |
| A step-rule stop is printed as `Optimal` without caveat | Fixed: note above the example table |
| `:CPFailed` at iteration 1 gives a garbage row (zeros) | Fixed: NaN row when `n_iter == 0` |
| ρ clipped to ±1.5 and mass axis cut at 2000 kg without saying so | Fixed: panel titles say so |
| Plot discrepancies to mention (Fig. 13 absolute radii ≈ 4×, h/k clip, m radius > 1, no σ panel; Fig. 12 log scale, δ_s vs uniform Δ not like-for-like; SD 2–3× slower) | Recorded in the results below |
| Nits: stale run instruction (startup.jl activates `.` over `--project`; run from `examples/`), `cfg = cfg0`, no mean ± std, file docstring attached to `MU_SUN`, non-const globals in `plot_orbits!`, no guard if SD-x fails | Fixed |
| Nit: `info[:Δ]` entries alias `algo.tr.Δ` in uniform mode (harmless: Δ is always rebound) | Pre-existing library behavior; left |

### Results (2026-12-25)

24 threads, Clarabel, Vern7 (ODE tolerances 1e-12); times are `cpu_times[:time_total]` after a
warm-up. Example: `examples/dionysus/ex_scvx_dionysus_state_dependent_tr.jl` (N = 200, step rule).
Benchmark: `dev/benchmarks/dionysus_sdtr.jl`. Paper (DACX): 2719.34 kg in 21 iterations; indirect
2720.07 kg; GPOPS-II 2710.81 kg.

**N = 200, paper settings, step rule (maxiter 30), and the rerun without it (maxiter 200):**

| Run | Step rule: it, m_f (kg), time | Without step rule: status, by, it, m_f (kg) |
|---|---|---|
| **SD-x** (paper's formulation) | 15, **2719.39**, 5.6 s | Optimal, ratio, 20, 2719.39 |
| SD-xu | MaxIterReached 30, 1415.58 (χ 0.045, Γ−‖u‖ 0.80) | Optimal, null, 100, 2170.88 |
| U-x, Δ0 = 0.1 | 20, 2717.50, 2.6 s | Optimal, null, 28, 2717.54 |
| **U-x, Δ0 = 1** | 18, **2719.39**, 2.1 s | Optimal, ratio, 26, 2719.39 |
| U-xu, Δ0 = 0.1 | 25, 2593.06 | Optimal, null, 36, 2594.07 |
| U-xu, Δ0 = 1 | 25, 2645.60 | Optimal, null, 35, 2646.47 |

**N = 100:** SD-x 22 it, 2712.90 kg (stationary at 2712.93); U-x 20 / 23 it, 2713.47 / 2715.09 kg;
U-xu 2510 / 2573 kg (Δ0 = 0.1 stalls `:Feasible` at 2537.8 kg after 200 iterations); SD-xu 2116.6 kg
not converged (Γ−‖u‖ 0.57).

**Sweep (Fig. 14 style; no control TR; N ∈ {50, 100, 200} × Δ0 ∈ {0.1, 0.5, 1}):**

| Mode | Success (`:Optimal` ≤ 30 it) | Iterations | m_f (kg) | Worst cases |
|---|---|---|---|---|
| State-dependent | 9 / 9 (all by the step rule) | 18.7 ± 3.0 | 2686.0 ± 39.3 | δ_s0 = 0.1: N = 100 → 2655.3, N = 200 → 2601.0 kg; both reruns stall `:Feasible` with δ_s at its lower bound 1e-6 |
| Uniform | 9 / 9 (all by the step rule) | 21.4 ± 3.4 | 2708.7 ± 12.4 | N = 50, Δ0 = 0.1: 2686.3 kg |

**Findings:**
1. **The paper's headline reproduces.** SD-x at N = 200: 2719.39 kg (paper 2719.34) in 15
   iterations (paper 21), stationary by SCPLib's own test at iteration 20 with the same mass; defect
   2e-8, terminal MEE error 1e-13. The control profile (Fig. 11b) matches: five thrust arcs ending at
   ≈ 300, 750, 1270, 1890, 2760 d and a final arc with negative u_t and large u_n. δ_s halves from 1
   as in Fig. 12.
2. **The uniform trust region does as well at the paper's settings.** U-x with Δ0 = 1 reaches the
   same 2719.39 kg in 18 iterations. The state-dependent mode saves a few iterations at N = 200
   (15 vs 18; not at N = 100: 22 vs 20–23) and costs 2–3× the wall time (5.6 s vs 2.1 s; the extra
   STT pass per relinearization).
3. **The paper's robustness claim (Fig. 14: uniform 90 %, DACX 100 % success) is not reproduced.**
   Both modes succeed in 9 / 9. The state-dependent mode is the less robust one in cost here: with
   δ_s0 = 0.1 it ends at worse local optima (2655 / 2601 kg at N = 100 / 200, stalling at
   δ_s = 1e-6 when run on), while uniform stays within 2686–2719 kg. δ_s0 and Δ0 are not in the same
   units (radius = δ_s/ν, with ν ≈ 0.5–2.5 for p, f, g, L at the guess), so the grids are only
   roughly comparable. A 3 × 3 grid cannot show 90 % (8 / 9 = 89 %).
4. **Mesh.** m_f grows with N: ≈ 2696 (N = 50), 2713–2715 (100), 2719.4 kg (200). The paper's value
   is consistent with N ≈ 200; N is not given for its headline run.
5. **A control trust region hurts.** U-xu stops at worse optima (2510–2646 kg). SD-xu breaks down: Γ
   enters only the linear mass flow, so its state-dependent shape sits at the clip and Γ is
   effectively unbounded, while the thrust direction rows get radii ≈ 0.003–0.01. The subproblem
   then burns mass without thrust (Γ > ‖u‖, ≈ 1270 kg at N = 200) to raise c1/m and reduce the
   defect penalty, so the iterates are not transfers. The paper bounds no control, so SD-x is the
   faithful configuration; a state-dependent control TR is not advisable when a control enters
   linearly (Γ here). (`tr_u_rows = [1, 2, 3]` was not tried.)
6. **Fig. 13: the shape reproduces, the scale differs by ≈ 4.** Radii are small at pericenter nodes
   and large at apocenter for p, f, g, L, and h, k differ from L, as the paper says. The absolute
   radii are ≈ 4× the paper's (p 0.037–0.225 vs 0.01–0.055; f 0.046–0.26 vs 0.015–0.065; L
   0.067–0.20 vs 0.02–0.05), with the same max/min spread (p 6.1 vs 5.5; L 3.1 vs 2.5). The factor
   is the final δ_s: SCPLib stops at δ_s = 0.0625 after 15 iterations, while the paper's Fig. 12 keeps
   halving to ≈ 0.016 over 21 iterations. A σ column in the map (the paper's DA map always has δσ;
   Fig. 13 has a σ panel) changes the radii by < 1 % (`dev/benchmarks/dionysus_sdtr_sigma_column.jl`).
   Other differences: h, k radii are clipped at `r_max · δ_s` = 62.5 by `tr_shape_bounds` (paper:
   up to 140 / 35, no clamp); the m radius reaches 2.5 (the paper caps the mass TR at 1; here the
   model bound `m ≤ 1` gives the same feasible set); no σ panel (fixed time); node N copies node
   N−1's shape; Fig. 12 is drawn on a log scale.
7. **`msfwd_dionysus.jl` solves a different problem.** Its ephemeris target is 0.0651 AU and
   457.2 m/s from Table 4's rf/vf (the orbit's closest point to rf is ≈ 8 d later, still 0.0028 AU
   off), besides the other differences listed in the plan; its 1986 kg is not comparable.
8. Not reproduced / not checked: the paper's 21 iterations (ours 15; its ρ history alternates more,
   Fig. 12); the CPU time (48 s, MATLAB/DA, not comparable); the paper's exact N and dry mass.

### Docs (2026-12-26)

User decision: add the Dionysus results to the docs. Added "Earth–Dionysus transfer (paper §4.2)"
under "Examples" in `docs/src/advanced/state_dependent_trust_region.md` (setup, N = 200 table,
Figs. 11 and 13 style plots copied to `docs/src/assets/dionysus_sdtr_*.png`, the uniform-does-as-well
and sweep findings), a caveat "Controls that enter linearly" (the SD-xu breakdown), and a pointer
from `docs/src/examples/example_dionysus.md` (whose problem uses the ephemeris target, not Table 4).
`dev/handoff.md` was removed from the branch history (it was never pushed).

### OrdinaryDiffEq 7 / SciMLBase 3 (2026-12-27)

CI on PR resolved OrdinaryDiffEq 7 (compat `"^6.0.0, 7"`) and failed with `UndefVarError:
EnsembleSerial`. Reproduced locally by moving the root env to OrdinaryDiffEq 7.8.4 / SciMLBase 3.63.8.
Three v7 changes were involved: (a) OrdinaryDiffEq no longer re-exports the SciMLBase ensemble
algorithms (`SciMLBase.EnsembleThreads()` works on v6 and v7, since `using OrdinaryDiffEq` brings
`SciMLBase` into scope); (b) `prob_func(prob, ctx)` replaces `prob_func(prob, i, repeat)`
(`ensemble_sim_id` already handled it in `src/`); (c) indexing/iterating an `EnsembleSolution`
yields scalars, not trajectories. Fixes: qualified the names in tests and examples; the new STT test
uses `ensemble_sim_id` / `ensemble_trajectories`; user decision: `get_trajectory`,
`get_trajectory_augmented` and `get_trajectory_stt` (continuous, impulsive, mixed) return
`ensemble_trajectories(sols)`, a `Vector` of `ODESolution`s, so the ~140 `sols[k]` / `for sol in
sols` call sites in examples and docs work on v7; new `test/test_get_trajectory_return.jl` (fails on
the previous `src` under v7). The `examples/` and `examples_astrodynamics/` environments cannot move
to v7 as they are (stale `SparseDiffTools` / `BlockBandedMatrices` deps); the Dionysus scripts were
checked in a minimal v7 env.

Adversarial review (fresh agent, code only): nothing must-fix. Dispositions:
- Should-fix, breaking change to the exported `get_trajectory` (an `EnsembleSolution`'s `.u`,
  `.converged`, plot recipe are gone; no repo call site used them): flagged to the user for the
  version number (0.2.1 vs 0.3.0); not changed here.
- Cache setters rejected untyped vectors (`sols = []` from a custom hook; pre-existing): fixed,
  annotations widened to `AbstractVector`.
- `get_trajectory_stt` had no direct return-type test: added.
- `get_trajectory` docstring wording (defects are multiple-shooting whatever `shooting_method`;
  impulse applied at segment start): fixed.
- CI runs single-threaded, so the `EnsembleThreads` half of the new test runs serially there: noted,
  no change (closed-form checks, not flaky).
- Stale unqualified `EnsembleThreads()` in the tracked `docs/examples/example_dionysus.html`: an old
  stray rendered page not used by `make.jl`; left as is.

### v0.3.0 and the examples that failed on main (2026-12-28)

User decisions: bump to 0.3.0 and document the `get_trajectory` change explicitly (`NEWS.md`, and a
`!!! compat` note in the docstring); keep `examples/` on OrdinaryDiffEq 6 for now; fix the examples
that already failed on main. Fixes: `set_optimal_start_values` skips start values the solver does
not accept (Clarabel takes none; `ex_scvxstar_warmstart_socp.jl` threw
`UnsupportedAttribute{VariablePrimalStart}`); the two custom-linearized-constraint examples use
CairoMakie and create `plots/`; `demo_cr3bp.jl` / `demo_dionysus.jl` create their frame folders;
`demo_dionysus.jl` uses `g_noncvx(lincache, x, u)` and defines `ucolor_tol`. All five now run.

Adversarial review (fresh agent): nothing must-fix. Dispositions:
- One `@warn … maxlog = 1` line served both kinds, so the dual warning never showed after the primal
  one: fixed, one call site per kind.
- The new test never attached the optimizer, so it did not exercise the real failure (the old code
  throws in `set_start_value` once the model is attached, not at `optimize!`): fixed, the model is
  solved first; added an SCS test that start values are still set (no existing test covered it:
  `test_scvxstar_warmstart` never accepts a step).
- NEWS listed `get_trajectory_stt` as breaking although it is new: fixed.
- Dual warning wording overstated what was skipped: reworded ("(some) … are skipped").
- `examples/plots/` neither tracked nor ignored: git-ignored.
