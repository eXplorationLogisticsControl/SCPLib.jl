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
  - Review fixes for steps 2–3 (steps 2–3 and their fixes are local, not yet pushed).
- **Next: step 4.** See "Handoff notes" at the end of this file.
- `TrustRegions` (on `main`) has an unused `:StateDependent` tag; steps 3–4 will take it over.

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

### Later (out of scope for v1)
- Impulsive / mixed problems: second-order terms through the impulse map (`Φ_A ⋅ B(u)`).
- Forward-backward shooting.
- `ν` contributions from `g_noncvx` / `h_noncvx`.
- User-supplied analytic `f_yy`; exploiting STT symmetry (`Ψ[i,a,b] = Ψ[i,b,a]`).
- Per-variable scaling of `ν`.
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

### Handoff notes (for whoever picks up step 4)

- **Workflow the user asked for:** for each step, implement it, commit it, then run an
  adversarial review (a fresh agent given the code and spec, not your conclusions). Fix the
  findings, commit, and record the disposition in this file. Don't push; the user pushes.
- **Running tests:** run from `test/` with `julia --project=.. runtests.jl`, which takes about
  6 min in total. A single file:
  `julia --project=.. -e 'using Test; include("../src/SCPLib.jl"); verbosity=0; get_plot=false; include("test_stt.jl")'`.
  Filter out the `Replacing docs` warnings. The first load compiles for about 1–2 min.
- **Uniform-mode regression harness** (used for step 3): record `(x, u, x_ref, u_ref, tr.Δ,
  tr_u.Δ, tr_active)` at every iteration of 23 existing test files by adding a more specific
  `trust_region_limiting` method that logs and `invoke`s the generic one, `serialize` the log, and
  compare before/after with `isequal`. Re-create it for step 4 (it lived in the session scratchpad).
- **Julia closure-capture trap (hit 3 times so far):** if a closure assigns a name that is also a
  local of the enclosing function (`res = …`, or `(; params, u) = pu`), it overwrites that local
  (boxed capture). Use distinct names inside closures.
- **Where step 4 hooks in:**
  - Remove the `error(...)` guard at the top of `solve!` in `scvxstar.jl` and `scvx.jl`
    (marked `TODO(#19 step 4)`).
  - Validation in `solve!`: `ContinuousProblem`, `shooting_method == :multiple`; warn (choice 5)
    if `nu > 0` and `use_trustregion_control = false`.
  - Flag lifecycle (choice 8): every `solve!` of all four algorithms sets
    `prob.compute_nonlinearity_index` — add a dispatching setter, since only `ContinuousProblem`
    has the field.
  - In the reference-update branch, call `set_trust_region_shape!(algo, prob)` between
    `set_linearized_constraints!` and `set_trust_region_constraints!`. It errors on a stale ν,
    builds a lazy `tr_u`, and clamps `δ_s` into the effective range.
  - `clamp_trust_region!` and `mask_unused_control_trust_region!` at the start of `solve!`
    already handle the mode. `update_trust_region!`'s return value already means "a radius
    changed", so `flag_trust_region` needs no change.
  - Iteration printout: show `δ_s` in the Δ column in this mode; store `solution.info[:δ_s]`.
  - `tr_shape_bounds = (1e-3, 1e3)` is accepted as the default for now; don't change it in
    step 4 (step 5's pendulum benchmark may tune it).
