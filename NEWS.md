# SCPLib.jl release notes

## v0.3.0

### Breaking

- **`get_trajectory` returns a `Vector` of `ODESolution`s.** `get_trajectory` and
  `get_trajectory_augmented` (for `ContinuousProblem`, `ImpulsiveProblem` and `MixedProblem`) used
  to return the `EnsembleSolution` from `solve`. They now return a plain
  vector with one `ODESolution` per segment, as the forward-backward variants already did.
  Indexing (`sols[k]`), iteration (`for sol in sols`) and `Array(sol)` work as before. Code that
  used `EnsembleSolution`-specific API on the result, such as `sols.u`, `sols.converged` or the
  ensemble plot recipe, must change: use `sols` itself in place of `sols.u`.
  Reason: from SciMLBase 3 (OrdinaryDiffEq 7), indexing or iterating an `EnsembleSolution` yields
  scalars instead of trajectories.

### New

- State-dependent trust region (Bernardini, Baresi & Armellin, 2024) for `SCvxStar` and `SCvx`:
  `trust_region_type = :state_dependent`, with the radii shaped by a nonlinearity index computed
  from second-order state-transition tensors (see the "State-dependent trust region" docs page).
- Step-size stopping rule for `SCvxStar` and `SCvx` `solve!`: `tol_step` / `tol_step_u`
  (`solution.info[:converged_by] = :step`).
- `solution.info` records the ratio-test quantities of every iteration: `:ρ`, `:ΔL` and
  `:step_kind`.
- Second-order state-transition tensor utilities (`SCPLib.get_trajectory_stt`, which also returns a
  `Vector` of `ODESolution`s, and `set_nonlinearity_index!`).
- Earth–Dionysus (paper §4.2) and CR3BP examples for the state-dependent trust region.
- `CITATION.cff`.

### Fixes

- Works with OrdinaryDiffEq 7 / SciMLBase 3 as well as OrdinaryDiffEq 6.
- `warmstart_primal` / `warmstart_dual` no longer fail with solvers that accept no start values
  (e.g. Clarabel): unsupported start values are skipped with a one-time warning.

This release also contains the changes merged to `main` since v0.2.0, including the linear
dynamics interface (#91), mixed continuous/impulsive control problems (#81) and the fix for
repeated solves (#87).
