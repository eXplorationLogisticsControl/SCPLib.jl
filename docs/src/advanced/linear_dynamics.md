# Linear dynamics with non-convex constraints

Many problems have linear (affine) dynamics, such as a double integrator, Clohessy–Wiltshire relative motion, or a linearized attitude model. They become non-convex only through their path or boundary constraints: obstacle avoidance, a minimum-thrust bound, or a terminal state on a sphere. In that case, the multiple-shooting linearization of the dynamics

```math
x_{k+1} = \Phi_{A,k}\, x_k + \Phi_{B,k}\, u_k + \Phi_{c,k}, \qquad k = 1, \dots, N-1,
```

is **exact**, and it does **not depend on the reference** ``(\bar{x}, \bar{u})``. `set_linear_dynamics!` computes ``\Phi_A, \Phi_B, \Phi_c`` once and stores them in the problem. After that, `solve!` does no ODE propagation with any algorithm (`SCvxStar`, `SCvx`, `FixedTRWSCP`, `ProxLinear`). The non-convex constraints are set up as usual with `g_noncvx` / `h_noncvx`.

## Setting up the problem

The example below is a planar double integrator ``\ddot{r} = u`` with state ``x = [r; v]``. It has:

- a circular obstacle that every node must avoid: the non-convex path constraint ``h_k = R - \lVert r_k - c \rVert \le 0``, with ``nh = N``;
- a final position on a circle of radius ``r_f``: the non-convex boundary constraint ``g = \lVert r_N \rVert^2 - r_f^2 = 0``, with ``ng = 1``;
- a fixed initial state, zero final velocity, and ``\lVert u_k \rVert \le 2``, which are all convex and go straight into the JuMP model.

```julia
using SCPLib, JuMP, Clarabel, LinearAlgebra

nx, nu, N = 4, 2, 20
times = LinRange(0.0, 5.0, N)
x0 = [-2.0, 0.0, 0.0, 0.0]
c_obs, R_obs, r_f = [-1.4, 1.1], 0.3, 2.1

function eom!(dx, x, p, t)          # linear: ẋ = A x + B u
    dx[1:2] .= x[3:4]
    dx[3:4] .= p.u
    return
end

h_noncvx(cache, x, u) = [R_obs - norm(x[1:2, k] - c_obs) for k in 1:N]   # ≤ 0
g_noncvx(cache, x, u) = [sum(abs2, x[1:2, N]) - r_f^2]                   # = 0
objective(x, u) = sum(abs2, u)

xf_guess = [r_f, 0.5, 0.0, 0.0]
x_ref = reduce(hcat, [x0 + (k-1)/(N-1) * (xf_guess - x0) for k in 1:N])
u_ref = zeros(nu, N-1)

prob = ContinuousProblem(Clarabel.Optimizer, eom!, nothing, objective, times, x_ref, u_ref;
                         ng = 1, g_noncvx = g_noncvx, nh = N, h_noncvx = h_noncvx)
set_silent(prob.model)
@constraint(prob.model, prob.model[:x][:, 1] .== x0)
@constraint(prob.model, prob.model[:x][3:4, N] .== 0.0)
@constraint(prob.model, [k = 1:N-1], [2.0; prob.model[:u][:, k]] in SecondOrderCone())

set_linear_dynamics!(prob)          # discretize once; no ODE propagation from here on

algo = SCvxStar(nx, N; ng = 1, nh = N, w0 = 1e2, w_max = 1e3)   # see "Choosing w_max and beta"
sol = solve!(algo, prob, copy(x_ref), copy(u_ref); maxiter = 100)
```

This returns `:Optimal` after 49 iterations with ``J_0 = 2.152925``. The obstacle and the terminal circle are both active at the solution.

## Two ways to provide the matrices

- **`set_linear_dynamics!(prob)`.** The continuous-time `eom!` is discretized once with the default ODE propagation, about ``x = 0, u = 0`` (pass `x_ref`/`u_ref` to choose another point; for linear dynamics the result is the same). This works for time-varying dynamics ``\dot{x} = A(t)x + B(t)u + c(t)`` with ``u`` held constant on each segment. A `u_bias` given to the problem is folded into ``\Phi_c``. For an `ImpulsiveProblem`, `dfdu` may depend on ``t`` only.
- **`set_linear_dynamics!(prob; Φ_A, Φ_B, Φ_c)`.** You supply discrete-time matrices of size `(nx,nx,N-1)`, `(nx,nu,N-1)` and `(nx,N-1)`, and `eom!` is never called by `solve!`. The matrices are used as given. If the problem has a non-zero `u_bias`, include ``\Phi_{B,k}\,u^{\mathrm{bias}}_k`` in ``\Phi_{c,k}`` yourself; a warning reminds you.

Notes:

- Only `ContinuousProblem` and `ImpulsiveProblem` with `shooting_method = :multiple` are supported.
- Linearity is not checked. With a nonlinear `eom!`, the frozen matrices are only the linearization about the discretization point, and the solution will not satisfy `eom!`.
- `set_linear_dynamics!` installs the `set_dynamics_cache!` and `fun_get_trajectory` hooks. It warns if it replaces hooks you set yourself.
- `get_trajectory(prob, x, u)` still integrates `eom!`. Use `SCPLib.get_dynamics_defects(prob, x, u)` to evaluate the defects of the frozen dynamics.

## What SCP does on such a problem

The virtual control ``\xi^{\mathrm{dyn}}`` on the dynamics is kept. Because the linearized dynamics are exact, the candidate's true defect equals ``\xi^{\mathrm{dyn}}``, so the dynamics never cause a gap between the predicted and actual merit reductions. The ratio test, and therefore the trust region, reacts only to the linearization error of ``g`` and ``h``. Keeping ``\xi^{\mathrm{dyn}}`` soft also avoids artificially infeasible subproblems when the initial guess is not dynamically feasible.

The curvature of each constraint decides which side its linearization errs on:

- ``h = R - \lVert r - c \rVert`` is **concave**, so its linearization over-estimates it. The linearized constraint is conservative: a candidate that satisfies it also satisfies ``h \le 0``.
- ``g = \lVert r_N \rVert^2 - r_f^2`` is **convex**, so its linearization under-estimates it. The linearization error ``g - g_{\mathrm{lin}}`` is never negative: a candidate whose linearized ``g`` is ``\approx 0`` lands slightly **outside** the circle, by an amount of order (step size)². This one-sided error is what makes the penalty settings matter below.

If ``g`` or ``h`` is nonlinear in ``u`` (for example a minimum-thrust bound ``\lVert u \rVert \ge u_{\min}``), set `use_trustregion_control = true`. Otherwise the trust region does not bound the control step that the linearization error depends on.

## Choosing `w_max` and `beta`

SCvx* penalizes the constraint violations with an augmented Lagrangian: ``\lambda^\top g + \tfrac{w}{2}\lVert g \rVert^2``, and the same for ``h^+`` with ``\mu`` and for the dynamics defect. On an accepted step with ``|\Delta J| < \delta``, it updates the multipliers at the new reference (``\lambda \leftarrow \lambda + w\, g``) and the weight ``w \leftarrow \min(\beta w, w_{\max})``, then tightens ``\delta``. The defaults are `beta = 2`, `gamma = 0.9`, `w_max = 1e16`. See [Multiplier and penalty updates](@ref scp-multiplier-updates) on the SCvx* page for the full rules.

### Why a `w_max` that is too high fails

With the defaults, the example above does not reach the optimum within 300 iterations. SCvx* becomes feasible early, but it ends at ``J_0 = 2.658``, about 23 % above the optimum ``2.152926``. The run has two phases.

**Phase 1: `w` and ``\lambda`` grow while the trust region collapses** (roughly iterations 35–120).

1. *Small steps pass the stationarity test.* As the trust region shrinks, ``|\Delta J|`` is small because the *step* is small, not because the reference is nearly stationary. The test ``|\Delta J| < \delta`` still passes, so ``\lambda`` and ``w`` are updated on almost every accepted step, and ``w`` doubles each time.
2. *The multiplier drifts with the one-sided error.* The update adds ``w\,g`` at the candidate. Because the linearization error of the convex ``g`` is one-sided, ``g`` at the candidate is mostly positive, though not always. So ``\lambda`` drifts upward, with occasional setbacks: ``+2.8\times10^{3}`` after 80 iterations and ``+4.2\times10^{5}`` by iteration 150. The optimal multiplier is about ``-0.57``.
3. *Large `w` and ``\lambda`` make real steps unaffordable.* Moving along the circle costs about ``\lambda\,\kappa\,\Delta^2 + \tfrac{w}{2}\kappa^2\Delta^4`` in the merit, where ``\kappa`` is the curvature of ``g`` along the step and ``\Delta`` is the step size. It gains only about ``\lVert\nabla J_0\rVert\,\Delta`` in the objective. A step is accepted only while the cost stays below the gain, so the admissible step shrinks as ``\lambda`` and ``w`` grow. The trust region cycles through expand ×3, reject ÷2, a second reject ÷2, and accept, so it shrinks geometrically.

**Phase 2: crawling at the cap** (from about iteration 145). ``w`` reaches `w_max = 1e16` at iteration 120. ``\lambda`` and the trust region settle by about iteration 145 (``\lambda`` still grows from ``1.2\times10^{5}`` to ``4.2\times10^{5}`` in between). After that, every step is accepted, but the trust region stays at about ``6\times10^{-6}``. ``J_0`` decreases by only about ``8\times10^{-6}`` per iteration (2.6593 at iteration 150, 2.6581 at iteration 300), far too slowly to reach the optimum.

The run cannot detect convergence in either phase. Every step ends on the trust-region boundary, so the convergence test (``|\Delta J| \le \texttt{tol\_opt}`` on a step *not* bounded by the trust region) never passes. It ends `:Feasible`, with a tiny ``\chi``, at a point that is not optimal.

This is not specific to frozen dynamics: propagating the ODE instead gives the same 300 iterates. It does need a non-convex constraint whose linearization errs on one side; a convex equality constraint such as the terminal circle is the typical case.

**Symptoms.** ``\chi`` is already small (≈ 1e-6 or below), but the run does not stop, and then either:

- *in phase 1:* each accepted step (trust-region ratio ``\rho \approx 0.8``–``1``, trust region expanded) is followed by a rejection with strongly negative ``\rho`` (about −6 to −17), often then a second, milder rejection. The trust-region radius ``r_i`` shrinks steadily and ``w`` doubles every few iterations; or
- *in phase 2:* every step is accepted, but ``w`` sits at `w_max`, ``r_i`` is constant and tiny, and ``J_0`` changes by a nearly constant small amount per iteration.

The clearest sign is a multiplier far beyond the scale of ``J_0``. To check it, record ``\lambda`` in a callback:

```julia
λ_hist = Float64[]
cb = (algo, sol, it, J0, χ) -> push!(λ_hist, algo.λ[1])
algo = SCvxStar(nx, N; ng = 1, nh = N, w0 = 1e2)       # a fresh algorithm: λ, w and Δ are stored in it
sol = solve!(algo, prob, copy(x_ref), copy(u_ref); callback = cb)
```

`solve!` overwrites the `x_ref` and `u_ref` it is given, and `algo` carries ``\lambda``, ``w`` and the trust region from one solve to the next. So pass copies of the initial guess and build a new `SCvxStar` for each comparison run.

### A `w_max` that is too low can also fail

``w`` drives the remaining constraint violation to zero while ``\lambda`` is still inaccurate. With a low cap, ``\chi`` can stall above `tol_feas` instead of decreasing. In the example, with `w_max = 1e2`, ``\chi`` is ``1.2\times10^{-5}`` at iteration 50, ``3.9\times10^{-6}`` at 100 and ``1.4\times10^{-5}`` at 300. With `w_max = 1e4`, it sits at ``1.5\times10^{-6}``, just above the default `tol_feas = 1e-6`, from iteration 50 onward. Both runs end at the right ``J_0`` but report `:MaxIterReached`.

Problems whose nonlinearity is mainly in the dynamics can need ``w`` to grow further. One example is the CR3BP transfer in the tests (`test_scvxstar_dynamics_userdefined.jl`, 100 iterations, with `w0` tuned automatically to about 165):

| Setting | Status | Iterations |
| --- | --- | --- |
| default (`w_max = 1e16`) | `:Optimal` | 81 |
| `w_max = 1e6` | `:Optimal` | 50 |
| `w_max = 1e3` | `:MaxIterReached`, ``\chi = 0.03`` | 100 |
| `beta = 1.2` | `:MaxIterReached`, ``\chi = 4\times10^{-4}`` | 100 |

The CR3BP example in [Impulsive control with variable time](impulsive_control_variable_time.md) also uses `w_max = 1e6`.

### Measured on the example

`w0 = 1e2`, `maxiter = 300`, all other settings at their defaults:

| Setting | Status | Iterations | ``J_0`` | ``\chi`` | Final ``\lambda`` |
| --- | --- | --- | --- | --- | --- |
| defaults (`w_max = 1e16`, `beta = 2`) | `:Feasible` | 300 | 2.658111 | 6e-15 | ``+4.2\times10^{5}`` |
| `w_max = 1e2` | `:MaxIterReached` | 300 | 2.152927 | 1.4e-5 | −0.571 |
| `w_max = 1e3` | `:Optimal` | 49 | 2.152925 | 7.5e-7 | −0.569 |
| `w_max = 1e4` | `:MaxIterReached` | 300 | 2.152926 | 1.5e-6 | −0.585 |
| `w_max = 1e5` | `:Optimal` | 121 | 2.152926 | 7.5e-8 | −0.562 |
| `w_max = 1e6` | `:Optimal` | 125 | 2.152926 | 5.8e-7 | +0.040 |
| `beta = 1.2` | `:Optimal` | 31 | 2.152926 | 2.7e-7 | −0.569 |
| `beta = 1.5` | `:Optimal` | 25 | 2.152926 | 5.2e-7 | −0.569 |

The outcome does not change monotonically with `w_max`. With `w_max = 1e6`, ``\lambda`` differs from −0.57 because the penalty term contributes ``w\,g`` to the effective multiplier.

### Guidelines

There is no single setting that suits every problem. The two problems above pull in opposite directions: lowering `beta` or `w_max` far enough to fix the linear-dynamics example breaks the CR3BP transfer, which needs ``w`` to grow.

- **Start with a moderate cap such as `w_max = 1e6`.** It reached `:Optimal` on both problems above, and it was faster than the default on the CR3BP transfer. On the linear-dynamics example it needed 125 iterations, more than the default `maxiter = 100`, so raise `maxiter` with it.
- **If the symptoms above appear, change one setting and compare `J_0`.** For problems whose only nonlinearity is a few non-convex constraints (exact or nearly linear dynamics), a smaller `beta` (1.2–1.5) or a lower `w_max` lets ``\lambda`` converge before ``w`` grows large. On the example, `beta = 1.5` and `beta = 1.2` were the fastest settings tested.
- **If ``\chi`` stalls just above `tol_feas` at a stable ``J_0``, raise `w_max` or loosen `tol_feas`.** Changing `beta` does not help here, because ``w`` is already at the cap. A higher cap is not always better, so verify the result rather than assuming it.
- **Do not trust the status alone.** A run that ends `:Feasible` or `:MaxIterReached` with a tiny ``\chi`` may still be far from optimal. Solving with two different settings (for example `w_max = 1e3` and `beta = 1.5`), each with a fresh `SCvxStar` and copies of the initial guess, and comparing ``J_0`` is a cheap check.
- **Treat `:Optimal` as convergence to a local optimum only.** With non-convex constraints, a different initial guess may lead to a different local optimum.
