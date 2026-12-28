"""Continuous SCP problem"""


mutable struct ContinuousProblem <: OptimalControlProblem
    nx::Int
    nu::Int
    N::Int
    Nu::Int

    ng::Int
    nh::Int

    eom!::Function
    eom_aug!::Function
    params

    times::Union{Vector,LinRange}

    objective::Function                     # (x,u) -> J0
    g_noncvx::Union{Function,Nothing}       # (cache,x,u) -> g
    ∇g_noncvx::Union{Function,Nothing}      # (cache,x,u) -> ∇g
    h_noncvx::Union{Function,Nothing}       # (cache,x,u) -> h
    ∇h_noncvx::Union{Function,Nothing}      # (cache,x,u) -> ∇h

    model::Model
    model_nl_references::Vector{Symbol}

    lincache::AbstractLinearizationCache

    ode_ensemble_method
    ode_method
    ode_reltol::Float64
    ode_abstol::Float64

    fun_get_trajectory::Union{Function,Nothing}
    set_dynamics_cache!::Union{Function,Nothing}
    set_linearized_constraints!::Union{Function,Nothing}

    u_bias::Matrix
    shooting_method::Symbol

    # second-order (STT) pass for the state-dependent trust region
    eom_stt!                                # (dy, y, (; params, u), t), or `nothing` until first built
    stt_reltol::Float64
    stt_abstol::Float64
    compute_nonlinearity_index::Bool        # set by `solve!`; see `set_nonlinearity_index!`
end


function Base.show(io::IO, prob::ContinuousProblem)
    @printf("Continuous optimal control problem\n")
    @printf("  Shooting method : %s\n", prob.shooting_method)
    @printf("  nx              : %d\n", prob.nx)
    @printf("  nu              : %d\n", prob.nu)
    @printf("  N               : %d\n", prob.N)
    @printf("  ng              : %d\n", prob.ng)
    @printf("  nh              : %d\n", prob.nh)
    @printf("  ODE ensemble    : %s\n", prob.ode_ensemble_method)
    @printf("  ODE method      : %s\n", prob.ode_method)
    @printf("  ODE reltol      : %1.4e\n", prob.ode_reltol)
    @printf("  ODE abstol      : %1.4e\n", prob.ode_abstol)
    if prob.compute_nonlinearity_index
        @printf("  STT reltol      : %1.4e\n", prob.stt_reltol)
        @printf("  STT abstol      : %1.4e\n", prob.stt_abstol)
    end
end


"""
Initialize augmented state for continuous dynamics
"""
function init_continuous_dynamics_xaug(x0::Vector, nx::Int, nu::Int)
    return [x0;
            reshape(I(nx), nx^2);
            zeros(nx * nu)];
end



"""
    get_trajectory(prob, x_ref, u_ref) -> (sols, g_dynamics)

Propagate `prob.eom!` over each of the `N-1` segments, segment `k` starting from the node
`x_ref[:,k]` with the control `u_ref[:,k]` (plus `prob.u_bias`). Returns `sols`, a vector with one
`ODESolution` per segment (`sols[k]`, `for sol in sols` and `Array(sol)` give segment `k`'s
trajectory), and the multiple-shooting defects `g_dynamics` (`nx × (N-1)`: `x_ref[:,k+1]` minus the
propagated end of segment `k`), whatever `prob.shooting_method` is; use
`get_trajectory_forwardbackward` for the forward-backward defect. Also defined for
`ImpulsiveProblem` and `MixedProblem`, where the impulse at node `k` is applied at the start of
segment `k`.

!!! compat "SCPLib 0.3"
    Before v0.3.0, `sols` was the `EnsembleSolution` returned by `solve`. It is now a plain vector,
    because from SciMLBase 3 (OrdinaryDiffEq 7) indexing an `EnsembleSolution` no longer returns
    trajectories. Indexing, iteration and `Array(sol)` work as before; replace `sols.u` by `sols`.
"""
function get_trajectory(prob::ContinuousProblem, x_ref::Union{Matrix,Adjoint}, u_ref::Union{Matrix,Adjoint})
    g_dynamics = zeros(prob.nx, prob.N-1)
    u_pool = make_u_pool(prob.nu, prob.N - 1)
    p_placeholder = dynamics_input(prob.params, u_pool[1])
    prob_func = function(ode_problem, ctx_or_i, repeat = nothing)
        i = ensemble_sim_id(ctx_or_i)
        fill_segment_control!(u_pool[i], u_ref, prob.u_bias, i)
        remake(ode_problem,
            u0 = x_ref[:, i],
            tspan = (prob.times[i], prob.times[i+1]),
            p = dynamics_input(prob.params, u_pool[i]),
        )
    end
    base_ode_problem = ODEProblem(
        prob.eom!,
        x_ref[:,1],
        [0.0, 1.0],   # place holder
        p_placeholder,
    )
    ensemble_prob = EnsembleProblem(base_ode_problem, prob_func = prob_func)
    sols = solve(
        ensemble_prob,
        prob.ode_method,
        prob.ode_ensemble_method;
        trajectories = prob.N - 1,
        reltol = prob.ode_reltol,
        abstol = prob.ode_abstol,
        verbose = ode_verbose(),
    )
    trajs = ensemble_trajectories(sols)
    for (k,sol) in enumerate(trajs)
        g_dynamics[:,k] = x_ref[:,k+1] - sol.u[end][1:prob.nx]
    end
    return trajs, g_dynamics
end


"""
Propagate augmented dynamics with continuous control
This function also constructs state-transition matrices and 
evaluates dynamics residuals.
"""
function get_trajectory_augmented(prob::ContinuousProblem, x_ref::Union{Matrix,Adjoint}, u_ref::Union{Matrix,Adjoint})
    g_dynamics = zeros(prob.nx, prob.N-1)
    u_pool = make_u_pool(prob.nu, prob.N - 1)
    p_placeholder = dynamics_input(prob.params, u_pool[1])
    prob_func = function(ode_problem, ctx_or_i, repeat = nothing)
        i = ensemble_sim_id(ctx_or_i)
        _x0_aug = init_continuous_dynamics_xaug(x_ref[:,i], prob.nx, prob.nu)
        fill_segment_control!(u_pool[i], u_ref, prob.u_bias, i)
        remake(ode_problem,
            u0 = _x0_aug,
            tspan = (prob.times[i], prob.times[i+1]),
            p = dynamics_input(prob.params, u_pool[i]),
        )
    end
    base_ode_problem = ODEProblem(
        prob.eom_aug!,
        init_continuous_dynamics_xaug(x_ref[:,1], prob.nx, prob.nu),
        [0.0, 1.0],   # place holder
        p_placeholder,
    )
    ensemble_prob = EnsembleProblem(base_ode_problem, prob_func = prob_func)
    sols = solve(
        ensemble_prob,
        prob.ode_method,
        prob.ode_ensemble_method;
        trajectories = prob.N - 1,
        reltol = prob.ode_reltol,
        abstol = prob.ode_abstol,
        verbose = ode_verbose(),
    )
    trajs = ensemble_trajectories(sols)
    for (k,sol) in enumerate(trajs)
        g_dynamics[:,k] = x_ref[:,k+1] - sol.u[end][1:prob.nx]
    end
    return trajs, g_dynamics
end


"""
    get_trajectory_stt(prob::ContinuousProblem, x_ref, u_ref)

Propagate the second-order (STT) variational equations `prob.eom_stt!` over every shooting
segment of a multiple-shooting problem, from `x_ref[:,k]` with the segment control
`u_ref[:,k] + u_bias[:,k]`, at the tolerances `prob.stt_reltol` / `prob.stt_abstol`.
Builds `prob.eom_stt!` from `prob.eom!` on first use. Returns a vector with one `ODESolution` per
segment; unpack each final state with `unpack_continuous_stt_state`.
"""
function get_trajectory_stt(prob::ContinuousProblem, x_ref::Union{Matrix,Adjoint}, u_ref::Union{Matrix,Adjoint})
    @assert prob.shooting_method == :multiple "The STT pass supports multiple shooting only"
    if isnothing(prob.eom_stt!)
        prob.eom_stt! = get_continuous_stt_eom(prob.eom!, prob.nx, prob.nu)
    end
    nx, nu = prob.nx, prob.nu
    u_pool = make_u_pool(nu, prob.N - 1)
    p_placeholder = dynamics_input(prob.params, u_pool[1])
    prob_func = function(ode_problem, ctx_or_i, repeat = nothing)
        i = ensemble_sim_id(ctx_or_i)
        fill_segment_control!(u_pool[i], u_ref, prob.u_bias, i)
        remake(ode_problem,
            u0 = init_continuous_stt_state(x_ref[:, i], nx, nu),
            tspan = (prob.times[i], prob.times[i+1]),
            p = dynamics_input(prob.params, u_pool[i]),
        )
    end
    base_ode_problem = ODEProblem(
        prob.eom_stt!,
        init_continuous_stt_state(x_ref[:, 1], nx, nu),
        [0.0, 1.0],   # place holder
        p_placeholder,
    )
    ensemble_prob = EnsembleProblem(base_ode_problem, prob_func = prob_func)
    sols = solve(
        ensemble_prob,
        prob.ode_method,
        prob.ode_ensemble_method;
        trajectories = prob.N - 1,
        reltol = prob.stt_reltol,
        abstol = prob.stt_abstol,
        verbose = ode_verbose(),
    )
    return ensemble_trajectories(sols)
end


function get_trajectory_forwardbackward(prob::ContinuousProblem, x_ref::Union{Matrix,Adjoint}, u_ref::Union{Matrix,Adjoint})
    _u_k = zeros(prob.nu)
    p_placeholder = dynamics_input(prob.params, _u_k)
    base_ode_problem = ODEProblem(
        prob.eom!,
        x_ref[:,1],
        [0.0, 1.0],   # place holder
        p_placeholder,
    )
    sols = Vector{ODESolution}(undef, prob.N-1)
    
    # forward shooting
    Nu_fwd = div(prob.N, 2)
    xk_fwd = copy(x_ref[:,1])
    for k in 1:Nu_fwd
        fill_segment_control!(_u_k, u_ref, prob.u_bias, k)
        ode_problem = remake(base_ode_problem,
            u0 = xk_fwd,
            tspan = (prob.times[k], prob.times[k+1]),
            p = dynamics_input(prob.params, _u_k),
        )
        sols[k] = solve(ode_problem, prob.ode_method; reltol = prob.ode_reltol, abstol = prob.ode_abstol, verbose = ode_verbose())
        xk_fwd = sols[k].u[end][1:prob.nx]
    end
    
    # backward shooting
    xk_bwd = copy(x_ref[:,end])
    for k in prob.N-1:-1:Nu_fwd+1
        fill_segment_control!(_u_k, u_ref, prob.u_bias, k)
        ode_problem = remake(base_ode_problem,
            u0 = xk_bwd,
            tspan = (prob.times[k+1], prob.times[k]),
            p = dynamics_input(prob.params, _u_k),
        )
        sols[k] = solve(ode_problem, prob.ode_method; reltol = prob.ode_reltol, abstol = prob.ode_abstol, verbose = ode_verbose())
        xk_bwd = sols[k].u[end][1:prob.nx]
    end
    g_dynamics = zeros(prob.nx,1)
    g_dynamics[:,1] = xk_bwd - xk_fwd
    return sols, g_dynamics
end


"""
Propagate augmented dynamics with continuous control
This function also constructs state-transition matrices and evaluates dynamics residual at the match point.
"""
function get_trajectory_augmented_forwardbackward(prob::ContinuousProblem, x_ref::Union{Matrix,Adjoint}, u_ref::Union{Matrix,Adjoint})
    _u_k = zeros(prob.nu)
    p_placeholder = dynamics_input(prob.params, _u_k)
    base_ode_problem = ODEProblem(
        prob.eom_aug!,
        init_continuous_dynamics_xaug(x_ref[:,1], prob.nx, prob.nu),
        [0.0, 1.0],   # place holder
        p_placeholder,
    )
    sols = Vector{ODESolution}(undef, prob.N-1)
    
    # forward shooting
    Nu_fwd = div(prob.N, 2)
    xk_fwd = copy(x_ref[:,1])
    for k in 1:Nu_fwd
        fill_segment_control!(_u_k, u_ref, prob.u_bias, k)
        ode_problem = remake(base_ode_problem,
            u0 = init_continuous_dynamics_xaug(xk_fwd, prob.nx, prob.nu),
            tspan = (prob.times[k], prob.times[k+1]),
            p = dynamics_input(prob.params, _u_k),
        )
        sols[k] = solve(ode_problem, prob.ode_method; reltol = prob.ode_reltol, abstol = prob.ode_abstol, verbose = ode_verbose())
        xk_fwd = sols[k].u[end][1:prob.nx]
    end
    
    # backward shooting
    xk_bwd = copy(x_ref[:,end])
    for k in prob.N-1:-1:Nu_fwd+1
        fill_segment_control!(_u_k, u_ref, prob.u_bias, k)
        ode_problem = remake(base_ode_problem,
            u0 = init_continuous_dynamics_xaug(xk_bwd, prob.nx, prob.nu),
            tspan = (prob.times[k+1], prob.times[k]),
            p = dynamics_input(prob.params, _u_k),
        )
        sols[k] = solve(ode_problem, prob.ode_method; reltol = prob.ode_reltol, abstol = prob.ode_abstol, verbose = ode_verbose())
        xk_bwd = sols[k].u[end][1:prob.nx]
    end
    g_dynamics = zeros(prob.nx,1)
    g_dynamics[:,1] = xk_bwd - xk_fwd
    return sols, g_dynamics
end


"""
Construct a continuous optimal control problem


If `set_dynamics_cache!` is provided, it will be used to set STM's to `prob.lincache`.
The signature of `set_dynamics_cache!` should be:
```julia
set_dynamics_cache!(prob::OptimalControlProblem, x_ref::Union{Matrix,Adjoint}, u_ref::Union{Matrix,Adjoint}, y_ref::Union{Matrix,Nothing})
```
and the function should return the dynamics residuals. 
See `set_dynamics_cache!` for more details.
    
# Arguments:
- `optimizer`: optimizer for the JuMP model
- `eom!::Function`: continuous dynamics with signature `(dx, x, (; params, u), t)`
- `params`: immutable physical parameters (must not contain segment control)
- `objective::Function`: objective function
- `times`: time points
- `x_ref`: reference state
- `u_ref`: reference control
- `eom_aug!::Function`: augmented dynamics function
- `ng::Int`: number of non-convex equality constraints
- `g_noncvx::Union{Function,Nothing}`: non-convex equality constraints with signature `(lincache, x, u) -> g`
- `∇g_noncvx::Union{Function,Nothing}`: gradient of non-convex equality constraints with signature `(lincache, x, u) -> ∇g`
- `nh::Int`: number of non-convex inequality constraints
- `h_noncvx::Union{Function,Nothing}`: non-convex inequality constraints with signature `(lincache, x, u) -> h`
- `∇h_noncvx::Union{Function,Nothing}`: gradient of non-convex inequality constraints with signature `(lincache, x, u) -> ∇h`
- `ode_ensemble_method`: ensemble method for the ODE solver
- `ode_method`: method for the ODE solver
- `ode_reltol`: relative tolerance for the ODE solver
- `ode_abstol`: absolute tolerance for the ODE solver
- `fun_get_trajectory::Union{Function,Nothing}`: user-defined function `(prob, x, u) -> (sols, g_dynamics)`
  that evaluates the dynamics defects `g_dynamics` (an `nx`-by-`N-1` `Matrix{Float64}`) in place of ODE
  propagation; all algorithms use it for the merit function and the constraint violation. It must be
  consistent with the dynamics model of `set_dynamics_cache!` (see `get_dynamics_defects`)
- `set_dynamics_cache!::Union{Function,Nothing}`: user-defined function to set the dynamics cache
- `set_linearized_constraints!::Union{Function,Nothing}`: optional override for `set_linearized_constraints!`.
  Signature: `(prob, x_ref, u_ref) -> (g_dynamics_ref, g_ref, h_ref)`. Must register JuMP name
  `:constraint_dynamics`; SCPLib still registers `g_noncvx`/`h_noncvx` constraints when configured.
- `u_bias::Union{Matrix,Nothing}`: bias on the control
- `eom_stt!`: second-order (STT) variational equations `eom_stt!(dy, y, (; params, u), t)` with
  `y = [x; vec(Φ); vec(Ψ)]`, used only by the state-dependent trust region. Built on first use
  from `eom!` with `get_continuous_stt_eom` if not given; pass
  `get_continuous_stt_eom(eom, nx, nu; inplace = false)` for an out-of-place `eom` that also has a
  4-argument method, or your own function with the same layout.
- `stt_reltol`, `stt_abstol`: ODE tolerances of the STT pass (default `max(ode_reltol, 1e-8)`,
  `max(ode_abstol, 1e-8)`). The STT only shapes the trust region, so it is integrated more
  loosely than the first-order pass.
"""
function ContinuousProblem(
    optimizer,
    eom!::Function,
    params,
    objective::Function,
    times,
    x_ref,
    u_ref;
    eom_aug! = nothing,
    ng::Int = 0,
    g_noncvx::Union{Function,Nothing} = nothing,
    ∇g_noncvx::Union{Function,Nothing} = nothing,
    nh::Int = 0,
    h_noncvx::Union{Function,Nothing} = nothing,
    ∇h_noncvx::Union{Function,Nothing} = nothing,
    ode_ensemble_method = SciMLBase.EnsembleSerial(),
    ode_method = Tsit5(),
    ode_reltol::Float64 = 1e-12,
    ode_abstol::Float64 = 1e-12,
    fun_get_trajectory::Union{Function,Nothing} = nothing,
    set_dynamics_cache!::Union{Function,Nothing} = nothing,
    set_linearized_constraints!::Union{Function,Nothing} = nothing,
    u_bias::Union{Matrix,Nothing} = nothing,
    shooting_method::Symbol = :multiple,
    eom_stt! = nothing,
    stt_reltol::Float64 = max(ode_reltol, 1e-8),
    stt_abstol::Float64 = max(ode_abstol, 1e-8),
)
    @assert shooting_method in [:multiple, :forwardbackward]

    # get problem size from initial guess
    N = length(times)
    if shooting_method == :multiple
        @assert size(x_ref,2) == N
    else
        @assert size(x_ref,2) == 2
    end
    @assert size(u_ref,2) == N - 1
    nx, _ = size(x_ref)
    nu, _ = size(u_ref)

    # construct augmented EOM using automatic differentiation
    if isnothing(eom_aug!)
        eom_aug! = get_continuous_augmented_eom(eom!, params, nx, nu)
    end

    # initialize linearization cache
    if shooting_method == :multiple
        lincache = MultipleShootingCache(nx, nu, N, N-1, ng, nh)
    else
        lincache = ForwardBackwardCache(nx, nu, N, N-1, ng, nh)
    end

    # check if ∇g_noncvx is provided
    if !isnothing(g_noncvx) && isnothing(∇g_noncvx)
        ∇g_noncvx = function (lincache, x, u)
            return ForwardDiff.jacobian(z -> g_noncvx(lincache, unpack_flattened_variables(prob, z)...),
                                        stack_flatten_variables(prob, x, u))
        end
    end

    # check if ∇h_noncvx is provided
    if !isnothing(h_noncvx) && isnothing(∇h_noncvx)
        ∇h_noncvx = function (lincache, x, u)
            return ForwardDiff.jacobian(z -> h_noncvx(lincache, unpack_flattened_variables(prob, z)...),
                                        stack_flatten_variables(prob, x, u))
        end
    end

    # non-convex JuMP references
    model_nl_references = [:constraint_dynamics,
                           :constraint_trust_region_x_lb,
                           :constraint_trust_region_x_ub]

    if isnothing(u_bias)
        u_bias = zeros(nu,N)
    else
        @assert size(u_bias) == (nu,N)
    end

    # construct problem
    prob = ContinuousProblem(
        nx,
        nu,
        N,
        N-1,
        ng,
        nh,
        eom!,
        eom_aug!,
        params,
        times,
        objective,
        g_noncvx,
        ∇g_noncvx,
        h_noncvx,
        ∇h_noncvx,
        Model(optimizer),
        model_nl_references,
        lincache,
        ode_ensemble_method,
        ode_method,
        ode_reltol,
        ode_abstol,
        fun_get_trajectory,
        set_dynamics_cache!,
        set_linearized_constraints!,
        u_bias,
        shooting_method,
        eom_stt!,
        stt_reltol,
        stt_abstol,
        false,
    )

    # poopulate JuMP with variables
    @variable(prob.model, u[i=1:nu, k=1:N-1])
    if shooting_method == :multiple
        @variable(prob.model, x[i=1:nx, k=1:N])
        @variable(prob.model, ξ_dyn[i=1:nx, k=1:N-1])
    elseif shooting_method == :forwardbackward
        @variable(prob.model, x[i=1:nx, k=1:2])
        @variable(prob.model, ξ_dyn[i=1:nx, k=1:1])
    end

    if ng > 0
        @variable(prob.model, ξ[i=1:ng])
        push!(prob.model_nl_references, :constraint_g_noncvx)
    end

    if nh > 0
        @variable(prob.model, ζ[i=1:nh] >= 0.0)
        push!(prob.model_nl_references, :constraint_h_noncvx)
    end
    return prob
end


function stack_flatten_variables(prob::ContinuousProblem, x, u)
    nx_cols = prob.shooting_method == :forwardbackward ? 2 : prob.N
    Δz = [reshape(x, prob.nx * nx_cols);
          reshape(u, prob.nu * (prob.N-1))];
    return Δz
end


function unpack_flattened_variables(prob::ContinuousProblem, z)
    nx_cols = prob.shooting_method == :forwardbackward ? 2 : prob.N
    nx_len = prob.nx * nx_cols
    u_len = prob.nu * (prob.N - 1)
    x = reshape(z[1:nx_len], prob.nx, nx_cols)
    u = reshape(z[nx_len + 1:nx_len + u_len], prob.nu, prob.N-1)
    return x, u
end
