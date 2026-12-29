"""Setting contraints to convex subproblem"""


"""
Set linearized dynamics constraints for continuous problem
"""
function set_dynamics_cache!(
    prob::ContinuousProblem,
    x_ref::Union{Matrix,Adjoint},
    u_ref::Union{Matrix,Adjoint}
)
    sols, g_dynamics_ref = get_trajectory_augmented(prob, x_ref, u_ref)
    set_continuous_dynamics_cache!(prob.lincache, x_ref, u_ref, sols)
    return g_dynamics_ref
end


"""
Set linearized dynamics constraints for impulsive problem
"""
function set_dynamics_cache!(
    prob::ImpulsiveProblem,
    x_ref::Union{Matrix,Adjoint},
    u_ref::Union{Matrix,Adjoint},
)
    sols, g_dynamics_ref = get_trajectory_augmented(prob, x_ref, u_ref)
    set_impulsive_dynamics_cache!(prob.lincache, x_ref, u_ref, sols, prob.dfdu)
    return g_dynamics_ref
end


"""
Set linearized dynamics for a mixed continuous/impulsive problem.
"""
function set_dynamics_cache!(
    prob::MixedProblem,
    x_ref::Union{Matrix,Adjoint},
    u_ref::Union{Matrix,Adjoint},
)
    sols, g_dynamics_ref = get_trajectory_augmented(prob, x_ref, u_ref)
    set_mixed_dynamics_cache!(prob.lincache, x_ref, u_ref, sols, prob)
    return g_dynamics_ref
end


function set_dynamics_cache_forwardbackward!(prob::ContinuousProblem, x_ref::Union{Matrix,Adjoint}, u_ref::Union{Matrix,Adjoint})
    sols, g_dynamics_ref = get_trajectory_augmented_forwardbackward(prob, x_ref, u_ref)
    set_continuous_dynamics_cache!(prob.lincache, x_ref, u_ref, sols)
    return g_dynamics_ref
end


"""
    get_dynamics_defects(prob, x, u)

Dynamics defects of `(x, u)`, used by the algorithms for the merit function and the constraint
violation. Uses `prob.fun_get_trajectory(prob, x, u)` (which returns `(sols, g_dynamics)`) when it
is set, otherwise propagates `prob.eom!` according to `prob.shooting_method`.

The defects of the reference come from `set_dynamics_cache!` (or `prob.set_dynamics_cache!`), and
the ratio test compares the two: a custom `fun_get_trajectory` must use the same dynamics model.
"""
function get_dynamics_defects(prob::OptimalControlProblem, x, u)
    if !isnothing(prob.fun_get_trajectory)
        _, g_dynamics = prob.fun_get_trajectory(prob, x, u)
    elseif prob.shooting_method == :multiple
        _, g_dynamics = get_trajectory(prob, x, u)
    elseif prob.shooting_method == :forwardbackward
        _, g_dynamics = get_trajectory_forwardbackward(prob, x, u)
    else
        @error "Invalid shooting method: $(prob.shooting_method)"
    end
    return g_dynamics
end


"""
Set linearized constraints for non-convex constraints
"""
function set_linearized_constraints!(
    prob::OptimalControlProblem,
    x_ref::Union{Matrix,Adjoint},
    u_ref::Union{Matrix,Adjoint},
)
    # second-order pass for the state-dependent trust region: mark ν stale first, so that a
    # user override that does not refresh it is caught instead of silently reusing an old ν
    compute_ν = nonlinearity_index_requested(prob)
    if compute_ν
        invalidate_nonlinearity_index!(prob)
    end

    if hasproperty(prob, :set_linearized_constraints!) && !isnothing(prob.set_linearized_constraints!)
        g_dynamics_ref, _, _ = prob.set_linearized_constraints!(prob, x_ref, u_ref)
    else
        # set dynamics constraints
        if prob.shooting_method == :multiple
            if isnothing(prob.set_dynamics_cache!)
                g_dynamics_ref = set_dynamics_cache!(prob, x_ref, u_ref)         # default implementation
            else
                g_dynamics_ref = prob.set_dynamics_cache!(prob, x_ref, u_ref)    # user-defined implementation
            end
            if compute_ν
                set_nonlinearity_index!(prob, x_ref, u_ref)     # separate pass; Φ above is unchanged
            end
            if prob isa MixedProblem
                # Column k < N is a dense stack. Build it from VariableRefs so the
                # arrival-node NaNs in model[:u] are never indexed.
                dyn_cons = Any[]
                for k in 1:prob.N-1
                    uk = VariableRef[prob.model[:u][i, k] for i in 1:prob.nu]
                    push!(dyn_cons, @constraint(prob.model,
                        prob.model[:x][:,k+1] - (
                            prob.lincache.Φ_A[:,:,k]*prob.model[:x][:,k]
                            + prob.lincache.Φ_B[:,:,k]*uk
                            + prob.lincache.Φ_c[:,k]
                        ) == prob.model[:ξ_dyn][:,k]
                    ))
                end
                prob.model[:constraint_dynamics] = dyn_cons
            else
                @constraint(prob.model, constraint_dynamics[k in 1:prob.N-1],
                    prob.model[:x][:,k+1] - (prob.lincache.Φ_A[:,:,k]*prob.model[:x][:,k] + prob.lincache.Φ_B[:,:,k]*prob.model[:u][:,k] + prob.lincache.Φ_c[:,k]) == prob.model[:ξ_dyn][:,k]
                )
            end
        elseif prob.shooting_method == :forwardbackward
            if isnothing(prob.set_dynamics_cache!)
                g_dynamics_ref = set_dynamics_cache_forwardbackward!(prob, x_ref, u_ref)         # default implementation
            else
                g_dynamics_ref = prob.set_dynamics_cache!(prob, x_ref, u_ref)    # user-defined implementation
            end

            # the linearized match-point defect is relaxed by the virtual control ξ_dyn, which is
            # penalized in the merit function: this avoids artificial infeasibility and makes the
            # reference feasible for its own subproblem, so that L(z̄) = J(z̄)
            Δz = vcat(prob.model[:x] - x_ref..., prob.model[:u] - u_ref...)
            @constraint(prob.model, constraint_dynamics,
                g_dynamics_ref + prob.lincache.∇g_dyn * Δz == prob.model[:ξ_dyn][:,1]
            )
        end
    end

    # define stacked flattened variables difference
    if prob.ng > 0 || prob.nh > 0
        Δz = flattened_delta(prob, x_ref, u_ref)
    end

    # set nonconvex equality constraints
    if prob.ng > 0
        set_g_noncvx_cache!(prob.lincache, prob.∇g_noncvx, x_ref, u_ref)
        g_ref = prob.g_noncvx(prob.lincache, x_ref, u_ref)
        @constraint(prob.model, constraint_g_noncvx[i in 1:prob.ng],
            g_ref[i] + prob.lincache.∇g[i,:]' * Δz == prob.model[:ξ][i]
        )
    else
        g_ref = nothing
    end

    # set nonconvex inequality constraints
    if prob.nh > 0
        set_h_noncvx_cache!(prob.lincache, prob.∇h_noncvx, x_ref, u_ref)
        # The model uses the raw h(z̄): h(z̄) + ∇h Δz <= ζ with ζ >= 0, so that
        # ζ = max(0, h(z̄) + ∇h Δz) is the convex model of h⁺. Clipping h(z̄) here
        # would turn inactive constraints into one-sided barriers. The returned
        # h_ref is clipped, as callers only use it in the merit function (h⁺).
        h_raw = prob.h_noncvx(prob.lincache, x_ref, u_ref)
        @constraint(prob.model, constraint_h_noncvx[i in 1:prob.nh],
            h_raw[i] + prob.lincache.∇h[i,:]' * Δz <= prob.model[:ζ][i]
        )
        h_ref = max.(h_raw, 0)
    else
        h_ref = nothing
    end
    return g_dynamics_ref, g_ref, h_ref
end

"""Whether `set_linearized_constraints!` must also compute the nonlinearity index"""
nonlinearity_index_requested(::OptimalControlProblem) = false
nonlinearity_index_requested(prob::ContinuousProblem) = prob.compute_nonlinearity_index


"""
    set_nonlinearity_index_flag!(prob, flag::Bool)

Set whether `set_linearized_constraints!` also runs the second-order (STT) pass. Every `solve!`
sets it on entry (`true` only for `SCvx`/`SCvxStar` with a state-dependent trust region), so it
never leaks into a later solve with another algorithm. Only `ContinuousProblem` has the flag;
for the other problem types `false` is a no-op and `true` is an error.
"""
function set_nonlinearity_index_flag!(prob::ContinuousProblem, flag::Bool)
    prob.compute_nonlinearity_index = flag
    return
end

function set_nonlinearity_index_flag!(prob::OptimalControlProblem, flag::Bool)
    flag && throw(ArgumentError("the nonlinearity index is only supported for ContinuousProblem, not $(typeof(prob))"))
    return
end


"""Mark the nonlinearity index in `prob.lincache` as stale (fill it with `NaN`)"""
function invalidate_nonlinearity_index!(prob::ContinuousProblem)
    @assert prob.shooting_method == :multiple "The nonlinearity index supports multiple shooting only"
    nν, nseg = prob.nx + prob.nu, prob.N - 1
    lincache = prob.lincache
    if isnothing(lincache.ν) || size(lincache.ν) != (nν, nseg)
        lincache.ν = fill(NaN, nν, nseg)
    else
        fill!(lincache.ν, NaN)
    end
    return lincache.ν
end


"""
    set_nonlinearity_index!(prob::ContinuousProblem, x_ref, u_ref)

Fill `prob.lincache.ν` (`(nx+nu) × (N-1)`) with the nonlinearity index of each decision variable
`z = [x_k; u_k]` of each segment `k` (see `nonlinearity_index`), from one extra propagation of
the second-order (STT) variational equations about `(x_ref, u_ref)` (see `get_trajectory_stt`).
The first-order linearization in `prob.lincache` is not touched.

`set_linearized_constraints!` calls this when `prob.compute_nonlinearity_index` is set (by
`solve!` with a state-dependent trust region). A user-supplied `set_linearized_constraints!`
override must call it itself; otherwise `ν` stays `NaN` and the solve errors. Supports
`ContinuousProblem` with `shooting_method = :multiple` only. Returns `prob.lincache.ν`.
"""
function set_nonlinearity_index!(prob::ContinuousProblem, x_ref::Union{Matrix,Adjoint}, u_ref::Union{Matrix,Adjoint})
    @assert prob.shooting_method == :multiple "The nonlinearity index supports multiple shooting only"
    ν = invalidate_nonlinearity_index!(prob)
    sols = get_trajectory_stt(prob, x_ref, u_ref)
    for (k, sol) in enumerate(ensemble_trajectories(sols))
        if !SciMLBase.successful_retcode(sol)
            error("STT propagation of segment $k failed (retcode $(sol.retcode)); " *
                  "cannot compute the nonlinearity index")
        end
        _, Φ, Ψ = unpack_continuous_stt_state(sol.u[end], prob.nx, prob.nu)
        ν[:, k] = nonlinearity_index(Φ, Ψ)
    end
    return ν
end
