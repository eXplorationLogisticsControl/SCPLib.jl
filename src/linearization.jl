"""Handling continuous dynamics"""


"""Cache for linearized Jacobians"""
mutable struct MultipleShootingCache <: AbstractLinearizationCache
    Φ_A::Array{Float64, 3}
    Φ_B::Array{Float64, 3}
    Φ_c::Array{Float64, 2}

    ∇g::Array{Float64, 2}
    ∇h::Array{Float64, 2}

    function MultipleShootingCache(nx::Int, nu::Int, N::Int, Nu::Int, ng::Int, nh::Int, n_u_flat::Int = nu * Nu)
        return new(
            zeros(nx, nx, N-1),
            zeros(nx, nu, N-1),
            zeros(nx, N-1),
            zeros(ng, nx*N + n_u_flat),
            zeros(nh, nx*N + n_u_flat),
        )
    end
end


"""Set cache for continuous dynamics from array of ODESolutions"""
function set_continuous_dynamics_cache!(lincache::MultipleShootingCache, x_ref, u_ref, sols::Union{Vector{ODESolution},SciMLBase.EnsembleSolution})
    nx, N = size(x_ref)
    nu, _ = size(u_ref)
    for (k,sol) in enumerate(ensemble_trajectories(sols))
        xf_aug = sol.u[end]
        lincache.Φ_A[:,:,k] = reshape(xf_aug[nx+1:nx*(nx+1)], (nx,nx))
        lincache.Φ_B[:,:,k] = reshape(xf_aug[nx*(nx+1)+1:nx*(nx+1)+nx*nu], (nx,nu))
        lincache.Φ_c[:,k]   = xf_aug[1:nx] - lincache.Φ_A[:,:,k] * x_ref[:,k] - lincache.Φ_B[:,:,k] * u_ref[:,k]
    end
end


"""Set cache for impulsive dynamics from array of ODESolutions"""
function set_impulsive_dynamics_cache!(lincache::MultipleShootingCache, x_ref, u_ref, sols::Union{Vector{ODESolution},SciMLBase.EnsembleSolution}, dfdu::Function)
    nx, N = size(x_ref)
    for (k,sol) in enumerate(ensemble_trajectories(sols))
        xf_aug = sol.u[end]
        lincache.Φ_A[:,:,k] = reshape(xf_aug[nx+1:nx*(nx+1)], (nx,nx))
        lincache.Φ_B[:,:,k] = lincache.Φ_A[:,:,k] * dfdu(x_ref[:,k], u_ref[:,k], sol.t[1])
        lincache.Φ_c[:,k]   = xf_aug[1:nx] - lincache.Φ_A[:,:,k] * x_ref[:,k] - lincache.Φ_B[:,:,k] * u_ref[:,k]
    end
end


"""
Set the mixed-control cache.

`sols` integrate `Φ_A` and the continuous `Φ_B` only, after the impulsive jump.
The impulsive block of `Φ_B` is `Φ_A * dfdu` and is not part of the augmented state.
Segment `k` reads the stacked column `u_ref[:, k]` (`k = 1:N-1` only).
"""
function set_mixed_dynamics_cache!(lincache::MultipleShootingCache, x_ref, u_ref, sols, prob)
    nx = prob.nx
    nuc = prob.nuc
    for (k, sol) in enumerate(ensemble_trajectories(sols))
        xf_aug = sol.u[end]
        Φ_A = reshape(xf_aug[nx+1:nx*(nx+1)], nx, nx)
        Φ_Bc = reshape(xf_aug[nx*(nx+1)+1:nx*(nx+1)+nx*nuc], nx, nuc)
        u_i = u_ref[nuc+1:end, k]
        Φ_Bi = Φ_A * prob.dfdu(x_ref[:, k], u_i, sol.t[1])
        lincache.Φ_A[:, :, k] = Φ_A
        lincache.Φ_B[:, :, k] = [Φ_Bc Φ_Bi]
        lincache.Φ_c[:, k] = xf_aug[1:nx] - Φ_A * x_ref[:, k] - lincache.Φ_B[:, :, k] * u_ref[:, k]
    end
    return
end


"""Evaluate a non-convex constraint gradient callback."""
function evaluate_noncvx_gradient(∇noncvx::Function, lincache::AbstractLinearizationCache, x_ref, u_ref)
    if applicable(∇noncvx, lincache, x_ref, u_ref)
        return ∇noncvx(lincache, x_ref, u_ref)
    end
    return ∇noncvx(x_ref, u_ref)
end


"""Set cache for continuous dynamics from array of tuples containing augmented state, Φ_A, and Φ_B for each stage"""
function set_continuous_dynamics_cache!(lincache::MultipleShootingCache, x_ref, u_ref, stms::Vector{Tuple})
    nx, N = size(x_ref)
    for (k,(_xf_aug, _Φ_A, _Φ_B)) in enumerate(stms)
        lincache.Φ_A[:,:,k] = _Φ_A
        lincache.Φ_B[:,:,k] = _Φ_B
        lincache.Φ_c[:,k]   = _xf_aug[1:nx] - lincache.Φ_A[:,:,k] * x_ref[:,k] - lincache.Φ_B[:,:,k] * u_ref[:,k]
    end
end


"""Set cache for impulsive dynamics from array of tuples containing augmented state, Φ_A, and Φ_B for each stage"""
function set_impulsive_dynamics_cache!(lincache::MultipleShootingCache, x_ref, u_ref, stms::Vector{Tuple}, dfdu::Function)
    nx, N = size(x_ref)
    for (k,(_xf_aug, _Φ_A)) in enumerate(stms)
        lincache.Φ_A[:,:,k] = _Φ_A
        lincache.Φ_B[:,:,k] = lincache.Φ_A[:,:,k] * dfdu(x_ref[:,k], u_ref[:,k], sol.t[1])
        lincache.Φ_c[:,k]   = _xf_aug[1:nx] - lincache.Φ_A[:,:,k] * x_ref[:,k] - lincache.Φ_B[:,:,k] * u_ref[:,k]
    end
end


"""Set cache for non-convex equality constraints"""
function set_g_noncvx_cache!(lincache::MultipleShootingCache, ∇g_noncvx::Function, x_ref, u_ref)
    lincache.∇g[:,:] = evaluate_noncvx_gradient(∇g_noncvx, lincache, x_ref, u_ref)
    return
end


"""Set cache for non-convex inequality constraints"""
function set_h_noncvx_cache!(lincache::MultipleShootingCache, ∇h_noncvx::Function, x_ref, u_ref)
    lincache.∇h[:,:] = evaluate_noncvx_gradient(∇h_noncvx, lincache, x_ref, u_ref)
    return
end


mutable struct ForwardBackwardCache <: AbstractLinearizationCache
    ∇g_dyn::Array{Float64, 2}
    ∇g::Array{Float64, 2}
    ∇h::Array{Float64, 2}

    function ForwardBackwardCache(nx::Int, nu::Int, N::Int, Nu::Int, ng::Int, nh::Int)
        return new(
            zeros(nx, nx*2 + nu*Nu),
            zeros(ng, nx*2 + nu*Nu),
            zeros(nh, nx*2 + nu*Nu),
        )
    end
end


"""Set cache for continuous dynamics"""
function set_continuous_dynamics_cache!(lincache::ForwardBackwardCache, x_ref, u_ref, sols::Vector{ODESolution})
    nx, _ = size(x_ref)
    nu, Nu = size(u_ref)
    Nu_fwd = div(Nu+1, 2)

    Φ_A_list = [reshape(sols[k].u[end][nx+1:nx*(nx+1)], (nx,nx)) for k in 1:Nu]
    Φ_B_list = [reshape(sols[k].u[end][nx*(nx+1)+1:nx*(nx+1)+nx*nu], (nx,nu)) for k in 1:Nu]

    lincache.∇g_dyn[1:nx,1:nx] = -prod(reverse(Φ_A_list[1:Nu_fwd]))
    lincache.∇g_dyn[1:nx,nx+1:2nx] = prod(Φ_A_list[Nu_fwd+1:end])

    for k in 1:Nu_fwd
        if k < Nu_fwd 
            lincache.∇g_dyn[1:nx,2nx+1+nu*(k-1):2nx+k*nu] = -prod(reverse(Φ_A_list[k+1:Nu_fwd])) * Φ_B_list[k]
        else
            lincache.∇g_dyn[1:nx,2nx+1+nu*(k-1):2nx+k*nu] = -Φ_B_list[k]
        end
    end

    for k in Nu_fwd+1:Nu
        if k > Nu_fwd+1
            lincache.∇g_dyn[1:nx,2nx+1+nu*(k-1):2nx+k*nu] = prod(Φ_A_list[Nu_fwd+1:k-1]) * Φ_B_list[k]
        else
            lincache.∇g_dyn[1:nx,2nx+1+nu*(k-1):2nx+k*nu] = Φ_B_list[k]
        end
    end
    return Φ_A_list, Φ_B_list
end


"""Set cache for non-convex equality constraints"""
function set_g_noncvx_cache!(lincache::ForwardBackwardCache, ∇g_noncvx::Function, x_ref, u_ref)
    lincache.∇g[:,:] = evaluate_noncvx_gradient(∇g_noncvx, lincache, x_ref, u_ref)
    return
end


"""Set cache for non-convex inequality constraints"""
function set_h_noncvx_cache!(lincache::ForwardBackwardCache, ∇h_noncvx::Function, x_ref, u_ref)
    lincache.∇h[:,:] = evaluate_noncvx_gradient(∇h_noncvx, lincache, x_ref, u_ref)
    return
end