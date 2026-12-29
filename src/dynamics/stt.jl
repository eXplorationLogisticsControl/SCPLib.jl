"""Second-order state-transition tensor (STT) variational equations"""


"""
    stt_state_length(nx, nu)

Length of the STT augmented state `[x; vec(Φ); vec(Ψ)]`, with `n = nx + nu`:
`nx + nx*n + nx*n^2`.
"""
stt_state_length(nx::Int, nu::Int) = (n = nx + nu; nx + nx * n + nx * n^2)


"""
    init_continuous_stt_state(x0, nx, nu)

Initial STT augmented state `[x0; vec(Φ0); vec(Ψ0)]` with `Φ0 = [I 0]` (`nx × n`) and
`Ψ0 = 0` (`nx × n × n`), where `n = nx + nu`.
"""
function init_continuous_stt_state(x0::AbstractVector, nx::Int, nu::Int)
    @assert length(x0) == nx "Length of x0 must be nx"
    n = nx + nu
    T = float(eltype(x0))
    Φ0 = [Matrix{T}(I, nx, nx) zeros(T, nx, nu)]
    return [T.(x0); vec(Φ0); zeros(T, nx * n * n)]
end


"""
    unpack_continuous_stt_state(y, nx, nu) -> (x, Φ, Ψ)

Split an STT augmented state into the state `x` (length `nx`), the first-order sensitivity
`Φ[i,j] = ∂x_i/∂z_j` (`nx × n`) and the second-order sensitivity `Ψ[i,j,l] = ∂²x_i/∂z_j∂z_l`
(`nx × n × n`), where `z = [x0; u]` and `n = nx + nu`. Returns copies.
`Φ[:, 1:nx]` and `Φ[:, nx+1:end]` are the usual `Φ_A` and `Φ_B`.
"""
function unpack_continuous_stt_state(y::AbstractVector, nx::Int, nu::Int)
    n = nx + nu
    @assert length(y) == stt_state_length(nx, nu) "Length of y does not match nx and nu"
    x = y[1:nx]
    Φ = reshape(y[nx+1:nx+nx*n], nx, n)
    Ψ = reshape(y[nx+nx*n+1:end], nx, n, n)
    return x, Φ, Ψ
end


"""
    get_continuous_stt_eom(eom, nx, nu; inplace = nothing)

Get the STT variational equations as an in-place function `eom_stt!(dy, y, p, t)`, where
`p = (; params, u)` and `y = [x; vec(Φ); vec(Ψ)]` (see `init_continuous_stt_state`).
`eom` is either in-place, `eom!(dx, x, p, t)`, or out-of-place, `eom(x, p, t)`; it must accept
ForwardDiff dual numbers (nested) in `x` and `p.u`. The form is detected from the number of
positional arguments (`SciMLBase.isinplace(eom, 4)`) unless `inplace` is given; pass it for an
out-of-place `eom` that also has a 4-argument method (e.g. an optional positional argument).

With `y_aug = [x; u]`, `u' = 0`, `F(y_aug) = f(x, u)`, `F_y = [f_x f_u]` and `Φ_y = [Φ; 0 I]`:

    Φ'        = F_y Φ_y
    Ψ'[i,a,b] = Σ_α f_x[i,α] Ψ[α,a,b] + Σ_{α,β} F_yy[i,α,β] Φ_y[α,a] Φ_y[β,b]

`f`, `F_y` and `F_yy` are obtained from one nested ForwardDiff pass (Jacobian of the Jacobian).
Integrating from `init_continuous_stt_state(x0, nx, nu)` over a segment with constant `u` gives
the sensitivities of the segment end state with respect to `z = [x0; u]`.

The augmented state has `stt_state_length(nx, nu)` entries.
"""
function get_continuous_stt_eom(eom, nx::Int, nu::Int; inplace::Union{Bool,Nothing} = nothing)
    n = nx + nu
    _inplace = isnothing(inplace) ? SciMLBase.isinplace(eom, 4) : inplace

    # dynamics as a function of y_aug = [x; u]; the output eltype follows y_aug (nested duals)
    _f = function (y_aug, params, t)
        x = y_aug[1:nx]
        p = dynamics_input(params, y_aug[nx+1:n])
        if _inplace
            dx = zeros(eltype(y_aug), nx)
            eom(dx, x, p, t)
            return dx
        else
            return eom(x, p, t)
        end
    end

    # no buffers are captured, so this is safe with threaded ensembles
    eom_stt! = function (dy, y, p, t)
        params = p.params
        T = promote_type(eltype(y), eltype(p.u))
        y_aug = Vector{T}(undef, n)
        y_aug[1:nx] .= view(y, 1:nx)
        y_aug[nx+1:n] .= p.u

        # inner pass returns [f; vec(F_y)], so the outer Jacobian gives f, F_y and F_yy at once
        f = z -> _f(z, params, t)
        # (local names inside closures must not coincide with this function's locals, or Julia
        # captures and overwrites them)
        f_and_jac = function (z)
            inner = DiffResults.JacobianResult(zeros(eltype(z), nx), z)
            ForwardDiff.jacobian!(inner, f, z)
            return [DiffResults.value(inner); vec(DiffResults.jacobian(inner))]
        end
        res = DiffResults.JacobianResult(zeros(T, nx + nx * n), y_aug)
        ForwardDiff.jacobian!(res, f_and_jac, y_aug)
        val = DiffResults.value(res)
        F_y = reshape(view(val, nx+1:nx+nx*n), nx, n)                                  # nx × n
        F_yy = reshape(view(DiffResults.jacobian(res), nx+1:nx+nx*n, :), nx, n, n)     # [i, α, β]

        Φ = reshape(view(y, nx+1:nx+nx*n), nx, n)
        Ψ = reshape(view(y, nx+nx*n+1:nx+nx*n+nx*n^2), nx, n, n)
        Φ_y = [Φ; zeros(T, nu, nx) Matrix{T}(I, nu, nu)]                               # n × n

        dΦ = F_y * Φ_y
        dΨ = reshape(view(F_y, :, 1:nx) * reshape(Ψ, nx, n * n), nx, n, n)             # u-rows of Ψ_y are zero
        for i in 1:nx
            @views dΨ[i, :, :] .+= Φ_y' * F_yy[i, :, :] * Φ_y
        end

        dy[1:nx] .= view(val, 1:nx)
        dy[nx+1:nx+nx*n] .= vec(dΦ)
        dy[nx+nx*n+1:nx+nx*n+nx*n^2] .= vec(dΨ)
        return
    end
    return eom_stt!
end


"""
    nonlinearity_index(Φ, Ψ) -> Vector{Float64}

Nonlinearity index of each decision variable `z_j` of one segment (Bernardini, Baresi &
Armellin 2024, Eq. (28)), from the first-order sensitivity `Φ` (`nx × n`) and the second-order
sensitivity `Ψ` (`nx × n × n`) of the segment end state:

    ν[j] = Σ_i Σ_l |Ψ[i,j,l]|  /  Σ_i |Φ[i,j]|

A variable with zero first-order sensitivity gets `ν = 0` if its curvature is also zero (it does
not enter the segment) and `ν = Inf` otherwise. The result is therefore in `[0, Inf]` and never
`NaN` (`NaN` marks a stale cache entry). Throws if `Φ` or `Ψ` has a non-finite entry.
"""
function nonlinearity_index(Φ::AbstractMatrix, Ψ::AbstractArray{<:Any,3})
    nx, n = size(Φ)
    @assert size(Ψ) == (nx, n, n) "Ψ must be nx × n × n with (nx, n) = size(Φ)"
    if !(all(isfinite, Φ) && all(isfinite, Ψ))
        throw(ArgumentError("nonlinearity_index: Φ or Ψ has a non-finite entry"))
    end
    ν = zeros(n)
    for j in 1:n
        num = 0.0
        for l in 1:n, i in 1:nx
            num += abs(Ψ[i, j, l])
        end
        den = 0.0
        for i in 1:nx
            den += abs(Φ[i, j])
        end
        if den == 0
            ν[j] = num == 0 ? 0.0 : Inf
        else
            ν[j] = num / den
        end
    end
    return ν
end
