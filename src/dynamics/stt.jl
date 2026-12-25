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
    Φ0 = [Matrix{Float64}(I, nx, nx) zeros(nx, nu)]
    return [x0; vec(Φ0); zeros(nx * n * n)]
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
    get_continuous_stt_eom(eom, nx, nu)

Get the STT variational equations as an in-place function `eom_stt!(dy, y, p, t)`, where
`p = (; params, u)` and `y = [x; vec(Φ); vec(Ψ)]` (see `init_continuous_stt_state`).
`eom` is either in-place, `eom!(dx, x, p, t)`, or out-of-place, `eom(x, p, t)`; it must accept
ForwardDiff dual numbers (nested) in `x` and `p.u`.

With `y_aug = [x; u]`, `u' = 0`, `F(y_aug) = f(x, u)`, `F_y = [f_x f_u]` and `Φ_y = [Φ; 0 I]`:

    Φ'        = F_y Φ_y
    Ψ'[i,a,b] = Σ_α f_x[i,α] Ψ[α,a,b] + Σ_{α,β} F_yy[i,α,β] Φ_y[α,a] Φ_y[β,b]

`F_y` and `F_yy` are obtained with ForwardDiff (Jacobian of the Jacobian). Integrating from
`init_continuous_stt_state(x0, nx, nu)` over a segment with constant `u` gives the
sensitivities of the segment end state with respect to `z = [x0; u]`.

The augmented state has `stt_state_length(nx, nu)` entries.
"""
function get_continuous_stt_eom(eom::Function, nx::Int, nu::Int)
    n = nx + nu
    inplace = SciMLBase.isinplace(eom, 4)

    # dynamics as a function of y_aug = [x; u]; the output eltype follows y_aug (nested duals)
    _f = function (y_aug, params, t)
        x = y_aug[1:nx]
        p = dynamics_input(params, y_aug[nx+1:n])
        if inplace
            dx = similar(y_aug, nx)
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

        f = z -> _f(z, params, t)
        jac = z -> ForwardDiff.jacobian(f, z)
        F_y = jac(y_aug)                                                    # nx × n
        F_yy = reshape(ForwardDiff.jacobian(z -> vec(jac(z)), y_aug), nx, n, n)   # [i, α, β]

        Φ = reshape(view(y, nx+1:nx+nx*n), nx, n)
        Ψ = reshape(view(y, nx+nx*n+1:nx+nx*n+nx*n^2), nx, n, n)
        Φ_y = [Φ; zeros(T, nu, nx) Matrix{T}(I, nu, nu)]                   # n × n

        dΦ = F_y * Φ_y
        dΨ = reshape(F_y[:, 1:nx] * reshape(Ψ, nx, n * n), nx, n, n)       # u-rows of Ψ_y are zero
        for i in 1:nx
            dΨ[i, :, :] .+= Φ_y' * F_yy[i, :, :] * Φ_y
        end

        dy[1:nx] .= f(y_aug)
        dy[nx+1:nx+nx*n] .= vec(dΦ)
        dy[nx+nx*n+1:nx+nx*n+nx*n^2] .= vec(dΨ)
        return
    end
    return eom_stt!
end
