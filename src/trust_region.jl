"""Functions & structs for trust-region handling"""

"""
Trust-region struct.

- `Δ`: radii, one per variable and node (`NaN` marks an unused slot, e.g. a masked control row).
- `Δ_type`: `:Uniform`, `:NodeDependent`, `:Independent`, or `:StateDependent`.
- `δ_s`, `shape`: used only when `Δ_type == :StateDependent` (Bernardini et al. 2024). The
  radii are then `Δ = clamp.(δ_s .* shape, Δ_bounds...)`: `δ_s` is the scalar that the ratio test
  shrinks or expands (shared by the state and control trust regions) and `shape` is the bounded
  inverse nonlinearity index, refreshed on every relinearization (`set_trust_region_shape!`).
  Otherwise `δ_s = NaN` and `shape` is all ones.
"""
mutable struct TrustRegions
    Δ::Matrix{Float64}
    Δ_type::Symbol
    δ_s::Float64
    shape::Matrix{Float64}
end


"""Trust-region struct with radii `Δ` (not state-dependent)"""
TrustRegions(Δ::Matrix{Float64}, Δ_type::Symbol) = TrustRegions(Δ, Δ_type, NaN, ones(size(Δ)))


is_state_dependent(tr::TrustRegions) = tr.Δ_type == :StateDependent


"""Whether `algo` uses the state-dependent trust region"""
state_dependent_trust_region(algo::SCPAlgorithm) = hasproperty(algo, :tr) && is_state_dependent(algo.tr)


function Base.show(io::IO, tr::TrustRegions)
    println(io, "Trust-region struct")
    @printf("   Trust-region type   : %s\n", tr.Δ_type)
    if is_state_dependent(tr)
        @printf("   Nonlinearity δ_s    : %1.2e\n", tr.δ_s)
    else
        @printf("   Trust-region size Δ : %1.2e\n", tr.Δ[1,1])
    end
end


"""Print the trust-region mode and size of `algo` (used by the algorithms' `show`)"""
function print_trust_region_settings(algo::SCPAlgorithm)
    if state_dependent_trust_region(algo)
        @printf("   Trust-region type                                  : state-dependent\n")
        @printf("   Trust-region nonlinearity scale δ_s                : %1.2e\n", algo.tr.δ_s)
        @printf("   δ_s bounds (δ_min, δ_max)                          : %1.2e, %1.2e\n", algo.δ_bounds[1], algo.δ_bounds[2])
        @printf("   Shape bounds (r_min, r_max)                        : %1.2e, %1.2e\n", algo.tr_shape_bounds[1], algo.tr_shape_bounds[2])
    else
        @printf("   Trust-region size Δ                                : %1.2e\n", algo.tr.Δ[1,1])
    end
end


"""
    prepare_trust_region_mode!(algo, prob; verbosity = 1)

Called on entry to `solve!` of `SCvx` / `SCvxStar`. Sets `prob`'s nonlinearity-index flag
(`set_nonlinearity_index_flag!`): `true` in state-dependent mode, `false` otherwise. In
state-dependent mode, checks that `prob` is a `ContinuousProblem` with multiple shooting and warns
(when `verbosity > 0`) that the controls are unbounded if `nu > 0` without a control trust region.
The flag is cleared before the checks, so a failed check never leaves it set.
"""
function prepare_trust_region_mode!(algo::SCPAlgorithm, prob::OptimalControlProblem; verbosity::Int = 1)
    set_nonlinearity_index_flag!(prob, false)
    state_dependent_trust_region(algo) || return
    if !(prob isa ContinuousProblem) || prob.shooting_method != :multiple
        shooting = hasproperty(prob, :shooting_method) ? " with shooting_method = :$(prob.shooting_method)" : ""
        throw(ArgumentError("trust_region_type = :state_dependent supports ContinuousProblem with " *
                            "shooting_method = :multiple only, got $(nameof(typeof(prob)))$shooting"))
    end
    if prob.nu > 0 && !algo.use_trustregion_control && verbosity > 0
        @warn("State-dependent trust region without a control trust region: u (and a time-dilation " *
              "control σ) are unbounded; set `use_trustregion_control = true` (and `tr_u_rows` to " *
              "select the rows, e.g. σ only)")
    end
    set_nonlinearity_index_flag!(prob, true)
    return
end


"""Trust-region size shown in the iteration log: `δ_s` in state-dependent mode, else `Δ[1,1]`"""
trust_region_display_size(algo::SCPAlgorithm) =
    state_dependent_trust_region(algo) ? algo.tr.δ_s : algo.tr.Δ[1,1]


"""Iteration-log header of `SCvx` / `SCvxStar` (the trust-region column is `δ_s` in state-dependent mode)"""
function iteration_header(algo::SCPAlgorithm)
    trcol = state_dependent_trust_region(algo) ? "    δ_s    " : "    r_i    "
    return "\nIter |     J0     |    ΔJ_i    |    ΔL_i    |     χ_i    |    ρ_i    |$trcol|     w     |  acpt. |"
end


"""Initialize trust-region struct from a single scalar"""
function TrustRegions(nx::Int, N::Int, Δ0::Float64)
    return TrustRegions(Δ0 * ones(nx, N), :Uniform)
end


"""Initialize trust-region struct from a vector of length `nx`"""
function TrustRegions(nx::Int, N::Int, Δ0s::Vector{Float64})
    @assert length(Δ0s) == nx "Length of Δ0s must match number of states"
    return TrustRegions(repeat(Δ0s, 1, N), :NodeDependent)
end


"""Initialize trust-region struct from a matrix of size `(nx, N)`"""
function TrustRegions(nx::Int, N::Int, Δ0s::Matrix{Float64})
    @assert size(Δ0s) == (nx, N) "Size of Δ0s must match number of states and number of nodes"
    return TrustRegions(copy(Δ0s), :Independent)     # copy: unused slots are later set to NaN in place
end


"""
    state_dependent_trust_regions(n, N, δ_s0, Δ_bounds)

State-dependent trust region for `n` variables at `N` nodes, with initial `δ_s = δ_s0` and a
unit shape (the shape is set from the nonlinearity index at the first relinearization).
"""
function state_dependent_trust_regions(n::Int, N::Int, δ_s0::Float64, Δ_bounds::Tuple{Real,Real})
    tr = TrustRegions(zeros(n, N), :StateDependent, δ_s0, ones(n, N))
    refresh_trust_radii!(tr, Δ_bounds)
    return tr
end


"""
Recompute the radii of a state-dependent trust region, `Δ = clamp.(δ_s .* shape, Δ_bounds...)`.
Allocates a new matrix (`solution.info[:Δ]` stores the matrix by reference). `NaN` shape entries
(unused slots) give `NaN` radii.
"""
function refresh_trust_radii!(tr::TrustRegions, Δ_bounds::Tuple{Real,Real})
    tr.Δ = clamp.(tr.δ_s .* tr.shape, Δ_bounds[1], Δ_bounds[2])
    return tr.Δ
end


"""Set the shared `δ_s` of the state (and, if used, control) trust region and refresh the radii"""
function set_trust_region_scale!(algo::SCPAlgorithm, δ_s::Real)
    algo.tr.δ_s = δ_s
    refresh_trust_radii!(algo.tr, algo.Δ_bounds)
    if uses_control_trust_region(algo)
        algo.tr_u.δ_s = δ_s
        refresh_trust_radii!(algo.tr_u, algo.Δ_bounds)
    end
    return
end


"""
    effective_scale_bounds(algo) -> (δ_lo, δ_hi)

Range of the state-dependent scale `δ_s` in which it can still move a radius, for the current
shape: `δ_lo = max(δ_min, min_j Δ_min/shape_j)` (below it every used radius is at `Δ_min`) and
`δ_hi = min(δ_max, max_j Δ_max/shape_j)` (above it every used radius is at `Δ_max`), over the
used (non-`NaN`) entries of the state and control shapes. If every `δ_s ∈ δ_bounds` gives the same
radii, both are pinned to one value in `δ_bounds`.

`update_trust_region!` scales `δ_s` within this range, so a shrink or expand away from its end
always changes some radius when the shape spread `r_max/r_min` is at most `Δ_max/Δ_min` (true for
the defaults), and `trust_region_at_lower_bound` / `trust_region_at_ceiling` test its ends. `δ_s`
itself may lie outside the range (it is kept across shape changes); every radius is then saturated.
"""
function effective_scale_bounds(algo::SCPAlgorithm)
    Δ_min, Δ_max = algo.Δ_bounds
    q_lo, q_hi = Inf, -Inf
    shapes = uses_control_trust_region(algo) ? (algo.tr.shape, algo.tr_u.shape) : (algo.tr.shape,)
    for shape in shapes, v in shape
        isnan(v) && continue
        q_lo = min(q_lo, Δ_min / v)
        q_hi = max(q_hi, Δ_max / v)
    end
    δ_lo = max(algo.δ_bounds[1], q_lo)
    δ_hi = min(algo.δ_bounds[2], q_hi)
    if δ_lo > δ_hi
        # every δ_s in δ_bounds gives the same radii (all at Δ_min, or all at Δ_max)
        δ_lo = δ_hi = min(δ_lo, algo.δ_bounds[2])
    end
    return δ_lo, δ_hi
end


"""
Clamp the state-dependent scale `δ_s` into `algo.δ_bounds` and refresh the radii.

`δ_s` is not clamped into the narrower `effective_scale_bounds(algo)`: that range depends on the
shape, which changes on every relinearization, so clamping into it would lose the scale (e.g. a
near-linear reference, where every radius saturates at `Δ_max`, would pull `δ_s` down for good).
Outside that range all radii are saturated; `update_trust_region!` and the at-bound predicates
handle it.
"""
function clamp_trust_region_scale!(algo::SCPAlgorithm)
    set_trust_region_scale!(algo, clamp(algo.tr.δ_s, algo.δ_bounds[1], algo.δ_bounds[2]))
    return
end


"""Whether `algo` has an active control trust region"""
uses_control_trust_region(algo::SCPAlgorithm) =
    hasproperty(algo, :use_trustregion_control) && algo.use_trustregion_control && !isnothing(algo.tr_u)


"""Check that a pair of bounds satisfies `0 < lo ≤ hi < Inf`"""
function check_positive_bounds(name::AbstractString, bounds::Tuple{Real,Real})
    if !(0 < bounds[1] <= bounds[2] < Inf)
        throw(ArgumentError("$name must satisfy 0 < lower ≤ upper < Inf, got $bounds"))
    end
    return
end


"""
    build_trust_regions(nx, N, nu, Δ0, Δ0_u, use_trustregion_control, trust_region_type,
                        Δ_bounds, δ_bounds, tr_shape_bounds)

Validate the trust-region settings of `SCvx` / `SCvxStar` and build the state and control trust
regions. Returns `(tr, tr_u, Δ0_u, δ_bounds)` with the defaults resolved:

- `:uniform`: `Δ0` (default `0.05`) and `Δ0_u` (default `0.1`) as before.
- `:state_dependent`: `Δ0` is the initial `δ_s` (default `1.0`); it must be a scalar. `Δ0_u` is
  ignored (with a warning if given), since one `δ_s` is shared by `x` and `u`. `δ_bounds`
  defaults to `Δ_bounds`.

`tr_u` is built only when `use_trustregion_control` and `nu` is known; otherwise at the first
solve (`ensure_trust_region_control!`).
"""
function build_trust_regions(
    nx::Int, N::Int, nu::Union{Nothing,Int},
    Δ0, Δ0_u, use_trustregion_control::Bool, trust_region_type::Symbol,
    Δ_bounds::Tuple{Float64,Float64}, δ_bounds::Union{Nothing,Tuple{Float64,Float64}},
    tr_shape_bounds::Tuple{Float64,Float64},
    tr_u_rows::Union{Nothing,Vector{Int}} = nothing,
)
    if !(trust_region_type in (:uniform, :state_dependent))
        throw(ArgumentError("trust_region_type must be :uniform or :state_dependent, got :$trust_region_type"))
    end
    δ_bounds = isnothing(δ_bounds) ? Δ_bounds : δ_bounds
    if !isnothing(tr_u_rows)
        if !use_trustregion_control
            @warn "tr_u_rows is ignored without use_trustregion_control = true"
        elseif !isnothing(nu) && !all(r -> 1 <= r <= nu, tr_u_rows)
            throw(ArgumentError("tr_u_rows = $tr_u_rows must be within 1:$nu"))
        end
    end

    if trust_region_type == :state_dependent
        check_positive_bounds("Δ_bounds", Δ_bounds)
        check_positive_bounds("δ_bounds (default: Δ_bounds)", δ_bounds)
        check_positive_bounds("tr_shape_bounds", tr_shape_bounds)
        Δ0 = isnothing(Δ0) ? 1.0 : Δ0
        if !(Δ0 isa Float64)
            throw(ArgumentError("with trust_region_type = :state_dependent, Δ0 is the initial scalar δ_s; " *
                                "a $(typeof(Δ0)) Δ0 is not supported"))
        end
        if !(0 < Δ0 < Inf)
            throw(ArgumentError("with trust_region_type = :state_dependent, Δ0 (the initial δ_s) must be " *
                                "positive and finite, got $Δ0"))
        end
        if !isnothing(Δ0_u)
            @warn "Δ0_u is ignored with trust_region_type = :state_dependent (one δ_s is shared by x and u)"
        end
        Δ0_u = Δ0
        tr = state_dependent_trust_regions(nx, N, Δ0, Δ_bounds)
    else
        Δ0 = isnothing(Δ0) ? 0.05 : Δ0
        Δ0_u = isnothing(Δ0_u) ? 0.1 : Δ0_u
        tr = TrustRegions(nx, N, Δ0)
    end
    # if `nu` is not provided, the control trust-region is built at the first solve
    tr_u = use_trustregion_control && !isnothing(nu) ? control_trust_regions(tr, nu, N, Δ0_u, Δ_bounds) : nothing
    return tr, tr_u, Δ0_u, δ_bounds
end


"""Control trust region matching the mode of the state trust region `tr` (sharing its `δ_s`)"""
function control_trust_regions(tr::TrustRegions, nu::Int, N::Int, Δ0_u, Δ_bounds::Tuple{Real,Real})
    if is_state_dependent(tr)
        return state_dependent_trust_regions(nu, N, tr.δ_s, Δ_bounds)
    else
        return TrustRegions(nu, N, Δ0_u)
    end
end


"""
    control_rows_used(algo, nu) -> BitVector

Rows of `u` that the control trust region bounds: `algo.tr_u_rows`, or all rows if it is
`nothing` (or `algo` has no such setting). Throws if a row is out of `1:nu`.
"""
function control_rows_used(algo::SCPAlgorithm, nu::Int)
    rows = hasproperty(algo, :tr_u_rows) ? algo.tr_u_rows : nothing
    isnothing(rows) && return trues(nu)
    if !all(r -> 1 <= r <= nu, rows)
        throw(ArgumentError("tr_u_rows = $rows must be within 1:$nu"))
    end
    used = falses(nu)
    used[rows] .= true
    return used
end


"""
Mark the control rows not in `algo.tr_u_rows` as unused (`NaN` radius, no constraint). In
state-dependent mode the shape is masked too, so the radii stay `NaN` when refreshed.
In uniform mode a masked row stays `NaN` for the life of `algo`: changing `algo.tr_u_rows`
later does not unmask it.
"""
function mask_control_trust_region_rows!(algo::SCPAlgorithm)
    uses_control_trust_region(algo) || return
    unused = .!control_rows_used(algo, size(algo.tr_u.Δ, 1))
    any(unused) || return
    algo.tr_u.Δ[unused, :] .= NaN
    if is_state_dependent(algo.tr_u)
        algo.tr_u.shape[unused, :] .= NaN
    end
    return
end


"""
Shape entry for a nonlinearity index `ν ∈ [0, Inf]`: `clamp(1/ν, r_min, r_max)`, so `ν = 0`
(linear, or the variable does not enter the segment) gives `r_max` and `ν = Inf` (zero
first-order sensitivity with non-zero curvature) gives `r_min`, with a one-time warning.
Any other non-finite or negative value is an error.
"""
function trust_region_shape_entry(ν::Real, r_min::Real, r_max::Real)
    if isnan(ν) || ν < 0
        error("invalid nonlinearity index $ν (must be in [0, Inf])")
    elseif ν == Inf
        @warn("A variable has zero first-order sensitivity but non-zero curvature (ν = Inf); " *
              "its state-dependent radius is set to δ_s * r_min (tr_shape_bounds)", maxlog = 1)
        return float(r_min)
    end
    return clamp(1 / ν, r_min, r_max)
end


"""
    set_trust_region_shape!(algo, prob)

Set the state-dependent trust-region shape from the nonlinearity index `prob.lincache.ν`
(`set_nonlinearity_index!`), and refresh the radii (new matrices). No-op in the other modes.

- State `x`: column `k < N` from rows `1:nx` of `ν[:, k]`; node `N`, which has no outgoing
  segment, copies node `N-1`.
- Control `u` (if `use_trustregion_control`): column `k < N` from rows `nx+1:end`; rows not in
  `tr_u_rows` and column `N` (u has `N-1` columns) are `NaN` (unused).

`δ_s` itself is kept (within `δ_bounds`), so the scale carries over from one shape to the next.

Throws if `ν` is missing or stale (`NaN`): with a user `set_linearized_constraints!` override,
the override must call `set_nonlinearity_index!`.
"""
function set_trust_region_shape!(algo::SCPAlgorithm, prob::OptimalControlProblem)
    state_dependent_trust_region(algo) || return
    if !(prob isa ContinuousProblem && prob.shooting_method == :multiple)
        error("The state-dependent trust region supports ContinuousProblem with multiple shooting only")
    end
    ν = prob.lincache.ν
    if isnothing(ν) || any(isnan, ν)
        error("The nonlinearity index is missing or stale after relinearization; a custom " *
              "`set_linearized_constraints!` must call `set_nonlinearity_index!(prob, x_ref, u_ref)`")
    end
    nx, nu, N = prob.nx, prob.nu, prob.N
    @assert size(ν) == (nx + nu, N - 1) "Size of ν must be (nx+nu, N-1)"
    @assert size(algo.tr.Δ) == (nx, N) "Size of the state trust region must be (nx, N)"
    r_min, r_max = algo.tr_shape_bounds

    shape_x = Matrix{Float64}(undef, nx, N)
    for k in 1:N-1, i in 1:nx
        shape_x[i, k] = trust_region_shape_entry(ν[i, k], r_min, r_max)
    end
    shape_x[:, N] = shape_x[:, N-1]
    algo.tr.shape = shape_x
    refresh_trust_radii!(algo.tr, algo.Δ_bounds)

    ensure_trust_region_control!(algo, prob)      # so the shape below never misses a lazily built tr_u
    if uses_control_trust_region(algo)
        @assert size(algo.tr_u.Δ) == (nu, N) "Size of the control trust region must be (nu, N)"
        used = control_rows_used(algo, nu)
        shape_u = fill(NaN, nu, N)
        for k in 1:N-1, i in 1:nu
            used[i] || continue
            shape_u[i, k] = trust_region_shape_entry(ν[nx+i, k], r_min, r_max)
        end
        algo.tr_u.shape = shape_u
    end
    # refresh both trust regions with the new shapes (δ_s within δ_bounds, see clamp_trust_region_scale!)
    clamp_trust_region_scale!(algo)
    return
end


"""
Scale trust-region radii. `NaN` entries are copied through and are not used as radii.
Mixed problems mark the unused continuous column `N` this way.
"""
function scale_trust_radii(Δ::AbstractMatrix, factor::Real, bound::Real, shrink::Bool)
    out = similar(Δ)
    for i in eachindex(Δ)
        v = Δ[i]
        if isnan(v)
            out[i] = v
        elseif shrink
            out[i] = max(v / factor, bound)
        else
            out[i] = min(v * factor, bound)
        end
    end
    return out
end


"""Whether every non-`NaN` radius is at or below `Δ_min` (`NaN` radii are unused slots)"""
radii_at_lower_bound(Δ::AbstractMatrix, Δ_min::Real) = all(v -> isnan(v) || v <= Δ_min, Δ)


"""Whether every non-`NaN` radius is at or above `Δ_max` (`NaN` radii are unused slots)"""
radii_at_upper_bound(Δ::AbstractMatrix, Δ_max::Real) = all(v -> isnan(v) || v >= Δ_max, Δ)


"""
    update_trust_region!(algo::SCPAlgorithm, action::Symbol)

Apply a trust-region update `action ∈ (:shrink, :expand, :keep)` to `algo.tr` (and to
`algo.tr_u` when the control trust-region is used), clamped to `algo.Δ_bounds`.
`NaN` radii are left unchanged. In state-dependent mode, the shared scale `δ_s` is scaled
instead, within `effective_scale_bounds(algo)` (inside `algo.δ_bounds`), repeatedly until some
radius changes or `δ_s` reaches the end of that range, and the radii are recomputed from the shape.
A `δ_s` outside that range (all radii saturated) first moves to its near end, which gives the same
radii; a shrink below (expand above) the range changes nothing and returns `false`.
Returns `true` if a trust-region radius actually changed.
"""
function update_trust_region!(algo::SCPAlgorithm, action::Symbol)
    @assert action in (:shrink, :expand, :keep) "Invalid trust-region action: $action"
    action == :keep && return false

    if state_dependent_trust_region(algo)
        # scale the shared δ_s within its effective range (the shape is fixed until the next
        # relinearization). Only a change of a radius changes the subproblem, so keep scaling
        # until one changes or δ_s reaches the end of the range: re-solving an identical
        # subproblem would only repeat the same step classification
        # δ_s may lie outside the effective range (it is kept across shape changes, see
        # clamp_trust_region_scale!): there every radius is saturated, so a shrink starts from the
        # upper end (and an expand from the lower end) of the range, which gives the same radii
        δ_lo, δ_hi = effective_scale_bounds(algo)
        δ_s = algo.tr.δ_s
        if action == :shrink
            δ_s <= δ_lo && return false         # cannot shrink any radius
            δ_s = min(δ_s, δ_hi)
        else
            δ_s >= δ_hi && return false         # cannot expand any radius
            δ_s = max(δ_s, δ_lo)
        end
        Δ_old = algo.tr.Δ
        Δu_old = uses_control_trust_region(algo) ? algo.tr_u.Δ : nothing
        changed = false
        while !changed
            δ_new = action == :shrink ? max(δ_s / algo.alphas[1], δ_lo) : min(δ_s * algo.alphas[2], δ_hi)
            δ_new == δ_s && break       # end of the range (or a unit factor)
            δ_s = δ_new
            set_trust_region_scale!(algo, δ_s)
            changed = !isequal(algo.tr.Δ, Δ_old) || (!isnothing(Δu_old) && !isequal(algo.tr_u.Δ, Δu_old))
        end
        return changed
    end

    function _update(Δ)
        if action == :shrink
            return scale_trust_radii(Δ, algo.alphas[1], algo.Δ_bounds[1], true)
        else
            return scale_trust_radii(Δ, algo.alphas[2], algo.Δ_bounds[2], false)
        end
    end

    # `isequal` so that `NaN` slots (mixed problems) do not count as a change
    Δ_new = _update(algo.tr.Δ)
    changed = !isequal(Δ_new, algo.tr.Δ)
    algo.tr.Δ = Δ_new

    if algo.use_trustregion_control && !isnothing(algo.tr_u)
        Δu_new = _update(algo.tr_u.Δ)
        changed = changed || !isequal(Δu_new, algo.tr_u.Δ)
        algo.tr_u.Δ = Δu_new
    end
    return changed
end


"""
    update_trust_region!(algo::SCPAlgorithm, rho_i::Float64)

Update trust-region size Δ from the ratio `rho_i`: shrink if `rho_i < rhos[2]`, expand if
`rho_i >= rhos[3]`, keep otherwise. `NaN` radii are left unchanged.
Returns `true` if the trust-region size actually changed.
"""
function update_trust_region!(algo::SCPAlgorithm, rho_i::Float64)
    return update_trust_region!(algo, trust_region_action(algo, rho_i))
end


"""Trust-region action (`:shrink`, `:expand` or `:keep`) for a ratio `rho_i`"""
function trust_region_action(algo::SCPAlgorithm, rho_i::Real)
    if rho_i < algo.rhos[2]
        return :shrink
    elseif rho_i >= algo.rhos[3]
        return :expand
    else
        return :keep
    end
end


"""
    trust_region_at_lower_bound(algo::SCPAlgorithm)

True when every trust-region radius (state, and control if used) is already at its lower bound
`Δ_bounds[1]`, so a rejected step cannot shrink the subproblem any further.
`NaN` radii (unused slots) are ignored. In state-dependent mode, also true when `δ_s` is at or
below the lower end of `effective_scale_bounds(algo)` (`δ_bounds[1]`, or where every radius is at
`Δ_min`), or when that range is a single point (every `δ_s` gives the same radii).
"""
function trust_region_at_lower_bound(algo::SCPAlgorithm)
    # state-dependent: δ_s cannot shrink further, or shrinking it no longer moves any radius
    if state_dependent_trust_region(algo)
        # δ_s acts as if clamped into the effective range (outside it every radius is saturated)
        δ_lo, δ_hi = effective_scale_bounds(algo)
        min(algo.tr.δ_s, δ_hi) <= δ_lo && return true
    end
    at_bound = radii_at_lower_bound(algo.tr.Δ, algo.Δ_bounds[1])
    if algo.use_trustregion_control && !isnothing(algo.tr_u)
        at_bound = at_bound && radii_at_lower_bound(algo.tr_u.Δ, algo.Δ_bounds[1])
    end
    return at_bound
end


"""
    clamp_trust_region!(algo::SCPAlgorithm)

Clamp the trust-region radii into `algo.Δ_bounds` (e.g. an initial `Δ0` below `Δ_min`, where the
subproblem solution is below the solver accuracy and the trust-region tests are meaningless).
`NaN` radii (unused slots of mixed problems) stay `NaN`. In state-dependent mode, `δ_s` is
clamped into `algo.δ_bounds` and the radii are recomputed (and so clamped into `Δ_bounds`).
"""
function clamp_trust_region!(algo::SCPAlgorithm)
    if state_dependent_trust_region(algo)
        clamp_trust_region_scale!(algo)
        return
    end
    algo.tr.Δ = clamp.(algo.tr.Δ, algo.Δ_bounds[1], algo.Δ_bounds[2])
    if algo.use_trustregion_control && !isnothing(algo.tr_u)
        algo.tr_u.Δ = clamp.(algo.tr_u.Δ, algo.Δ_bounds[1], algo.Δ_bounds[2])
    end
    return
end


"""
    ensure_trust_region_control!(algo::SCPAlgorithm, prob::OptimalControlProblem)

If the control trust-region is requested (`use_trustregion_control = true`) but was not built
at construction (because `nu` was not passed), build it now from `prob.nu` and `algo.Δ0_u` (in
state-dependent mode, from the shared `δ_s` instead).
"""
function ensure_trust_region_control!(algo::SCPAlgorithm, prob::OptimalControlProblem)
    if hasproperty(algo, :use_trustregion_control) && algo.use_trustregion_control && isnothing(algo.tr_u)
        algo.tr_u = control_trust_regions(algo.tr, prob.nu, prob.N, algo.Δ0_u, algo.Δ_bounds)
    end
    return
end


"""
    trust_region_active(algo, x, u, x_ref, u_ref; rtol = 1e-3, atol = 1e-8)

Whether the convex subproblem solution `(x,u)` lies on the boundary of the trust-region
around `(x_ref,u_ref)`, i.e. some component satisfies `|x - x_ref| ≥ max((1 - rtol) Δ - atol, Δ/2)`
(`atol` accounts for the absolute accuracy of interior-point solutions at small Δ).
When the trust-region is inactive, the subproblem solution is the minimizer of the convex
model over the convex feasible set, so small model/merit changes indicate stationarity;
when it is active, they may only reflect a small trust-region.
"""
function trust_region_active(algo::SCPAlgorithm, x, u, x_ref, u_ref; rtol::Real = 1e-3, atol::Real = 1e-8)
    _threshold(Δ) = max.((1 - rtol) .* Δ .- atol, Δ ./ 2)
    nk = size(x, 2)
    if any(abs.(x - x_ref) .>= _threshold(algo.tr.Δ[:, 1:nk]))
        return true
    end
    if hasproperty(algo, :use_trustregion_control) && algo.use_trustregion_control && !isnothing(algo.tr_u)
        nku = size(u, 2)
        if any(abs.(u - u_ref) .>= _threshold(algo.tr_u.Δ[:, 1:nku]))
            return true
        end
    end
    return false
end


"""Duals of one trust-region constraint entry: a vector constraint, an array of scalar constraints, or a scalar constraint"""
_trust_region_duals(c::AbstractArray) = [dual(ci) for ci in c]
_trust_region_duals(c) = vcat(dual(c))


"""
Accumulate `Σ |ν_lb + ν_ub| ⋅ (Δ_max - Δ)` over a pair of trust-region constraint containers.
Entry `k` covers rows `1:nrows` of column `k` of `Δ`; entry `(k, i)` (mixed problems) covers
`Δ[i, k]`. `NaN` radii (unused slots) are skipped.
"""
function _trust_region_dual_bound(cons_lb, cons_ub, Δ::AbstractMatrix, Δ_max::Union{Real,AbstractMatrix})
    bound = 0.0
    for key in eachindex(cons_lb)       # `keys` is not supported by JuMP's SparseAxisArray (mixed problems)
        idx = Tuple(key)
        ν = abs.(_trust_region_duals(cons_lb[idx...])) .+ abs.(_trust_region_duals(cons_ub[idx...]))
        if length(idx) == 1
            radii = view(Δ, 1:length(ν), idx[1])
            ceilings = Δ_max isa Real ? Iterators.repeated(Δ_max) : view(Δ_max, 1:length(ν), idx[1])
        else
            radii = [Δ[idx[2], idx[1]]]
            ceilings = Δ_max isa Real ? Iterators.repeated(Δ_max) : [Δ_max[idx[2], idx[1]]]
        end
        for (νi, Δi, Δ_max_i) in zip(ν, radii, ceilings)
            isnan(Δi) && continue
            bound += νi * max(Δ_max_i - Δi, 0.0)
        end
    end
    return bound
end


"""
Largest radii `algo` may use for the trust region `tr`: the scalar `Δ_bounds[2]`, or in
state-dependent mode the per-entry `clamp.(δ_hi .* shape, Δ_bounds...)`, where `δ_hi` is the upper
end of `effective_scale_bounds(algo)` (the same radii as with `δ_bounds[2]`).
"""
function trust_region_ceiling(algo::SCPAlgorithm, tr::TrustRegions)
    if is_state_dependent(tr)
        δ_hi = effective_scale_bounds(algo)[2]
        return clamp.(δ_hi .* tr.shape, algo.Δ_bounds[1], algo.Δ_bounds[2])
    end
    return algo.Δ_bounds[2]
end


"""
    trust_region_dual_bound(algo, prob)

Upper bound on how much more the convex model could decrease if every trust-region radius were
raised to its ceiling (`Δ_bounds[2]`, or in state-dependent mode the radii at the largest
useful `δ_s`, per entry, see `trust_region_ceiling`), computed from the multipliers `ν` of the trust-region
constraints of the subproblem that was just solved:

    L*(current Δ) - L*(Δ_max)  ≤  Σ ν ⋅ (Δ_max - Δ)

The bound follows from convexity: the optimal value of a convex program is a convex function of
the right-hand sides of its constraints, and `-ν` is a subgradient of it. A bound below the
optimality tolerance means the trust-region does not limit the step (to that tolerance) at any
radius the algorithm may use, even when the step lies on its boundary.

Returns `nothing` when the solver did not return duals or the constraints are not found.
"""
function trust_region_dual_bound(algo::SCPAlgorithm, prob::OptimalControlProblem)
    model = prob.model
    has_duals(model) || return nothing
    haskey(model, :constraint_trust_region_x_lb) || return nothing
    bound = _trust_region_dual_bound(model[:constraint_trust_region_x_lb], model[:constraint_trust_region_x_ub],
                                     algo.tr.Δ, trust_region_ceiling(algo, algo.tr))
    if hasproperty(algo, :use_trustregion_control) && algo.use_trustregion_control && !isnothing(algo.tr_u)
        haskey(model, :constraint_trust_region_u_lb) || return nothing
        bound += _trust_region_dual_bound(model[:constraint_trust_region_u_lb], model[:constraint_trust_region_u_ub],
                                          algo.tr_u.Δ, trust_region_ceiling(algo, algo.tr_u))
    end
    return bound
end


"""
    trust_region_limiting(algo, prob, x, u, x_ref, u_ref; tol_dual = -1.0)

Whether the trust-region limits the subproblem step. The step must lie on the trust-region
boundary (`trust_region_active`), and, when `tol_dual > 0` and the solver returned duals, the
multipliers must also matter: `trust_region_dual_bound(algo, prob) > tol_dual`. A step on the
boundary whose multipliers are negligible (degenerate or weakly active trust-region) is then
treated like an unbounded step for the stationarity tests. `tol_dual ≤ 0` keeps the purely
geometric test.

Must be called before the model is modified, so that the duals of the last solve are available.
"""
function trust_region_limiting(algo::SCPAlgorithm, prob::OptimalControlProblem, x, u, x_ref, u_ref;
                               tol_dual::Real = -1.0)
    trust_region_active(algo, x, u, x_ref, u_ref) || return false
    tol_dual > 0 || return true
    bound = trust_region_dual_bound(algo, prob)
    isnothing(bound) && return true
    return bound > tol_dual
end


"""
    reference_convex_feasible(prob, x_ref, u_ref; atol = 1e-6)

Check whether `(x_ref, u_ref)` satisfies the convex constraints of `prob.model` that involve
only `x` and `u` (constraints that involve other variables are skipped).
Must be called before the linearized/trust-region constraints are added to the model.
Returns `true` if the check cannot be carried out.
"""
function reference_convex_feasible(prob::OptimalControlProblem, x_ref, u_ref; atol::Real = 1e-6)
    x = prob.model[:x]
    u = prob.model[:u]
    if size(x) != size(x_ref) || size(u) != size(u_ref)
        return true
    end
    point = Dict{VariableRef,Float64}()
    for I in CartesianIndices(x)
        point[x[I]] = x_ref[I]
    end
    for I in CartesianIndices(u)
        # mixed problems hold a `NaN` constant (not a variable) in the unused continuous column `N`
        u[I] isa VariableRef || continue
        point[u[I]] = u_ref[I]
    end
    try
        report = primal_feasibility_report(prob.model, point; atol = atol, skip_missing = true)
        return isempty(report)
    catch err
        @debug "Could not check convex feasibility of the reference: $err"
        return true
    end
end


"""
    classify_step(ΔJ, ΔL, J_ref, ref_feasible, ref_is_initial_guess, tr_active;
                  tol_ΔL = 1e-8, tol_abs = Inf, tol_ΔL_null = 1e-3)

Classify a trust-region step from the actual (`ΔJ`) and predicted (`ΔL`) merit reductions.
Returns `(rho, kind)`, where `rho = ΔJ/ΔL` (or `NaN` if `ΔL == 0`) and `kind` is one of:

- `:restoration`: the reference does not satisfy the convex constraints (`ref_feasible = false`,
  or `ΔL < -ε` while the reference is still the initial guess, which indicates it: for a
  convex-feasible `z̄` and a consistent model, `L(z̄) = J(z̄)` and `ΔL ≥ 0`). The ratio is
  meaningless; the step is accepted without a ratio test.
- `:ratio`: `ΔL > ε`; the regular ratio test applies to `rho`.
- `:stationary`: `-ε_null ≤ ΔL ≤ ε` and the trust-region is inactive at the candidate (null
  step). The reference is feasible for its own subproblem with `L(z̄) = J(z̄)`, so the subproblem
  cannot improve on it by more than `ε` (a slightly negative `ΔL` only means the solver returned
  a point marginally worse than `z̄`, i.e. `z̄` is optimal to within the solver accuracy); since
  the trust-region is inactive, `z̄` is a stationary point of the penalized problem.
  The negative side is bounded by `ε_null = max(ε, tol_ΔL_null * max(1, |J_ref|), tol_abs)`
  (`tol_abs` only if it is a positive finite number). The solver noise in `ΔL` can exceed `ε`
  and the optimality tolerance: `z̄` satisfies the convex constraints only to the solver accuracy,
  and the penalty weight amplifies the correction the subproblem has to make (ΔL ≈ -3e-5 with
  J ≈ 0.2 has been observed both at w = 1e3 and at w ≈ 3e12). A candidate worse than `z̄` by more
  than `ε_null` is not noise but a failed solve or an inconsistent model.
- `:unresolved`: `|ΔL| ≤ ε` while the step is bounded by the trust-region: the predicted decrease
  is below resolution because the trust-region is too small to tell. The reference is kept and
  the trust-region is expanded (shrinking would only make `ΔL` smaller).
- `:reject`: `ΔL < -ε` while the step is bounded by the trust-region, or `ΔL < -ε_null` while it
  is not (inconsistent model or failed subproblem solve); the trust-region is shrunk.

The threshold is `ε = min(tol_ΔL * max(1, |J_ref|), tol_abs)`: relative to the merit to
account for solver accuracy, but never above `tol_abs` (the optimality tolerance), so that a
constant offset in the objective cannot hide a decrease the stopping test would care about.
A non-positive `tol_abs` (convergence test disabled) leaves `ε` uncapped.
"""
function classify_step(
    ΔJ::Real, ΔL::Real, J_ref::Real,
    ref_feasible::Bool, ref_is_initial_guess::Bool, tr_active::Bool;
    tol_ΔL::Real = 1e-8,
    tol_abs::Real = Inf,
    tol_ΔL_null::Real = 1e-3,
)
    ε = tol_ΔL * max(1.0, abs(J_ref))
    if tol_abs > 0          # a non-positive tol_abs (e.g. tol_opt = -1 to disable convergence) leaves ε uncapped
        ε = min(ε, tol_abs)
    end
    rho = ΔL == 0 ? NaN : ΔJ / ΔL
    if !ref_feasible || (ref_is_initial_guess && ΔL < -ε)
        return rho, :restoration
    elseif ΔL > ε
        return rho, :ratio
    elseif !tr_active
        # a slightly negative ΔL only means the solver returned a point marginally worse than z̄;
        # a candidate much worse than z̄ is not solver noise but a failed subproblem solve or an
        # inconsistent model, so it cannot certify stationarity
        ε_null = max(ε, tol_ΔL_null * max(1.0, abs(J_ref)))
        if 0 < tol_abs < Inf
            ε_null = max(ε_null, tol_abs)
        end
        return rho, (ΔL >= -ε_null ? :stationary : :reject)
    elseif ΔL >= -ε
        return rho, :unresolved
    else
        return rho, :reject
    end
end


"""
Whether every trust-region radius (state, and control if used) is at its upper bound
`Δ_bounds[2]`; `NaN` radii are ignored. In state-dependent mode, also true when `δ_s` is at or
above the upper end of `effective_scale_bounds(algo)` (`δ_bounds[2]`, or where every radius is at
`Δ_max`), or when that range is a single point.
"""
function trust_region_at_ceiling(algo::SCPAlgorithm)
    if state_dependent_trust_region(algo)
        δ_lo, δ_hi = effective_scale_bounds(algo)
        max(algo.tr.δ_s, δ_lo) >= δ_hi && return true
    end
    at_ceiling = radii_at_upper_bound(algo.tr.Δ, algo.Δ_bounds[2])
    if algo.use_trustregion_control && !isnothing(algo.tr_u)
        at_ceiling = at_ceiling && radii_at_upper_bound(algo.tr_u.Δ, algo.Δ_bounds[2])
    end
    return at_ceiling
end


"""
Trust-region action for a classified step: ratio-based for `:ratio`, expand for `:unresolved`,
shrink for `:reject`, keep otherwise
"""
function trust_region_action(algo::SCPAlgorithm, step_kind::Symbol, rho_i::Real)
    if step_kind == :ratio
        return trust_region_action(algo, rho_i)
    elseif step_kind == :unresolved
        return :expand
    elseif step_kind == :reject
        return :shrink
    else
        return :keep
    end
end


"""
    set_trust_region_constraints!(
        algo::SCPAlgorithm,
        prob::OptimalControlProblem,
        x_ref::Union{Matrix,Adjoint},
        u_ref::Union{Matrix,Adjoint},
    )
    
Set trust-region constraints to JuMP model in `prob`
"""
function set_trust_region_constraints!(
    algo::SCPAlgorithm,
    prob::OptimalControlProblem,
    x_ref::Union{Matrix,Adjoint},
    u_ref::Union{Matrix,Adjoint},
)
    ensure_trust_region_control!(algo, prob)

    # define trust-region constraints
    @constraint(prob.model, constraint_trust_region_x_lb[k in 1:size(x_ref,2)],
        -(prob.model[:x][:,k] - x_ref[:,k]) <= algo.tr.Δ[:,k])
    @constraint(prob.model, constraint_trust_region_x_ub[k in 1:size(x_ref,2)],
          prob.model[:x][:,k] - x_ref[:,k]  <= algo.tr.Δ[:,k])

    if algo.use_trustregion_control
        add_control_trust_region!(algo, prob, u_ref)
    end
    return
end


"""
Add the control trust-region constraints. Entries with a `NaN` radius (rows not in `tr_u_rows`)
get no constraint; the constraints are then indexed `[k, i]` (a `SparseAxisArray`) instead of
by node `k` alone.
"""
function add_control_trust_region!(algo::SCPAlgorithm, prob::OptimalControlProblem, u_ref)
    Nu = size(u_ref, 2)
    Δu = algo.tr_u.Δ
    if !any(isnan, view(Δu, :, 1:Nu))
        @constraint(prob.model, constraint_trust_region_u_lb[k in 1:Nu],
            -(prob.model[:u][:,k] - u_ref[:,k]) <= Δu[:,k])
        @constraint(prob.model, constraint_trust_region_u_ub[k in 1:Nu],
            prob.model[:u][:,k] - u_ref[:,k]  <= Δu[:,k])
    else
        @constraint(prob.model, constraint_trust_region_u_lb[k in 1:Nu, i in 1:size(Δu, 1); !isnan(Δu[i, k])],
            -(prob.model[:u][i, k] - u_ref[i, k]) <= Δu[i, k])
        @constraint(prob.model, constraint_trust_region_u_ub[k in 1:Nu, i in 1:size(Δu, 1); !isnan(Δu[i, k])],
            prob.model[:u][i, k] - u_ref[i, k] <= Δu[i, k])
    end
    return
end
