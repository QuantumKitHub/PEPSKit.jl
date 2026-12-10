# Element-wise multiplication of TensorMaps respecting block structure
function _elementwise_mult(a₁::AbstractTensorMap, a₂::AbstractTensorMap)
    dst = similar(a₁, promote_type(scalartype(a₁), scalartype(a₂)))
    for (k, b) in blocks(dst)
        b .= block(a₁, k) .* block(a₂, k)
    end
    return dst
end

_safe_pow(a::Number, pow::Real, tol::Real) = (pow < 0 && abs(a) < tol) ? zero(a) : a^pow

"""
    _maxabs(data)

Largest absolute value in `data`, equal to `norm(_, Inf)` for the diagonal storage of a
`DiagonalTensorMap`.

Returns a scalar by default.
"""
function _maxabs(data::AbstractArray)
    isempty(data) && return zero(real(eltype(data)))
    # Largest abs value of `data` (use norm(∘, Inf) to make differentiable)
    return norm(data, Inf)
end

"""
    sdiag_pow(s, pow::Real; tol::Real=eps(real(scalartype(s)))^(3 / 4))

Compute `s^pow` for a diagonal matrix `s`.
The result preserves the scalar and storage types of `s`.

!!! warning
    An arbitrary square matrix `s` is accepted, but its non-diagonal elements are ignored.
"""
function sdiag_pow(s::DiagonalTensorMap, pow::Real; tol::Real = eps(real(scalartype(s)))^(3 / 4))
    spow = similar(s)
    spow.data .= _safe_pow.(s.data, pow, tol .* _maxabs(s.data))
    return spow
end
function sdiag_pow(
        s::AbstractTensorMap{T, S, 1, 1}, pow::Real; tol::Real = eps(real(scalartype(s)))^(3 / 4)
    ) where {T, S}
    return TensorMap(sdiag_pow(DiagonalTensorMap(s), pow; tol))
end

function ChainRulesCore.rrule(
        ::typeof(sdiag_pow), s::DiagonalTensorMap, pow::Real;
        tol::Real = eps(real(scalartype(s)))^(3 / 4),
    )
    spow = sdiag_pow(s, pow; tol)
    spow_minus1_conj = iszero(pow) ? zero(s) : scale!(sdiag_pow(s', pow - 1; tol = pow < 0 ? tol : 0), pow)
    P_s = ProjectTo(s)
    function sdiag_pow_pullback(c̄_)
        c̄ = unthunk(c̄_)
        # pow is a fixed algorithm parameter in PEPSKit, so we omit its derivative.
        return NoTangent(), c̄ isa AbstractZero ? c̄ : P_s(_elementwise_mult(c̄, spow_minus1_conj)), NoTangent()
    end
    return spow, sdiag_pow_pullback
end

# Custom roots allowing full matrix variations in rrule
# -----------------------------------------------------

"""Square root of a matrix, evaluated at a diagonal input."""
squareroot(t::AbstractTensorMap) = sdiag_pow(t, 0.5)
"""Fourth root of a matrix, evaluated at a diagonal input."""
fourthroot(t::AbstractTensorMap) = sdiag_pow(t, 0.25)

"""Divided differences of matrix roots, including the equal-eigenvalue limit."""
_root_slope(::typeof(squareroot), r, s) = inv(r + s)
_root_slope(::typeof(fourthroot), r, s) = inv((r + s) * (r^2 + s^2))

# Diagonal-only variations use ordinary AD through sdiag_pow.
@opt_out rrule(::Union{typeof(squareroot), typeof(fourthroot)}, ::DiagonalTensorMap)

function ChainRulesCore.rrule(
        f::Union{typeof(squareroot), typeof(fourthroot)},
        t::AbstractTensorMap{T, S, 1, 1}
    ) where {T, S}
    domain(t) == codomain(t) || throw(DimensionMismatch("A matrix has root only when domain == codomain"))
    C = f(t)
    return C, _root_pullback(t, _root_kernel(f, C))
end

"""Conjugated divided differences at a cached diagonal matrix root."""
function _root_kernel(f, C)
    F = similar(C, space(C))
    for (c, b) in blocks(C)
        d = diagview(b)
        block(F, c) .= conj.(_root_slope.(Ref(f), d, transpose(d)))
    end
    return F
end

"""Inverse square root at a diagonal primal; tol is a relative cutoff, disabled with tol=0."""
inv_squareroot(t::AbstractTensorMap; tol::Real = eps(real(scalartype(t)))^(3 / 4)) = sdiag_pow(t, -0.5; tol)

"""Divided difference across the inverse-root cutoff, including the zero-support block."""
function _inv_root_slope(x, y, r, s)
    if iszero(r) || iszero(s)
        return r == s ? zero(r) : (r - s) / (x - y)
    end
    return -(r * s) / (x * r + y * s)
end

@opt_out rrule(::typeof(inv_squareroot), ::DiagonalTensorMap; kwargs...)

function ChainRulesCore.rrule(
        ::typeof(inv_squareroot), t::AbstractTensorMap{T, S, 1, 1};
        tol::Real = eps(real(scalartype(t)))^(3 / 4)
    ) where {T, S}
    domain(t) == codomain(t) || throw(DimensionMismatch("A matrix has root only when domain == codomain"))
    C = inv_squareroot(t; tol)
    return C, _root_pullback(t, _root_kernel(inv_squareroot, C, t))
end

"""Conjugated inverse-root divided differences at the retained spectrum."""
function _root_kernel(::typeof(inv_squareroot), C, t)
    F = similar(t, space(t))
    for (c, b) in blocks(C)
        x = diagview(block(t, c))
        d = diagview(b)
        if any(iszero, d)
            block(F, c) .= conj.(_inv_root_slope.(x, transpose(x), d, transpose(d)))
        else
            r = x .* d # Square roots of the input's diagonal entries.
            # Differentiate C = inv(sqrt(t)): dC = -C d(sqrt(t)) C.
            block(F, c) .= conj.(-(d .* transpose(d)) ./ (r .+ transpose(r)))
        end
    end
    return F
end

"""Build a pullback from a cached conjugated derivative kernel."""
function _root_pullback(t::AbstractTensorMap, F::AbstractTensorMap)
    P_t = ProjectTo(t)
    function rpb(ΔC_)
        ΔC = unthunk(ΔC_)
        return NoTangent(), ΔC isa AbstractZero ? ΔC : P_t(_elementwise_mult(ΔC, F))
    end
    return rpb
end

"""Pull back an inverse from its cached value."""
_inv_pullback(Δ, i) = -(i' * Δ * i')

"""
    absorb_s(U::AbstractTensorMap, S::DiagonalTensorMap, V::AbstractTensorMap)
    absorb_s!(U::AbstractTensorMap, S::DiagonalTensorMap, V::AbstractTensorMap)

Given SVD result `U`, `S` and `V`, absorb singular values `S` into `U` and `V` by:
```
    U -> U * sqrt(S), V -> sqrt(S) * V
```
The in-place version `absorb_s!` overwrites `U` and `V`.
"""
function absorb_s(U::AbstractTensorMap, S::DiagonalTensorMap, V::AbstractTensorMap)
    @assert !isdual(space(S, 1))
    sqrt_S = sdiag_pow(S, 0.5)
    return U * sqrt_S, sqrt_S * V
end
function absorb_s!(U::AbstractTensorMap, S::DiagonalTensorMap, V::AbstractTensorMap)
    @assert !isdual(space(S, 1))
    sqrt_S = sdiag_pow(S, 0.5)
    return rmul!(U, sqrt_S), lmul!(sqrt_S, V)
end

# avoids a conversion to a dense TensorMap by flip
function _fliptwist_s!(s::DiagonalTensorMap)
    for (f₁, f₂) in fusiontrees(s)
        data = s[f₁, f₂]
        _, θ = only(flip((f₁, f₂), (1, 2)))
        θ *= twist(f₁.uncoupled[1])
        scale!(data, θ)
    end
    return DiagonalTensorMap(s.data, flip(s.domain))
end

# Check whether diagonals contain degenerate values up to absolute or relative tolerance
function is_degenerate_spectrum(
        S; atol::Real = 0, rtol::Real = atol > 0 ? 0 : sqrt(eps(real(scalartype(S))))
    )
    approx = (x, y) -> isapprox(real(x), real(y); atol, rtol)
    # we need to distinguish vectors in the subspace
    # to avoid symmetry breaking rotations. vectors in
    # different blocks are safe.
    for (_, b) in blocks(S)
        s = diagview(b)
        n = length(s)
        n < 2 && continue
        left = view(s, 1:(n - 1))
        right = view(s, 2:n)
        mapreduce(approx, |, left, right; init = false) && return true
    end
    return false
end

# There are no rrules for rotl90 and rotr90 in ChainRules.jl
function ChainRulesCore.rrule(::typeof(rotl90), a::AbstractMatrix)
    function rotl90_pullback(x)
        if !iszero(x)
            x = if x isa Tangent
                ChainRulesCore.construct(typeof(a), ChainRulesCore.backing(x))
            else
                x
            end
            x = rotr90(x)
        end

        return NoTangent(), x
    end
    return rotl90(a), rotl90_pullback
end

function ChainRulesCore.rrule(::typeof(rotr90), a::AbstractMatrix)
    function rotr90_pullback(x)
        if !iszero(x)
            x = if x isa Tangent
                ChainRulesCore.construct(typeof(a), ChainRulesCore.backing(x))
            else
                x
            end
            x = rotl90(x)
        end

        return NoTangent(), x
    end
    return rotr90(a), rotr90_pullback
end

"""
    _iszero_tangent(Δ) -> Bool

Whether `Δ` is the cotangent of an input that did not contribute to the output.
"""
_iszero_tangent(Δ) = Δ isa Union{Nothing, AbstractZero}
"""
    _entry_tangent(Δs, i...)

The unthunked cotangent of entry `i` of `Δs`, or `nothing` if it is zero.
"""
function _entry_tangent(Δs, i...)
    return _iszero_tangent(Δs) || _iszero_tangent(Δs[i...]) ? nothing : unthunk(Δs[i...])
end

# TODO: link to Zygote.showgrad once they update documenter.jl
"""
    @showtypeofgrad(x)

Macro utility to show to type of the gradient that is about to accumulate for `x`.

See also `Zygote.@showgrad`.
"""
macro showtypeofgrad(x)
    return :(
        Zygote.hook($(esc(x))) do x̄
            println($"∂($x) = ", repr(typeof(x̄)))
            x̄
        end
    )
end

"""
Randomly take the dual of `ElementarySpace`s in `Vs` with propability `p`
"""
function random_dual!(Vs::AbstractMatrix{E}; p = 0.7) where {E <: ElementarySpace}
    for (i, V) in enumerate(Vs)
        (rand() < p) && (Vs[i] = V')
    end
    return Vs
end
