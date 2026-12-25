#
# Characteristic equations used in implicit differentiation of CTMRG contractions
#

## Convenience aliases

const CornerTensor{S, N} = AbstractTensorMap{T, S, 1, 1} where {T}
const EdgeTensor{S, N} = AbstractTensorMap{T, S, N, 1} where {T}
const LeftProjector{S, N} = AbstractTensorMap{T, S, N, 1} where {T}
const RightProjector{S, N} = AbstractTensorMap{T, S, 1, N} where {T}

const CornerTensors{TC} = Array{TC, 3} where {TC <: CornerTensor}
const EdgeTensors{TE} = Array{TE, 3} where {TE <: EdgeTensor}
const LeftProjectors{TP} = Array{TP, 3} where {TP <: LeftProjector}
const RightProjectors{TP} = Array{TP, 3} where {TP <: RightProjector}

"""
    _characteristic_residual(x, λ, y)

A characteristic equation divided by its eigenvalue `λ`, `x / λ - y`, with first term `x` and
variable `y`.
"""
_characteristic_residual(x, λ, y) = add(y, x, inv(λ), -1)

"""
    _perp_left(U, x)

Projection of `x` onto the orthogonal complement of the left isometry `U`, `x - U * (U' * x)`,
without forming the null space of `U`, which is as large as an enlarged corner.
"""
_perp_left(U, x) = x - U * (U' * x)
"""
    _perp_right(V, x)

Projection of `x` onto the orthogonal complement of the right isometry `V`, `x - (x * V') * V`,
without forming the null space of `V`.
"""
_perp_right(V, x) = x - (x * V') * V


## C4v symmetric case

# partial contractions for different networks

# north edge and its left projector
function contract_EnVd(
        En::EdgeTensor{S, 3}, Vd::LeftProjector{S, 3}, O::PEPSSandwich, allocator
    ) where {S}
    @autoopt @tensor allocator = allocator EnVd[χ_NNW D_W_a D_W_b D_S_a D_S_b; χ_E] :=
        Vd[χ_NNE D_E_a D_E_b; χ_E] *
        En[χ_NNW D_N_a D_N_b; χ_NNE] *
        ket(O)[d; D_N_a D_E_a D_S_a D_W_a] *
        conj(bra(O)[d; D_N_b D_E_b D_S_b D_W_b])
    return EnVd
end

# northwest enlarged corner with its left projector
@generated function contract_EwCEnVd(
        Ew::EdgeTensor{S, N}, C::CornerTensor{S}, EnVd::LeftProjector{S}, allocator
    ) where {S, N}
    EwCEnVd_e = _edge_expr(:EwCEnVd, :WSW, :E, :S, N - 1)
    Ew_e = _edge_expr(:Ew, :WSW, :WNW, :W, N - 1)
    C_e = _corner_expr(:C, :WNW, :NNW)
    EnVd_e = _leftprojector_expr(:EnVd, :NNW, :E, N - 1)
    return macroexpand(
        @__MODULE__,
        :(return @autoopt @tensor allocator = allocator $EwCEnVd_e := $Ew_e * $C_e * $EnVd_e)
    )
end

# north edge renormalization
# NOTE: will need to be rewritten in terms of tensor multiplication for (future) fermion support
@generated function contract_E´(
        Ud::RightProjector{S, N}, EnVd::LeftProjector{S}, allocator
    ) where {S, N}
    E´_e = _edge_expr(:E´, :W, :E, :S, N - 1)
    Ud_e = _rightprojector_expr(:Ud, :W, :NNW, N - 1)
    EnVd_e = _leftprojector_expr(:EnVd, :NNW, :E, N - 1)
    return macroexpand(
        @__MODULE__, :(return @tensor allocator = allocator $E´_e := $Ud_e * $EnVd_e)
    )
end

"""
    c4v_characteristic_equation(n, C, E, u, Ufp, ULfp, iCfp, allocator)

The characteristic equations ``F(n, C, E, u) = 0`` of a converged C4v CTMRG contraction, for
the fixed-point left isometry `Ufp`, its left null space `ULfp` and the inverse `iCfp` of the
fixed-point corner. Here, ``n`` is the `InfiniteSquareNetwork` containing the state variable
being optimized, and ``(C, E, u)`` represents a C4v symmetric contraction environment. ``C``
and ``E`` directly represent the corner and edge tensors, while ``u`` parametrizes a
differentiable projector ``U`` as ``U = U_{fp} + U_{L,fp} * u``.

``F`` is a tuple of three tensors, corresponding to an equation for ``C``, ``E`` and ``u``
respectively:
```
    C---E---|~~~|
    |   |   | U |---  - λC * --C-- 
    E---O---|~~~|
    |   |
    [ U†]
      |
```
```
    |~~~|---E---|~~~|
 ---| U†|   |   | U |---  - λE *  --E--
    |~~~|---O---|~~~|               |
            |
```
```
    C---E---|~~~|
    |   |   | U |---Cfp^{-1}  - λC * --u-- 
    E---O---|~~~|
    |   |
    [ ULfp†]
      |
```
where ``λ_C`` and ``λ_E`` are defined as the inner product of the first term in the first two
contractions given here with ``C`` and ``E`` respectively. The returned equations are these
divided by ``λ_C`` and ``λ_E``, e.g. ``F_1 = C´ / λ_C - C``, which have the same root.

Returns `(F, cache)`, where the `NamedTuple` `cache` holds the intermediates that the
hand-written pullbacks in `c4v_characteristic_pullbacks` reuse:
- `O`: the local sandwich
- `U`: the left isometry
- `Ch`, `Eh`: the Hermitian parts of ``C`` and ``E``
- `Ep`: `Eh` with flipped physical legs, the west edge
- `EnVd`: the north edge, sandwich and left isometry contracted
- `W`: the west edge and corner contracted onto `EnVd`
- `C´`, `E´`: the renormalized corner and edge
- `λC`, `λE`: their overlaps with `Ch` and `Eh`
- `Y`: the first term of the third equation, times ``λ_C``
"""
function c4v_characteristic_equation(n, C, E, u, Ufp, ULfp, iCfp, allocator)
    O = n[1, 1]

    # project input
    Ch = project_hermitian(C)
    Eh = _project_hermitian(E)

    U = Ufp + ULfp * u # left isometry; the right projector is U†
    Ep = physical_flip(Eh) # edge (west or south)

    # evaluate partial contractions to reuse
    # north edge and its left projector
    EnVd = contract_EnVd(Eh, U, O, allocator)
    W = contract_EwCEnVd(Ep, Ch, EnVd, allocator)

    # F1: corner
    C´ = project_hermitian(U' * W) # project output
    λC = dot(Ch, C´)
    F1 = _characteristic_residual(C´, λC, Ch)

    # F2: edge
    E´ = _project_hermitian(contract_E´(U', EnVd, allocator)) # project output
    λE = dot(Eh, E´)
    F2 = _characteristic_residual(E´, λE, Eh)

    # F3: u
    Y = (ULfp' * W) * iCfp
    F3 = _characteristic_residual(Y, λC, u)

    cache = (; O, U, Ch, Eh, Ep, EnVd, W, C´, E´, λC, λE, Y)
    return (F1, F2, F3), cache
end


## Generic asymmetric case

# Index helpers
# -------------

# unit cell indices for absorbing S⁻¹ into left and right projectors
function _proj_sinv_indices(coordinate, nrows, ncols)
    dir, r, c = coordinate
    r′, c′ = if dir == NORTH
        _prev(r, nrows), c
    elseif dir == EAST
        r, _next(c, ncols)
    elseif dir == SOUTH
        _next(r, nrows), c
    elseif dir == WEST
        r, _prev(c, ncols)
    end
    return dir, r′, c′
end
# unit cell indices for absorbing fourthroot of inverse S^2 into U isometry
function _leftvec_invfroot_indices(coordinate, nrows, ncols)
    dir, r, c = coordinate
    r′, c′ = if dir == NORTH
        _next(r, nrows), _prev(c, ncols)
    elseif dir == EAST
        _prev(r, nrows), _prev(c, ncols)
    elseif dir == SOUTH
        _prev(r, nrows), _next(c, ncols)
    elseif dir == WEST
        _next(r, nrows), _next(c, ncols)
    end
    return _prev(dir, 4), r′, c′
end
# unit cell indices for absorbing forthroot of inverse S^2 into V isometry
function _rightvec_invfroot_indices(coordinate, nrows, ncols)
    dir, r, c = coordinate
    r′, c′ = if dir == NORTH
        r, _next(_next(c, ncols), ncols)
    elseif dir == EAST
        _next(_next(r, nrows), nrows), c
    elseif dir == SOUTH
        r, _prev(_prev(c, ncols), ncols)
    elseif dir == WEST
        _prev(_prev(r, nrows), nrows), c
    end
    return _next(dir, 4), r′, c′
end

# corner coordinate relative to enlarged corner position
function _above_left(co, nrows, ncols)
    dir, r, c = co
    if dir == 1
        return dir, _prev(r, nrows), _prev(c, ncols)
    elseif dir == 2
        return dir, _prev(r, nrows), _next(c, ncols)
    elseif dir == 3
        return dir, _next(r, nrows), _next(c, ncols)
    elseif dir == 4
        return dir, _next(r, nrows), _prev(c, ncols)
    end
end

# edge coordinate relative to enlarged corner position
function _left(co, nrows, ncols)
    dir, r, c = co
    if dir == 1
        return _prev(dir, 4), r, _prev(c, ncols)
    elseif dir == 2
        return _prev(dir, 4), _prev(r, nrows), c
    elseif dir == 3
        return _prev(dir, 4), r, _next(c, ncols)
    elseif dir == 4
        return _prev(dir, 4), _next(r, nrows), c
    end
end
function _above(co, nrows, ncols)
    dir, r, c = co
    if dir == 1
        return dir, _prev(r, nrows), c
    elseif dir == 2
        return dir, r, _next(c, ncols)
    elseif dir == 3
        return dir, _next(r, nrows), c
    elseif dir == 4
        return dir, r, _prev(c, ncols)
    end
end

# projector coordinate relative to enlarged corner position
function _left_projector(co, nrows, ncols)
    dir, r, c = co
    if dir == 1
        return dir, r, _prev(c, ncols)
    elseif dir == 2
        return dir, _prev(r, nrows), c
    elseif dir == 3
        return dir, r, _next(c, ncols)
    elseif dir == 4
        return dir, _next(r, nrows), c
    end
end

# Custom roots
# ------------

# square root of a diagonal TensorMap, but with complex non-diagonal adjoint
squareroot(t::AbstractTensorMap) = sdiag_pow(t, 0.5)

function ChainRulesCore.rrule(
        ::typeof(squareroot), t::AbstractTensorMap{T, S, 1, 1}
    ) where {T, S}
    domain(t) == codomain(t) ||
        error("Square root of a tensor only exists when domain == codomain.")
    C = squareroot(t)
    squareroot_pullback(ΔC) = NoTangent(), _squareroot_pullback(unthunk(ΔC), C, t)
    return C, squareroot_pullback
end
function _squareroot_pullback(C::AbstractMatrix)
    # Taking the diagonal only is okay, when dA is diagonal anyway: Fdata[i, i] = 1 / (2 * conj(C[i, i]))
    Cd = diagview(C)
    Cdt = transpose(Cd)
    return @. 1 / conj(Cd + Cdt)
end
"""
    _squareroot_pullback(Δ, c, t)

Pullback of `c = squareroot(t)` for the cotangent `Δ`, projected onto the type of `t`.
"""
function _squareroot_pullback(Δ, c, t)
    Δt = similar(Δ, promote_type(scalartype(Δ), scalartype(c)))
    for (k, b) in blocks(c)
        block(Δt, k) .= block(Δ, k) .* _squareroot_pullback(b)
    end
    return ProjectTo(t)(Δt)
end

# take fourth root of diagonal TensorMap, but with complex non-diagonal adjoint
fourthroot(t::AbstractTensorMap) = sdiag_pow(t, 0.25)

function ChainRulesCore.rrule(
        ::typeof(fourthroot), t::AbstractTensorMap{T, S, 1, 1}
    ) where {T, S}
    domain(t) == codomain(t) ||
        error("Square root of a tensor only exist when domain == codomain.")
    C = fourthroot(t)
    fourthroot_pullback(ΔC) = NoTangent(), _fourthroot_pullback(unthunk(ΔC), C, t)
    return C, fourthroot_pullback
end
function _fourthroot_pullback(ΔC::AbstractMatrix, C::AbstractMatrix)
    # Taking the diagonal only is okay, when dA is diagonal anyway: Fdata[i, i] = 1 / (4 * conj(C[i, i]^3))
    # However, for Q-deformed CTMRG, we need the full version:
    Cd = diagview(C) # column
    Cdt = transpose(Cd) # row
    F = @. ΔC / conj(Cd^3 + Cd * Cdt^2 + Cd^2 * Cdt + Cdt^3)
    return F
end
"""
    _fourthroot_pullback(Δ, c, t)

Pullback of `c = fourthroot(t)` for the cotangent `Δ`, projected onto the type of `t`.
"""
function _fourthroot_pullback(Δ, c, t)
    Δt = similar(Δ, promote_type(scalartype(Δ), scalartype(c)))
    for (k, b) in blocks(c)
        copyto!(block(Δt, k), _fourthroot_pullback(block(Δ, k), b))
    end
    return ProjectTo(t)(Δt)
end

"""
    _inv_pullback(Δ, i)

Pullback of `i = inv(t)` for the cotangent `Δ`.
"""
_inv_pullback(Δ, i) = -(i' * Δ * i')

# Util
# ----

function eachcoordinate(tensor_unitcell::Array{<:AbstractTensorMap, 3})
    return collect(Iterators.product(axes(tensor_unitcell)...))
end

# Partial contractions
# --------------------

function contract_EPL(
        E::EdgeTensor{S, 3}, PL::LeftProjector{S, 3}, O::PEPSSandwich, allocator
    ) where {S}
    @autoopt @tensor allocator = allocator eipl[χ_W D_W_above D_W_below D_S_above D_S_below; χ_S] :=
        PL[χ_N D_E_above D_E_below; χ_S] *
        E[χ_W D_N_above D_N_below; χ_N] *
        ket(O)[d; D_N_above D_E_above D_S_above D_W_above] *
        conj(bra(O)[d; D_N_below D_E_below D_S_below D_W_below])
    return eipl
end

@generated function contract_EiCiEPL(
        EiCi::EdgeTensor{S, N}, EPL::LeftProjector{S}, allocator
    ) where {S, N}
    ecepl_e = _edge_expr(:ecepl, :SW, :S, :S, N - 1)
    EPL_e = _leftprojector_expr(:EPL, :W, :S, N - 1)
    EiCi_e = _edge_expr(:EiCi, :SW, :W, :W, N - 1)
    return macroexpand(
        @__MODULE__, :(return @tensor allocator = allocator $ecepl_e := $EPL_e * $EiCi_e)
    )
end

# the contraction of `contract_E´`
contract_PREPL(PR::RightProjector, EPL::LeftProjector, allocator) = contract_E´(PR, EPL, allocator)

# contract two projectors into bond matrix; proxy for multiplication, but with fermion consistency
function _contract_PR_PL(PR::RightProjector{S, N}, PL::LeftProjector{S, N}) where {S, N}
    pPR = (codomainind(PR), domainind(PR))
    pPL = (codomainind(PL), domainind(PL))
    pPLR = ((1,), (2,))
    return tensorcontract(PR, pPR, false, PL, pPL, false, pPLR)
end

function _contract_PR_M(PR::RightProjector{S, N}, M::AbstractTensorMap{T, S, N, N}) where {T, S, N}
    pPR = (codomainind(PR), domainind(PR))
    pM = (codomainind(M), domainind(M))
    return tensorcontract(PR, pPR, false, M, pM, false, pPR)
end

# Combine into characteristic equations
# -------------------------------------

"""
    halfinfinite_characteristic_equation(n, C, E, u, s, v, Ufp, Vfp, iSfp, allocator)

The characteristic equations ``F(n, C, E, u, S, v) = 0`` of a converged CTMRG contraction,
for the fixed-point inverse singular values `iSfp` (real `DiagonalTensorMap`s) and left and
right isometries `Ufp` and `Vfp`. Here, ``n`` is the `InfiniteSquareNetwork` containing the
state variable being optimized, and ``(C, E, u, S, v)`` represents a CTMRG contraction
environment on a generic unit cell meaning that all tensors have a directional and unit cell
index. ``C`` and ``E`` directly represent the
corner and edge tensors, while ``u`` and ``v`` parametrize differentiable projectors ``U =
U_{fp} + P_\\perp^U u`` and ``V = V_{fp} + v P_\\perp^V``, and ``S`` denotes the singular
values of the decomposed environment. Here ``P_\\perp^U = 1 - U_{fp} U_{fp}^\\dagger`` and
``P_\\perp^V = 1 - V_{fp}^\\dagger V_{fp}`` are projectors onto the null spaces of the
fixed-point isometries. Therefore, while ``u`` and ``v`` formally live in the full projector
spaces, they only contain contributions along the null spaces as they are subject to
``U_{fp}^\\dagger u = 0`` and ``v V_{fp}^\\dagger = 0``.

One could equivalently parametrize the differentiable projectors as ``U = U_{fp} + U_{L,fp}
u`` and ``V = V_{fp} + v V_{R,fp}``, where ``U_{L,fp}`` and ``V_{R,fp}`` are the left and
right null spaces of the fixed-point isometries. In this parametrization, ``u`` and ``v``
are smaller matrix variables whose variations directly encode the variations of ``U`` and
``V`` along the respective null spaces. While this alternative approach leads to smaller vectors,
and therefore a smaller linear system to solve in the context of implicit differentiation,
the approach using implicit null space projectors without materializing ``U_{L,fp}`` and
``V_{R,fp}`` allows for a more efficient evaluation of the characteristic equations themselves.

``F`` is a tuple of five tensor arrays, corresponding to equations for ``C``, ``E``, ``u``,
``S`` and ``v``, respectively, as shown in Eqs. (76)-(80) in
[arXiv:2607.15030](@cite burgelman_implicit_2026).
For the north direction, with directions labeled 1 to 4 clockwise from north, ``C`` and ``E``
the modified corners and edges ``\\tilde{C}`` and ``\\tilde{E}`` of that reference,
``s = S^{-1}``, ``s^L = \\sqrt[4]{s^\\dagger s}`` and ``s^R = \\sqrt[4]{s s^\\dagger}``, they
use the modified projectors
```
    P̃₁ᴸ:                            P̃₁ᴿ:

    C₁--s₁--E₁--s₁--                --s₁--E₁--s₁--C₂
    |       |                             |       |
    s₄      |                             |       s₂
    |       |                             |       |
    E₄------O-------                ------O-------E₂
    |       |                             |       |
    s₄ᴸ     |                             |       s₂ᴿ
    |       |                             |       |
    [  U₁†  ]                             [  V₁†  ]
        |                                     |
```
and read
```
    C₁--s₁--E₁--|‾‾‾‾|
    |       |   | P̃₁ᴿ|---            C₁---
    s₄      |   |    |        - λC * |
    |       |   |    |
    E₄------O---|____|
    |       |
    [  P̃₄ᴸ  ]
        |
```
```
    |‾‾‾‾|---E₁---|‾‾‾‾|
 ---| P̃₁ᴸ|   |    | P̃₁ᴿ|---  - λE * ---E₁---
    |____|---O----|____|               |
             |
```
```
    C₁--s₁--E₁--s₁--E₁--s₁--C₂
    |       |       |       |
    s₄      |       |       s₂
    |       |       |       |
    E₄------O-------O-------E₂
    |       |       |       |
    s₄ᴸ     |       |       s₂ᴿ
    |       |       |       |
    [ P⊥ᵁ₁  ]       [  V₁†  ]
      |   |             |             - λS *   [  u₁  ]
                        s₁*                     |  |  |
                        |
```
```
    C₁--s₁--E₁--s₁--E₁--s₁--C₂
    |       |       |       |
    s₄      |       |       s₂
    |       |       |       |
    E₄------O-------O-------E₂
    |       |       |       |
    s₄ᴸ     |       |       s₂ᴿ
    |       |       |       |
    [  U₁†  ]       [  V₁†  ]   - λS * --S₁--
        |               |
```
```
    C₁--s₁--E₁--s₁--E₁--s₁--C₂
    |       |       |       |
    s₄      |       |       s₂
    |       |       |       |
    E₄------O-------O-------E₂
    |       |       |       |
    s₄ᴸ     |       |       s₂ᴿ
    |       |       |       |
    [  U₁†  ]       [ P⊥ⱽ₁  ]
        |             |   |           - λS *   [  v₁  ]
        s₁*                                     |  |  |
        |
```
and analogously for the other directions and unit cell positions. Here ``P_\\perp^U`` and
``P_\\perp^V`` act on the open legs of the enlarged corner, ``s^*`` is the fixed point
`iSfp`, and ``λ_C``, ``λ_E`` and ``λ_S`` are the inner products of the first terms of the
first, second and fourth equations with ``C``, ``E`` and ``S``. The returned equations are
these divided by ``λ_C``, ``λ_E`` and ``λ_S``, e.g. ``F_1 = C´ / λ_C - C``, which have the
same root.

Returns `(F, cache)`, where the `NamedTuple` `cache` holds the intermediates that the
hand-written pullbacks in `halfinfinite_characteristic_pullbacks` reuse, as arrays over the
coordinates (direction, row, column) unless noted:
- `coordinates`, `nrows`, `ncols`: the coordinates and the unit cell size
- `C`, `E`, `s`, `iSfp`: the inputs
- `U`, `V`: the left and right isometries
- `is`: the inverse of `s`
- `isqsR`, `isqsL`: the fourth roots of `is' * is` and `is * is'`
- `Ud`, `Vd`: `U'` and `V'` with `isqsR` and `isqsL` absorbed
- `iCi`: the corners with `is` absorbed on both sides
- `Or`: the sandwiches, rotated to the north
- `EC`: the enlarged corners
- `PRpart`, `PR`, `PLpart`, `PL`: the right and left projectors, before and after absorbing `is`
- `EiCi`: the left edge times the corner above it
- `EPL`: the north edge, sandwich and left projector contracted
- `EiCiEPL`: `EiCi` contracted onto `EPL`
- `C´`, `E´`, `s´`: the renormalized corners, edges and singular values
- `λC`, `λE`, `λs`: their overlaps with `C`, `E` and `s`
- `PREC`: the right projector contracted with the next enlarged corner
- `Y3`, `Y5`: the first terms of the third and fifth equations, times ``λ_S``
"""
function halfinfinite_characteristic_equation(n, C, E, u, s, v, Ufp, Vfp, iSfp, allocator)
    coordinates = eachcoordinate(C)
    nrows, ncols = size(C)[2:3]

    # only the components of `u` and `v` orthogonal to the fixed-point isometries enter `U`
    # and `V`, so the pullback keeps that constraint
    U = map(coordinates) do co
        return Ufp[co...] + _perp_left(Ufp[co...], u[co...])
    end
    V = map(coordinates) do co
        return Vfp[co...] + _perp_right(Vfp[co...], v[co...])
    end

    is = map(inv, s)
    isqsR = map(fourthroot, adjoint.(is) .* is) # root that goes into the left projector
    isqsL = map(fourthroot, is .* adjoint.(is)) # root that goes into the right projector
    # pre-dagger the isometries, absorb the square roots
    Ud = map(coordinates) do co
        co′ = _leftvec_invfroot_indices(co, nrows, ncols)
        return absorb_right(U[co...]', isqsR[co′...])
    end
    Vd = map(coordinates) do co
        co′ = _rightvec_invfroot_indices(co, nrows, ncols)
        return absorb_left(V[co...]', isqsL[co′...])
    end
    # pre-contract full inverses into corners from both sides
    iCi = map(coordinates) do co
        co′ = _prev_coordinate(co, nrows, ncols)
        return is[co′...] * C[co...] * is[co...]
    end

    # enlarged corners as northwest corners of the rotated sandwiches
    Or = map(coordinates) do co
        dir, r, c = co
        return _rotate_north_localsandwich(n[r, c], dir)
    end
    EC = map(coordinates) do co
        l = _left(co, nrows, ncols)
        al = _above_left(co, nrows, ncols)
        ab = _above(co, nrows, ncols)
        return enlarge_northwest_corner(E[l...], iCi[al...], E[ab...], Or[co...], allocator)
    end

    # projectors
    PRpart = map(coordinates) do co
        return Ud[co...] * EC[co...]
    end
    PR = map(coordinates) do co
        co′ = _proj_sinv_indices(co, nrows, ncols)
        return absorb_right(PRpart[co...], is[co′...])
    end
    PLpart = map(coordinates) do co
        co′ = _next_coordinate(co, nrows, ncols)
        return EC[co′...] * Vd[co...]
    end
    PL = map(coordinates) do co
        co′ = _proj_sinv_indices(co, nrows, ncols)
        return absorb_left(PLpart[co...], is[co′...])
    end

    # absorb corner into right side of edge
    EiCi = map(coordinates) do co
        return E[_left(co, nrows, ncols)...] * iCi[_above_left(co, nrows, ncols)...]
    end
    # pre-contract the top edge and its sandwich into the left projector
    EPL = map(coordinates) do co
        return contract_EPL(E[_above(co, nrows, ncols)...], PL[co...], Or[co...], allocator)
    end
    # pre-contract the top-left corner and left edge into the previous to complete the
    # top-left enlarged corner
    EiCiEPL = map(coordinates) do co
        return contract_EiCiEPL(EiCi[co...], EPL[co...], allocator)
    end

    C´ = map(coordinates) do co
        co′ = _prev_coordinate(co, nrows, ncols)
        return _contract_PR_PL(PR[co′...], EiCiEPL[co...])
    end
    E´ = map(coordinates) do co
        co′ = _left_projector(co, nrows, ncols)
        return contract_PREPL(PR[co′...], EPL[co...], allocator)
    end
    s´ = map(coordinates) do co
        return _contract_PR_PL(PR[co...], PLpart[co...])
    end
    PREC = map(coordinates) do co
        co′ = _next_coordinate(co, nrows, ncols)
        return _contract_PR_M(PR[co...], EC[co′...])
    end
    λC = map(dot, C, C´)
    λE = map(dot, E, E´)
    λs = map(dot, s, s´)
    Y3 = map(coordinates) do co
        co′ = _leftvec_invfroot_indices(co, nrows, ncols)
        return _perp_left(Ufp[co...], absorb_left(EiCiEPL[co...], isqsR[co′...])) * iSfp[co...]
    end
    Y5 = map(coordinates) do co
        co′ = _rightvec_invfroot_indices(co, nrows, ncols)
        return iSfp[co...] * _perp_right(Vfp[co...], absorb_right(PREC[co...], isqsL[co′...]))
    end

    F1 = map(_characteristic_residual, C´, λC, C)
    F2 = map(_characteristic_residual, E´, λE, E)
    F3 = map(_characteristic_residual, Y3, λs, u)
    F4 = map(_characteristic_residual, s´, λs, s)
    F5 = map(_characteristic_residual, Y5, λs, v)

    cache = (;
        coordinates, nrows, ncols, C, E, s, U, V, iSfp, is, isqsR, isqsL, Ud, Vd, iCi, Or, EC,
        PRpart, PR, PLpart, PL, EiCi, EPL, EiCiEPL, C´, E´, s´, λC, λE, λs, PREC, Y3, Y5,
    )
    return (F1, F2, F3, F4, F5), cache
end
