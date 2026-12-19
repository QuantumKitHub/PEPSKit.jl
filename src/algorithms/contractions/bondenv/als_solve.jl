#= 
In the following, the names `Ra`, `Sa` etc comes from 
the fast full update article Physical Review B 92, 035142 (2015)
=#
"""
Contract the virtual legs between
```
    -- DX --a-- D --b-- DY --
            ↓       ↓
            da      db
```
"""
function _combine_ket(a::MPSTensor, b::MPSTensor; allocator = DefaultAllocator())
    return @tensor allocator = allocator ket[DX DY; da db] := a[DX da; D] * b[D db; DY]
end

"Contract a pair of reduced tensors in the matrix layout used by the bond SVD."
function _combine_ket_for_svd(a::MPSTensor, b::MPSTensor; allocator = DefaultAllocator())
    return @tensor allocator = allocator ket[DX da; db DY] := a[DX da; D] * b[D db; DY]
end

"""
Construct the norm with bra bond tensors removed
```
    ┌benv-------┐
    ├---a---b---┤
    |   ↓   ↓   |
    ├--       --┤
    └-----------┘
```
"""
function _benv_ket(benv::BondEnv, ket::AbstractTensorMap{T, S, 2, 2}) where {T, S}
    return benv * twistdual(ket, 1:2)
end

"""
    _als_tensor_R(benv::BondEnv, xs::Vector{<:MPSTensor}, i::Int)

Construct the bond environment around the `i`th bond tensor
in two-site ALS optimization.
```
    i = 1           i = 2
    ┌benv-------┐   ┌benv-------┐
    ├--   --b---┤   ├---a--   --┤
    |       ↓   |   |   ↓       |
    ├--   --b̄---┤   ├---ā--   --┤
    └-----------┘   └-----------┘
```
"""
function _als_tensor_R(benv::BondEnv, xs::Vector{<:MPSTensor}, i::Int; allocator = DefaultAllocator())
    @assert 1 <= i <= 2
    return if i == 1
        _als_tensor_Ra(benv, xs[2]; allocator)
    else
        _als_tensor_Rb(benv, xs[1]; allocator)
    end
end

"Contract the norm matrix for the left tensor."
function _als_tensor_Ra(benv::BondEnv, b::MPSTensor; allocator = DefaultAllocator())
    return @tensor allocator = allocator Ra[DX1 D1; DX0 D0] :=
        benv[DX1 DY1; DX0 DY0] * b[D0 db; DY0] * conj(b[D1 db; DY1])
end
"Contract the norm matrix for the right tensor."
function _als_tensor_Rb(benv::BondEnv, a::MPSTensor; allocator = DefaultAllocator())
    return @tensor allocator = allocator Rb[D1 DY1; D0 DY0] :=
        benv[DX1 DY1; DX0 DY0] * a[DX0 da; D0] * conj(a[DX1 da; D1])
end

"""
Calculate the 2-site norm
```
    ┌benv-------┐
    ├---a---b---┤
    |   ↓   ↓   |
    ├---ā---b̄---┤
    └-----------┘
```
using pre-calcuated partial contraction results.
"""
function _als_norm(
        ket::AbstractTensorMap{T, S, 2, 2}, benv_ket::AbstractTensorMap{T, S, 2, 2}; allocator = DefaultAllocator()
    ) where {T, S}
    return @tensor allocator = allocator benv_ket[DX1 DY1; da db] * conj(ket[DX1 DY1; da db])
end
function _als_norm(a::MPSTensor, Ra::BondEnv; allocator = DefaultAllocator())
    return @tensor allocator = allocator Ra[DX1 D1; DX0 D0] * a[DX0 da; D0] * conj(a[DX1 da; D1])
end

"""
    _als_tensor_S(
        benv_ket::AbstractTensorMap{T, S, 2, 2},
        xs::Vector{<:MPSTensor}, i::Int
    ) where {T <: Number, S <: ElementarySpace}

Construct the overlap but with one of the bra bond tensor removed.
```
    i = 1           i = 2
    ┌benv-------┐   ┌benv-------┐
    ├---a₂==b₂--┤   ├---a₂==b₂--┤
    |   ↓   ↓   |   |   ↓   ↓   |
    ├--   --b̄---┤   ├---ā--   --┤
    └-----------┘   └-----------┘
```
The ket part is provided by the partial contraction `benv_ket`.
"""
function _als_tensor_S(
        benv_ket::AbstractTensorMap{T, S, 2, 2},
        xs::Vector{<:MPSTensor}, i::Int; allocator = DefaultAllocator()
    ) where {T <: Number, S <: ElementarySpace}
    @assert 1 <= i <= 2
    return if i == 1
        _als_tensor_Sa(benv_ket, xs[2]; allocator)
    else
        _als_tensor_Sb(benv_ket, xs[1]; allocator)
    end
end

"Contract the right-hand side for the left tensor."
function _als_tensor_Sa(
        benv_ket::AbstractTensorMap{T, S, 2, 2}, b::MPSTensor; allocator = DefaultAllocator()
    ) where {T <: Number, S <: ElementarySpace}
    return @tensor allocator = allocator Sa[DX1 da; D1] :=
        benv_ket[DX1 DY1; da db] * conj(b[D1 db; DY1])
end
"Contract the right-hand side for the right tensor."
function _als_tensor_Sb(
        benv_ket::AbstractTensorMap{T, S, 2, 2}, a::MPSTensor; allocator = DefaultAllocator()
    ) where {T <: Number, S <: ElementarySpace}
    return @tensor allocator = allocator Sb[D1 db; DY1] :=
        benv_ket[DX1 DY1; da db] * conj(a[DX1 da; D1])
end

"""
Calculate the inner product (overlap)
```
    ┌benv-------┐
    ├---a₂--b₂--┤
    |   ↓   ↓   |
    ├---ā---b̄---┤
    └-----------┘
```
using pre-calculated partial contraction results.
"""
function _als_overlap(a::MPSTensor, Sa::MPSTensor; allocator = DefaultAllocator())
    # applies to b, Sb as well
    # @tensor Sb[D1 db; DY1] * conj(b[D1 db; DY1])
    return @tensor allocator = allocator Sa[DX1 da; D1] * conj(a[DX1 da; D1])
end

"""
Calculate the 2-site ALS inner product ⟨a₁,b₁|a₂,b₂⟩
```
    ┌benv-------┐
    ├---a₂--b₂--┤
    |   ↓   ↓   |
    ├---ā₁--b̄₁--┤
    └-----------┘
```
where `|bra⟩ = |a₁,b₁⟩` and `|ket⟩ = |a₂,b₂⟩`,
with virtual leg between a, b contracted.
"""
function inner_prod(
        benv::BondEnv, bra::AbstractTensorMap{T, S, 2, 2},
        ket::AbstractTensorMap{T, S, 2, 2}; allocator = DefaultAllocator()
    ) where {T <: Number, S <: ElementarySpace}
    return @autoopt @tensor allocator = allocator benv[DX1 DY1; DX0 DY0] *
        conj(bra[DX1 DY1; da db]) * ket[DX0 DY0; da db]
end

"""
$(SIGNATURES)

Calculate the cost function
```
    f(a,b) = ‖ |ψ1⟩ - |ψ2⟩ ‖^2
    = ⟨ψ1|benv|ψ1⟩ - 2 Re⟨ψ1|benv|ψ2⟩ + ⟨ψ2|benv|ψ2⟩
```
and the fidelity
```
        |⟨ψ1|benv|ψ2⟩|²
    ------------------------
    ⟨ψ1|benv|ψ1⟩⟨ψ2|benv|ψ2⟩
```
"""
function cost_function_als(benv, ψ1, ψ2; allocator = DefaultAllocator())
    b12 = inner_prod(benv, ψ1, ψ2; allocator)
    b11 = inner_prod(benv, ψ1, ψ1; allocator)
    b22 = inner_prod(benv, ψ2, ψ2; allocator)
    cost = real(b11) + real(b22) - 2 * real(b12)
    fid = abs2(b12) / abs(b11 * b22)
    return cost, fid
end

# applies to Rb, Sb, b as well
# b22 is the pre-calculated untruncated norm
function cost_function_als(Ra::BondEnv, Sa::MPSTensor, a::MPSTensor, b22::Real; allocator = DefaultAllocator())
    b11 = real(_als_norm(a, Ra; allocator))
    b12 = _als_overlap(a, Sa; allocator)
    cost = b11 + b22 - 2 * real(b12)
    fid = abs2(b12) / abs(b11 * b22)
    return cost, fid
end

"""
$(SIGNATURES)

Solve the equations `Rx x = Sx` with initial guess `x0`.

In ALS over `a`, `b`, if we fix `b`, the cost function can
be expressed in the `Ra`, `Sa` tensors as
```
    f(a†,a) = a† Ra a - a† Sa - Sa† a + const
```
Therefore `f` is minimized when
```
    ∂f/∂ā = Ra a - Sa = 0
```
"""
function _solve_als(
        Rx::AbstractTensorMap{T, S, N, N},
        Sx::GenericMPSTensor{S, N},
        x0::GenericMPSTensor{S, N}; allocator = DefaultAllocator(), kwargs...
    ) where {T, S, N}
    @assert N >= 2
    pR = (codomainind(Rx), domainind(Rx))
    pX = ((1, (3:(N + 1))...), (2,))
    pRX = ((1, N + 1, (2:(N - 1))...), (N,))
    f(x) = tensorcontract(Rx, pR, false, x, pX, false, pRX, One(), DefaultBackend(), allocator)
    x1, info = linsolve(f, Sx, x0, 0, 1; kwargs...)
    return x1, info
end
