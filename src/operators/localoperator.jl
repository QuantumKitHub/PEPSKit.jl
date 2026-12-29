# Hamiltonian consisting of local terms
# -------------------------------------
"""
$(TYPEDEF)

A sum of local operators acting on a lattice.
The lattice is stored as a matrix of vector spaces, and the terms are stored as a `Dict` of indices mapping to operators.

## Fields

$(TYPEDFIELDS)
- `lattice::Matrix{S}`: The lattice on which the operator acts.
- `terms::Dict{Vector{CartesianIndex{2}}, O}`: The terms of the operator, mapping coordinates to operators

## Constructors

    LocalOperator(lattice::Matrix{S}, terms::Pair...)
    LocalOperator{T, S}(lattice::Matrix{S}, terms::T) where {T,S}

## Examples

```julia
lattice = fill(ℂ^2, 1, 1) # single-site unitcell
O1 = LocalOperator(lattice, [(1, 1),] => σx, [(1, 1), (1, 2)] => σx ⊗ σx, [(1, 1), (2, 1)] => σx ⊗ σx)
```
"""
struct LocalOperator{O, S}
    "lattice of physical spaces on which the gates act"
    lattice::Matrix{S}

    "list of `sites => term` pairs that make up the operator"
    terms::Dict{Vector{CartesianIndex{2}}, O}

    LocalOperator{O, S}(lattice::Matrix{S}) where {O, S} =
        new{O, S}(lattice, Dict{Vector{CartesianIndex{2}}, O}())
end

LocalOperator{O}(lattice::Matrix{<:ElementarySpace}) where {O} =
    LocalOperator{O, eltype(lattice)}(lattice)
LocalOperator{O}(lattice, terms::Pair...) where {O} = LocalOperator{O}(lattice, terms)

function LocalOperator{O}(lattice, terms) where {O}
    operator = LocalOperator{O}(lattice)
    for (inds, term) in terms
        add_term!(operator, inds, term)
    end
    return operator
end

"""
Narrowest element type that holds every term.
"""
function _term_eltype(terms)
    T = Union{}
    for (_, term) in terms
        T = typejoin(T, typeof(term))
    end
    return T === Union{} ? Any : T
end

# `terms` may be a generator (`real`, `imag` and `*` build one), so collect before the
# two passes over it. Factor scalars are promoted first so that the element type is inferred
# from the terms as they will be stored, not from their (possibly wider) inputs.
function LocalOperator(lattice, terms)
    collected = [inds => _promote_term_scalars(term) for (inds, term) in terms]
    return LocalOperator{_term_eltype(collected)}(lattice, collected)
end
LocalOperator(lattice, terms::Pair...) = LocalOperator(lattice, terms)

"""
Promote tensor factors to a common scalar type, reusing vectors whose element type already specifies one.
"""
_promote_term_scalars(term) = term
_promote_term_scalars(term::AbstractVector{<:AbstractTensorMap{T}}) where {T <: Number} = term
function _promote_term_scalars(term::AbstractVector)
    isempty(term) && return term # left for `add_term!` to reject
    T = promote_type(map(scalartype, term)...)
    return map(t -> scalartype(t) === T ? t : VI.scale(t, one(T)), term)
end

"""
Return the tensor factors of a dense or factored local term.
"""
_term_tensors(term::AbstractTensorMap) = (term,)
_term_tensors(term::AbstractVector{<:AbstractTensorMap}) = term

function TensorKit.storagetype(lo::LocalOperator)
    T = scalartype(lo)
    tensors = Iterators.flatten(Iterators.map(_term_tensors, values(lo.terms)))
    return mapreduce(t -> similarstoragetype(t, T), TensorKit.promote_storagetype, tensors)
end

"""
    checklattice(Bool, args...)
    checklattice(args...)

Helper function for checking lattice compatibility. The first version returns a boolean,
while the second version throws an error if the lattices do not match.
"""
function checklattice(args...)
    return checklattice(Bool, args...) || throw(ArgumentError("Lattice mismatch."))
end
checklattice(::Type{Bool}, arg) = true
function checklattice(::Type{Bool}, arg1, arg2, args...)
    return checklattice(Bool, arg1, arg2) && checklattice(Bool, arg2, args...)
end
function checklattice(::Type{Bool}, H1::LocalOperator, H2::LocalOperator)
    return physicalspace(H1) == physicalspace(H2)
end
function checklattice(::Type{Bool}, peps::InfinitePEPS, O::LocalOperator)
    return physicalspace(peps) == physicalspace(O)
end
function checklattice(::Type{Bool}, H::LocalOperator, peps::InfinitePEPS)
    return checklattice(Bool, peps, H)
end
function checklattice(::Type{Bool}, pepo::InfinitePEPO, O::LocalOperator)
    return size(pepo, 3) == 1 && physicalspace(pepo) == physicalspace(O)
end
function checklattice(::Type{Bool}, O::LocalOperator, pepo::InfinitePEPO)
    return checklattice(Bool, pepo, O)
end
@non_differentiable checklattice(args...)

function Base.similar(operator::LocalOperator, lattice::Matrix{<:ElementarySpace})
    return similar(operator, eltype(operator), lattice)
end
function Base.similar(
        operator::LocalOperator, ::Type{O} = eltype(operator), lattice::Matrix{<:ElementarySpace} = physicalspace(operator)
    ) where {O}
    return LocalOperator{O}(lattice)
end

function Base.repeat(operator::LocalOperator, m::Int, n::Int)
    operator_repeated = similar(operator, repeat(physicalspace(operator), m, n))
    for i in 1:m, j in 1:n
        offset = CartesianIndex((i - 1) * size(operator, 1), (j - 1) * size(operator, 2))
        for (inds, term) in operator.terms
            add_term!(operator_repeated, inds .+ offset, term)
        end
    end
    return operator_repeated
end

"""
    physicalspace(O::LocalOperator)

Return lattice of physical spaces on which the `LocalOperator` is defined.
"""
physicalspace(O::LocalOperator) = O.lattice
Base.@propagate_inbounds physicalspace(O::LocalOperator, I...) =
    periodic_getindex(O, O.lattice, I)

Base.size(O::LocalOperator, args...) = size(physicalspace(O), args...)
Base.eltype(::Type{LocalOperator{O, S}}) where {O, S} = O

# Real and imaginary part
# -----------------------
function Base.real(O::LocalOperator)
    any(term -> term isa MPOTerm, values(O.terms)) &&
        throw(ArgumentError("Taking the real part is not implemented for MPO or tensor product terms."))
    return LocalOperator(O.lattice, (sites => real(op) for (sites, op) in O.terms)...)
end
function Base.imag(O::LocalOperator)
    any(term -> term isa MPOTerm, values(O.terms)) &&
        throw(ArgumentError("Taking the imaginary part is not implemented for MPO or tensor product terms."))
    return LocalOperator(O.lattice, (sites => imag(op) for (sites, op) in O.terms)...)
end

# Linear Algebra
# --------------
"""
Scale a single term of a [`LocalOperator`](@ref) by `α`.

An [`MPOTerm`](@ref), including a [`TensorProductTerm`](@ref), is scaled by scaling its first
factor only - scaling the whole container would scale every factor and give `α^N`.
"""
function _scale_local_term end
Base.:*(α::Number, O::LocalOperator) = LocalOperator(
    physicalspace(O), inds => _scale_local_term(operator, α) for (inds, operator) in O.terms
)
Base.:*(O::LocalOperator, α::Number) = α * O

Base.:/(O::LocalOperator, α::Number) = O * inv(α)
Base.:\(α::Number, O::LocalOperator) = inv(α) * O

"""
Accumulate dense terms while rejecting addition involving an MPO or tensor product at the same sites.
"""
function _add_local_terms(term1, term2)
    (term1 isa MPOTerm || term2 isa MPOTerm) &&
        throw(ArgumentError("Accumulating terms with the same sites is not implemented for MPO or tensor product terms."))
    return VI.add(term1, term2)
end

function Base.:+(O1::LocalOperator, O2::LocalOperator)
    checklattice(O1, O2)
    return LocalOperator(physicalspace(O1), mergewith(_add_local_terms, O1.terms, O2.terms))
end

Base.:-(O::LocalOperator) = -1 * O
Base.:-(O1::LocalOperator, O2::LocalOperator) = O1 + (-O2)

# VectorInterface
# ---------------

# Terms in a LocalOperator may have different scalar types. Return their promoted scalar type.
# A term is either a tensor or a container of factors sharing one scalar type, and `scalartype` resolves both.
function VI.scalartype(operator::LocalOperator)
    return promote_type((scalartype(term) for term in values(operator.terms))...)
end

# Equivalence
# -----------

Base.:(==)(O₁::LocalOperator, O₂::LocalOperator) =
    physicalspace(O₁) == physicalspace(O₂) && O₁.terms == O₂.terms

# Rotation
# ----------------------

# rotation of a lattice site
# (copy logic from Base.rotl90, Base.rotr90, Base.rot180)
function siterotl90(site::CartesianIndex{2}, unitcell::NTuple{2, Int})
    return CartesianIndex(unitcell[2] + 1 - site[2], site[1])
end
function siterotr90(site::CartesianIndex{2}, unitcell::NTuple{2, Int})
    return CartesianIndex(site[2], unitcell[1] + 1 - site[1])
end
function siterot180(site::CartesianIndex{2}, unitcell::NTuple{2, Int})
    return CartesianIndex(unitcell[1] + 1 - site[1], unitcell[2] + 1 - site[2])
end

function Base.rotr90(H::LocalOperator)
    Hsize = size(H)
    lattice2 = rotr90(physicalspace(H))
    terms2 = (siterotr90.(inds, Ref(Hsize)) => term for (inds, term) in H.terms)
    return LocalOperator(lattice2, terms2)
end
function Base.rotl90(H::LocalOperator)
    Hsize = size(H)
    lattice2 = rotl90(physicalspace(H))
    terms2 = (siterotl90.(inds, Ref(Hsize)) => term for (inds, term) in H.terms)
    return LocalOperator(lattice2, terms2)
end
function Base.rot180(H::LocalOperator)
    Hsize = size(H)
    lattice2 = rot180(physicalspace(H))
    terms2 = (siterot180.(inds, Ref(Hsize)) => term for (inds, term) in H.terms)
    return LocalOperator(lattice2, terms2)
end

# Charge shifting
# ---------------
TensorKit.spacetype(::Type{<:LocalOperator{<:Any, S}}) where {S} = S

"""
Fuse auxiliary charges into the physical spaces of a term in `LocalOperator`.
"""
function _fuse_charge end

"""
    add_physical_charge(H::LocalOperator, charges::AbstractMatrix{<:Sector})

Change the spaces of a `LocalOperator` by fusing in an auxiliary charge into the domain of
the operator on every site, according to a given matrix of 'auxiliary' physical charges.
"""
function MPSKit.add_physical_charge(H::LocalOperator, charges::AbstractMatrix{<:Sector})
    size(H) == size(charges) ||
        throw(ArgumentError("Incompatible lattice and auxiliary charge sizes"))
    sectortype(H) === eltype(charges) ||
        throw(SectorMismatch("Incompatible lattice and auxiliary charge sizes"))

    # auxiliary spaces will be fused into codomain, so need to dualize the space to fuse
    # the charge into the domain as desired
    dual_charges = map(dual, charges)
    periodic_charges = PeriodicArray(dual_charges)

    # new physical spaces
    Pspaces = map(physicalspace(H), dual_charges) do P, charge
        return fuse(P, spacetype(H)(charge => 1))
    end

    return LocalOperator(
        Pspaces,
        inds => _fuse_charge(op, Tuple(map(Base.Fix1(getindex, periodic_charges), inds))) for (inds, op) in H.terms
    )
end
