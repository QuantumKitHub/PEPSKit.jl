"""
$(TYPEDEF)

Corner transfer-matrix environment with C4v symmetry containing unit-cell arrays of corner and edge tensors.
The last two indices of the arrays correspond to the row and column indices of the unit
cell, which for C4v CTMRG *must* be 1, whereas the first index corresponds to the direction of the corner or edge tensor.
Since the corners are all identical due to the C4v symmetry, the corners array has a first dimension of size 1.
The directions are labeled in clockwise direction, starting from the north edge.

Given arrays of corners `c` and edges `t`, they connect to the network tensors
`P` at site `(r, c)` in the unit cell as:
```
   c[1,r-1,c-1]---t[1,r-1,c]----c[1,r-1,c+1]
   |              |             |
   t[4,r,c-1]-----P[r,c]--------t[2,r,c+1]
   |              |             |
   c[1,r+1,c-1]---t[3,r+1,c]----c[1,r+1,c+1]
```
Here `P` represents an effective local constituent tensor. This can either be a single
rank-4 tensor, a pair of PEPS tensors, or a stack of PEPS-PEPO-PEPS tensors depending on the
network being contracted.

## Fields

$(TYPEDFIELDS)
"""
struct C4vCTMRGEnv{C, T} <: AbstractCTMRGEnv{C, T}
    "1 x 1 x 1 array of corner tensor, kept 3D for compatibility with generic CTMRG methods"
    corners::Array{C, 3}
    "4 x 1 x 1 array of edge tensors, where the first dimension specifies the spatial direction"
    edges::Array{T, 3}
    function C4vCTMRGEnv{C, T}(corners::Array{C, 3}, edges::Array{T, 3}) where {C, T}
        return new{C, T}(corners, edges)
    end
end
function C4vCTMRGEnv(corners::Array{C, 3}, edges::Array{T, 3}) where {C, T}
    foreach(check_environment_virtualspace, edges)
    return C4vCTMRGEnv{C, T}(corners, edges)
end

"""
    C4vCTMRGEnv(
        [f=randn, T=ComplexF64], Ds::A, chis::B
    ) where {A<:AbstractMatrix{<:ProductSpace}, B<:AbstractMatrix{<:ElementarySpace}}

Construct a C4v symmetric CTMRG environment by specifying 1 x 1 matrices of the north virtual
space of the corresponding partition function and the virtual space of the environment. A
single corner and north edge tensor are generated, from which the remaining edges are
obtained by symmetry. The virtual environment spaces for all directions are the same.

The entry of `Ds` corresponds to an effective local space of the partition function, and
can be represented as an `ElementarySpace` (e.g. for the case of a partition function
defined in terms of local rank-4 tensors) or a `ProductSpace` (e.g. for the case of a
network representing overlaps of PEPSs and PEPOs).
"""
function C4vCTMRGEnv(
        f, T, Ds::A, chis::B,
    ) where {
        A <: AbstractMatrix{<:ProductSpace}, B <: AbstractMatrix{<:ElementarySpace},
    }
    # check all of the sizes
    size(Ds) == size(chis) || throw(ArgumentError("Input spaces should have equal sizes."))
    length(Ds) == 1 || throw(ArgumentError("C4v CTMRG only supports trivial unit cells."))

    # All corners are identical, and the remaining edges follow from the north edge
    D, χ = only(Ds), only(chis)
    corner = _corner_tensor(f, T, χ, χ)
    edge = _edge_tensor(f, T, χ, D, χ)
    return C4vCTMRGEnv(normalize(corner), normalize(edge))
end
function C4vCTMRGEnv(D::P, args...; kwargs...) where {P <: Union{Matrix{VectorSpace}, VectorSpace}}
    return C4vCTMRGEnv(randn, ComplexF64, D, args...; kwargs...)
end

"""
    C4vCTMRGEnv(
        [f=randn, T=ComplexF64], D::P, chi::S;
        unitcell::Tuple{Int,Int}=(1, 1),
    ) where {P<:VectorSpace,S<:ElementarySpace}

Construct a C4v-symmetric CTMRG environment by specifying the virtual space of the
corresponding [`InfiniteSquareNetwork`](@ref) and the virtual
space of the environment. The `unitcell` keyword argument must be `(1, 1)`. The virtual
environment spaces for all directions are the same.

The environment virtual spaces for each site correspond to virtual space of the
corresponding edge tensor for each direction.
"""
function C4vCTMRGEnv(
        f, T,
        D::S, chi::ElementarySpace; unitcell::Tuple{Int, Int} = (1, 1),
    ) where {S <: VectorSpace}
    return C4vCTMRGEnv(
        f, T,
        first(_fill_edge_physical_spaces(D; unitcell)),
        first(_fill_environment_virtual_spaces(chi; unitcell)),
    )
end

"""
    C4vCTMRGEnv(
        [f=randn, T=ComplexF64], network::InfiniteSquareNetwork, chis::A
    ) where {A<:Union{AbstractMatrix{<:ElementarySpace}, ElementarySpace}}

Construct a C4v-symmetric CTMRG environment by specifying a corresponding
[`InfiniteSquareNetwork`](@ref), and the virtual space of the environment.
The virtual space can either be specified as a 1 x 1 matrix of `ElementarySpace`s,
or as an individual `ElementarySpace`. The virtual spaces for all directions are the same.

The environment virtual spaces for each site correspond to the virtual space
of the corresponding edge tensor for each direction.
"""
function C4vCTMRGEnv(f, T, network::InfiniteSquareNetwork, chis)
    Ds = _north_edge_physical_spaces(network)
    chis = first(_fill_environment_virtual_spaces(chis; unitcell = size(network)))
    return C4vCTMRGEnv(f, similarstoragetype(storagetype(network), eltype(T)), Ds, chis)
end
function C4vCTMRGEnv(network::InfiniteSquareNetwork{O}, chis) where {O}
    return C4vCTMRGEnv(randn, storagetype(O), network, chis)
end
function C4vCTMRGEnv(network::Union{<:InfinitePartitionFunction, <:InfinitePEPS}, chis)
    return C4vCTMRGEnv(randn, storagetype(network), network, chis)
end

# allow constructing environments for implicitly defined contractible networks
function C4vCTMRGEnv(f, T, state::Union{InfinitePartitionFunction, InfinitePEPS}, args...)
    return C4vCTMRGEnv(f, similarstoragetype(eltype(state), eltype(T)), InfiniteSquareNetwork(state), args...)
end

# copy-like constructor
C4vCTMRGEnv(env::C4vCTMRGEnv) = C4vCTMRGEnv(env.corners, env.edges)

@non_differentiable C4vCTMRGEnv(state::Union{InfinitePartitionFunction, InfinitePEPS}, args...)

function VI.zerovector(env::C4vCTMRGEnv, ::Type{S}) where {S <: Number}
    # Krylov restarts must preserve real corners when the edges are complex.
    return _map_env(S === scalartype(env) ? zerovector : Base.Fix2(zerovector, S), env)
end
