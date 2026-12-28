"""
$(TYPEDEF)

CTMRG algorithm assuming a C₄ᵥ-symmetric PEPS, i.e. invariance under 90° spatial rotation and
Hermitian reflection. This requires a single-site unit cell. The projector is obtained from
`eigh` decomposing the Hermitian enlarged corner.

## Fields

$(TYPEDFIELDS)

## Constructors

    C4vCTMRG(; kwargs...)

Construct a C₄ᵥ CTMRG algorithm struct based on keyword arguments.
For a full description, see [`leading_boundary`](@ref). The supported keywords are:

* `tol::Real=$(Defaults.ctmrg_tol)`
* `maxiter::Int=$(Defaults.ctmrg_maxiter)`
* `miniter::Int=$(Defaults.ctmrg_miniter)`
* `verbosity::Int=$(Defaults.ctmrg_verbosity)`
* `trunc::Union{TruncationStrategy,NamedTuple}=(; alg::Symbol=:$(Defaults.trunc))`
* `decomposition_alg::Union{NamedTuple,<:EighAdjoint,<:OrthAdjoint}=(;)`
* `projector_alg::Symbol=:$(Defaults.projector_alg_c4v)`
"""
struct C4vCTMRG{P <: ProjectorAlgorithm} <: CTMRGAlgorithm
    tol::Float64
    maxiter::Int
    miniter::Int
    verbosity::Int
    projector_alg::P
end
function C4vCTMRG(; kwargs...)
    return CTMRGAlgorithm(; alg = :C4vCTMRG, kwargs...)
end
CTMRG_SYMBOLS[:C4vCTMRG] = C4vCTMRG

function check_input(
        ::typeof(leading_boundary), network::InfiniteSquareNetwork, env::C4vCTMRGEnv, alg::C4vCTMRG; atol = 1.0e-10
    )
    # check unit cell size
    length(network) == 1 || throw(ArgumentError("C4v CTMRG is only compatible with single-site unit cells."))
    O = network[1, 1]
    # check for fermionic braiding statistics
    BraidingStyle(sectortype(spacetype(network))) != Bosonic() &&
        throw(ArgumentError("C4v CTMRG is currently only implemented for networks consisting of tensors with bosonic braiding."))
    # check sufficient condition for equality and duality of spaces that we assume
    west_virtualspace(O) == _elementwise_dual(north_virtualspace(O)) ||
        throw(ArgumentError("C4v CTMRG requires south and west virtual space to be the dual of north and east virtual space."))
    # check rotation invariance of the local tensors, with the exact spaceflips we assume
    is_rotation_invariant = try
        _isapprox_localsandwich(O, flip_virtualspace(_rotl90_localsandwich(O), [EAST, WEST]); atol)
    catch
        false # _isapprox_localsandwich errors if the symmetry action changes the spaces (e.g. in case of non self-dual irreps)
    end
    is_rotation_invariant || @warn("The local tensors are not invariant under 90° rotation. In general, C4v CTMRG is not expected to work in this case.")
    # check the hermitian reflection invariance of the local tensors, with the exact spaceflips we assume
    is_herm_reflection_invariant = try
        _isapprox_localsandwich(O, flip_physicalspace(flip_virtualspace(herm_depth(O), [EAST, WEST])); atol)
    catch
        false
    end
    is_herm_reflection_invariant || @warn("The local tensors are not invariant under hermitian reflection. In general, C4v CTMRG is not expected to work in this case.")
    # TODO: check compatibility of network and environment spaces in general?
    return nothing
end

# The corners in C₄ᵥ CTMRG are identical and the four edges are related by
# rotation, so all edges produce the same singular values. `eigh_vals` is about
# as expensive as `svd_vals` on CPU but much cheaper on GPU, and gives effectively
# the same information. For the QR projector, off-diagonal elements are still
# present until CTMRG converges, so we need a fallback for the non-diagonal case.
# gauge fix sign of spectrum such that the eigenvalue of largest magnitude is positive
function corner_spectrum(C::AbstractTensorMap, ::C4vCTMRG)
    S = eigh_vals(C)
    if -minimum(S) > maximum(S)
        for (_, b) in blocks(S)
            b .= .-reverse(b) # spectrum of -C: negated and, to stay ascending, reversed
        end
    end
    return S
end

"""
    convergence_tensors(env::C4vCTMRGEnv, alg::C4vCTMRG) -> (corners, edges)

The corners and edges whose singular values determine convergence.

For C₄ᵥ-symmetric CTMRG, only one corner and one edge are needed since
the corners are identical, and the edges have identical singular values.
"""
convergence_tensors(env::C4vCTMRGEnv, ::C4vCTMRG) =
    (view(env.corners, 1:1, :, :), view(env.edges, 1:1, :, :))

function ctmrg_iteration(network, env::C4vCTMRGEnv, alg::C4vCTMRG, allocator)
    (corner, edge), info = _c4v_iteration(
        network, only(env.corners), env.edges[NORTH], alg, allocator, env.edges[WEST]
    )
    return C4vCTMRGEnv(corner, edge), info
end

"""Update the independent C₄ᵥ corner and north edge, reusing the west edge when available."""
function _c4v_iteration(network, C, E, alg::C4vCTMRG, allocator, Ew = nothing)
    projector_alg = alg.projector_alg
    enlarged_corner = c4v_enlarge(network, C, E, Ew, projector_alg, allocator)
    projector, info = c4v_projector!(enlarged_corner, projector_alg)
    edge′ = c4v_renormalize_edge(network, E, projector, allocator)
    corner′ = c4v_renormalize_corner(edge′, projector, info, projector_alg, allocator)
    return (corner′, edge′), info
end

"""Enlarge a C₄ᵥ corner using the edges stored in a full environment."""
function c4v_enlarge(network, env, alg::ProjectorAlgorithm, allocator)
    return c4v_enlarge(network, env.corners[NORTHWEST], env.edges[NORTH], env.edges[WEST], alg, allocator)
end

"""Report unsupported projector algorithms when enlarging a C₄ᵥ corner."""
function c4v_enlarge(network, C, E, Ew, alg::ProjectorAlgorithm, allocator)
    throw(ArgumentError("Unknown C4v projector algorithm $(typeof(alg))"))
end

"""
Renormalize the single C₄ᵥ edge tensor.
```
        |~~~|-←-E-←-|~~~|
    -←--| P'|   |   | P |--←-
        |~~~|---A---|~~~|
                |
```
"""
function c4v_renormalize_edge(network, edge::CTMRGEdgeTensor, projector, allocator)
    # TODO: possible missing twists for fermions
    new_edge = renormalize_north_edge(edge, projector, projector', network[1, 1], allocator)
    # additional Hermitian projection step for numerical stability
    return normalize(_project_hermitian(new_edge))
end

"""
Renormalize the single C₄ᵥ corner tensor.
```
    C-←-E-←-|~~~|
    |   |   | P |-←-
    E---A---|~~~|
    |   |
    [~P']
    ↓
```

For `C4vEighProjector`, it is already given by truncated eigenvalues of the enlarged corner.

For `C4vQRProjector`, we can use the already calculated QR decomposition
```
                   R--←--
                   ↓
    C-←-E-←-  =  [~P~]
    ↓   |        ↓   |
```
to rewrite the renormalized corner as
```
    R-←-|~~~|
    ↓   | P |-←-
    E′--|~~~|
    ↓
```
which reuses the renormalized edge `E′` (`new_edge`).
(Credit: https://github.com/qiyang-ustc/QRCTM/blob/dd160116c3d7b02076691ceaf0a9833511ae532d/heisenberg.py#L80)
"""
function c4v_renormalize_corner(new_edge::CTMRGEdgeTensor, projector, info, ::C4vEighProjector, allocator)
    return normalize(info.D)
end
function c4v_renormalize_corner(new_edge::CTMRGEdgeTensor, projector, info, ::C4vQRProjector, allocator)
    # TODO: possible missing twists for fermions
    # contract updated edge and R
    edge′ = physical_flip(new_edge)
    ER = edge′ * twistdual(info.R, 1)
    # contract (edge′, R) with projector
    new_corner = contract_edges(ER, projector, allocator)
    new_corner = project_hermitian(new_corner)
    return normalize(new_corner)
end

"""Contract two C4v CTMRG edge tensors into a corner tensor."""
@generated function contract_edges(
        EL::CTMRGEdgeTensor{T, S, N}, ER::CTMRGEdgeTensor{T, S, N}, allocator
    ) where {T, S, N}
    C´_e = tensorexpr(:C´, -1, -2)
    EL_e = tensorexpr(:EL, (-1, (2:N)...), 1)
    ER_e = tensorexpr(:ER, 1:N, -2)
    return macroexpand(@__MODULE__, :(return @tensor allocator = allocator $C´_e := $EL_e * $ER_e))
end

function C4vCTMRGEnv(
        corner::AbstractTensorMap{T, S, 1, 1}, edge::AbstractTensorMap{T′, S, N, 1}
    ) where {T, T′, S, N}
    corners = fill(corner, 1, 1, 1)
    edge_SW = physical_flip(edge)
    edges = reshape([edge, edge, edge_SW, edge_SW], (4, 1, 1))
    return C4vCTMRGEnv(corners, edges)
end

"""
    _c4v_env_pullback(Δenv, corner, edge) -> (Δcorner, Δedge)

Pullback of `C4vCTMRGEnv(corner, edge)`. The corner appears once, and the edge appears as it is in
the north and east edges and flipped in the south and west edges. Entries the cost function did
not touch come back as `nothing` or `AbstractZero` and count as zero.
"""
function _c4v_env_pullback(Δenv, corner, edge)
    _iszero_tangent(Δenv) && return zerovector(corner), zerovector(edge)
    # cotangent of `x` from the entry of `Δs` in direction `dir`, pulled back through `f`
    function entry_tangent(Δs, dir, x, f = identity)
        Δ = _entry_tangent(Δs, dir)
        return isnothing(Δ) ? zerovector(x) : f(Δ)
    end
    ΔC = entry_tangent(Δenv.corners, NORTHWEST, corner)
    ΔE = entry_tangent(Δenv.edges, NORTH, edge) + entry_tangent(Δenv.edges, EAST, edge) +
        entry_tangent(Δenv.edges, SOUTH, edge, _physical_flip_pullback) +
        entry_tangent(Δenv.edges, WEST, edge, _physical_flip_pullback)
    return ΔC, ΔE
end

#
## utility
#

# TODO: re-examine these for fermions

# Adjoint of an edge tensor, but permutes the physical spaces back into the codomain.
# Intuitively, this conjugates a tensor and then reinterprets its 'direction' as an edge tensor.
function _dag(A::AbstractTensorMap{T, S, N, 1}) where {T, S, N}
    return permute(A', _dag_indices(A))
end
# tdst = β * tdst + α * _dag(A)
function _dag!(tdst, A::AbstractTensorMap{T, S, N, 1}, α::Number, β::Number) where {T, S, N}
    return permute!(tdst, A', _dag_indices(A), α, β)
end
_dag_indices(::AbstractTensorMap{T, S, N, 1}) where {T, S, N} = ((1, (3:(N + 1))...), (2,))

function physical_flip(A::AbstractTensorMap{T, S, N, 1}) where {T, S, N}
    return flip(A, 2:N)
end
"""
    _physical_flip_pullback(Δ)

Pullback of `physical_flip`.
"""
function _physical_flip_pullback(Δ::AbstractTensorMap{T, S, N, 1}) where {T, S, N}
    return flip(Δ, 2:N; inv = true)
end

# call it `_project_hermitian` to avoid type piracy with MAK's exported project_hermitian
function _project_hermitian(E::AbstractTensorMap{T, S, N, 1}) where {T, S, N}
    # (E + physical_flip(_dag(E))) / 2, summed and scaled in one step
    E´ = physical_flip(_dag(E))
    return VI.add!!(E´, E, one(T) / 2, one(T) / 2)
end
"""
    _project_hermitian_pullback(Δ)

Pullback of `_project_hermitian`. The map is self-adjoint for abelian sectors, but not in general.
"""
function _project_hermitian_pullback(Δ::AbstractTensorMap{T, S, N, 1}) where {T, S, N}
    # (Δ + _dag(_physical_flip_pullback(Δ))) / 2, with the sum and scaling done by the permutation in `_dag!`
    return _dag!(scale(Δ, one(T) / 2), _physical_flip_pullback(Δ), one(T) / 2, One())
end

#
## environment initialization
#

"""
    initialize_random_c4v_env([f=randn, T=storagetype(state)], state, Venv::ElementarySpace)

Initialize a C₄ᵥ-symmetric `C4vCTMRGEnv` on virtual spaces `Venv` with random entries created
by `f` and scalartype `T`.
"""
function initialize_random_c4v_env(state, Venv::ElementarySpace)
    return initialize_random_c4v_env(randn, storagetype(state), state, Venv)
end
function initialize_random_c4v_env(f, T, state::InfinitePEPS, Venv::ElementarySpace)
    Vpeps = north_virtualspace(state, 1, 1)'
    return initialize_random_c4v_env(f, similarstoragetype(storagetype(state), eltype(T)), Vpeps ⊗ Vpeps', Venv)
end
function initialize_random_c4v_env(f, T, state::InfinitePartitionFunction, Venv::ElementarySpace)
    Vpf = north_virtualspace(state, 1, 1)'
    return initialize_random_c4v_env(f, similarstoragetype(storagetype(state), eltype(T)), Vpf, Venv)
end
function initialize_random_c4v_env(f, T, Vstate::VectorSpace, Venv::ElementarySpace)
    corner₀ = DiagonalTensorMap(f(similarstoragetype(similarstoragetype(T), real(eltype(T))), Venv ← Venv))
    edge₀ = f(T, Venv ⊗ Vstate ← Venv)
    edge₀ = _project_hermitian(edge₀)
    return C4vCTMRGEnv(corner₀, edge₀)
end

"""
    initialize_singlet_c4v_env([T=storagetype(state)], state::InfinitePEPS, Venv::ElementarySpace)

Initialize a C₄ᵥ-symmetric `C4vCTMRGEnv` with a singlet corner of dimension `dim(Venv)` and an
identity edge from `id(T, Venv ⊗ Vpeps)`.
"""
function initialize_singlet_c4v_env(state::InfinitePEPS, Venv::ElementarySpace)
    return initialize_singlet_c4v_env(storagetype(state), state, Venv)
end
function initialize_singlet_c4v_env(T, state::InfinitePEPS, Venv::ElementarySpace)
    Vpeps = north_virtualspace(state, 1, 1)'
    return initialize_singlet_c4v_env(similarstoragetype(storagetype(state), eltype(T)), Vpeps, Venv)
end
function initialize_singlet_c4v_env(T, Vpeps::ElementarySpace, Venv::ElementarySpace)
    realT = similarstoragetype(similarstoragetype(T), real(eltype(T)))
    diag = realT(undef, reduceddim(Venv))
    fill!(diag, 1)
    corner₀ = DiagonalTensorMap(diag, Venv)
    corner₀.data[2:end] .= zero(real(eltype(T)))
    edge₀ = permute(id(T, Venv ⊗ Vpeps), ((1, 2, 4), (3,)))
    return C4vCTMRGEnv(corner₀, edge₀)
end
