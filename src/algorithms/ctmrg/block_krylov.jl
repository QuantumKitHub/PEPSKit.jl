"""
    BlockKrylov(env; tol = nothing, maxiter = 4)

Warm-start fixed-space C₄ᵥ eigenprojectors or simultaneous half-infinite SVDs.
Pass as `fwd_alg` to `EighAdjoint` or `SVDAdjoint` and reuse the algorithm with its returned environment.
Use a separate instance for each independent trajectory.
The relative residual tolerance `tol` applies to both CTMRG and the fixed-point sweep.
By default it follows the effective CTMRG tolerance, including changes during optimization.
Cold starts and unconverged Ritz pairs fall back to dense factorization.
"""
struct BlockKrylov{T}
    starts::Array{Union{Nothing, T}, 3}
    bond::NTuple{3, Int}
    tol::Union{Nothing, Float64}
    maxiter::Int
end
function BlockKrylov(env::AbstractCTMRGEnv{C, T}; tol = nothing, maxiter = 4) where {C, T}
    (isnothing(tol) || (isfinite(tol) && tol > 0)) && maxiter > 0 ||
        throw(ArgumentError("BlockKrylov requires positive tol and maxiter"))
    starts = Array{Union{Nothing, T}}(nothing, size(env.corners))
    return BlockKrylov{T}(starts, (1, 1, 1), tol, maxiter)
end
_default_eigh_rrule_alg(::BlockKrylov) = :TruncPullback
_default_svd_rrule_alg(::BlockKrylov) = :TruncPullback

const BlockHalfProjector = HalfInfiniteProjector{<:SVDAdjoint{<:BlockKrylov}}
const BlockEighProjector = C4vEighProjector{<:EighAdjoint{<:BlockKrylov}}

const BlockCTMRG = Union{C4vCTMRG{<:BlockEighProjector}, SimultaneousCTMRG{<:BlockHalfProjector}}

"""Resolve an automatic residual tolerance without changing the caller's settings."""
_resolve_block_tol(alg) = alg
function _resolve_block_tol(alg::BlockCTMRG)
    isnothing(alg.projector_alg.decomposition_alg.fwd_alg.tol) || return alg
    return @set alg.projector_alg.decomposition_alg.fwd_alg.tol = alg.tol
end

"""Bind each simultaneous projector to its own starting subspace, including in the FP sweep."""
function decomposition_algorithm(alg::BlockHalfProjector, co::NTuple{3, Int}, co′::NTuple{3, Int})
    decomp = decomposition_algorithm(alg, truncation_strategy(alg.trunc, co[1], co′[2], co′[3]))
    return @set decomp.fwd_alg.alg.bond = co
end

"""Apply the operator to just the new basis columns."""
_block_product(::typeof(eigh_trunc_no_error), A, Q) = A * Q
_block_product(::typeof(svd_trunc_no_error), A, Q) = Q' * A

"""Find the retained Ritz pairs and the residual block for the next Krylov expansion."""
function _ritz(::typeof(eigh_trunc_no_error), A, Q, AQ, trunc)
    full = eigh_full!(project_hermitian!(Q' * AQ))
    (D, W), kept = truncate(eigh_trunc!, full, trunc)
    V = Q * W
    return (D, V), mul!(V * D, AQ, W, 1, -1), _ritz_gap!(full[1], D, kept)
end
"""Project the SVD from the left and expand with its left residual."""
function _ritz(::typeof(svd_trunc_no_error), A, Q, QA, trunc)
    full = svd_compact(QA)
    (W, S, V), kept = truncate(svd_trunc!, full, trunc)
    U = Q * W
    return (U, S, V), mul!(U * S, A, V', 1, -1), _ritz_gap!(full[2], S, kept)
end

"""Estimate the cutoff separation using the discarded part of the owned projected spectrum."""
function _ritz_gap!(full, spectrum, kept)
    gap = scalartype(spectrum)(Inf)
    for (c, s) in blocks(spectrum)
        isempty(s) && continue
        d = diagview(block(full, c))
        length(d) == size(s, 1) && continue
        d[kept[c]] .= zero(eltype(d))
        gap = min(gap, minimum(abs, diagview(s)) - maximum(abs, d))
    end
    return gap
end

"""Bound the omitted modes in each sector whose initial Ritz residual is at roundoff."""
function _dominant_frame(A, spectrum, R, roundoff)
    for (c, s) in blocks(spectrum)
        isempty(s) && continue
        norm(block(R, c)) > sqrt(size(s, 1)) * roundoff && continue
        # The Frobenius norm of the complement bounds its largest singular value.
        a = norm(block(A, c))
        d = diagview(s)
        hypot(norm(d), minimum(abs, d)) > a + eps(a) || return false
    end
    return true
end

"""Try a compatible right frame, leaving dense fallback to the caller."""
function _warm_solve(solve::F, A, start, trunc, tol, maxiter, scale = norm(A)) where {F}
    # An independent probe in each retained sector can discover newly dominant modes.
    W = spacetype(A)(c => 1 for c in sectors(trunc.space))
    probes = randn(storagetype(A), domain(A) ← W)
    Q = first(left_orth!(A * catdomain(start, probes)))
    B = _block_product(solve, A, Q)
    threshold = tol * scale
    for k in 1:maxiter
        result, R, gap = _ritz(solve, A, Q, B, trunc)
        residual = norm(R)
        rootdim = sqrt(dim(domain(R)))
        # An invariant sector cannot expand, even when other sectors still need work.
        if k == 1 && (residual ≤ rootdim * eps(scale) || length(blocks(R)) > 1)
            spectrum = solve === eigh_trunc_no_error ? result[1] : result[2]
            _dominant_frame(A, spectrum, R, eps(scale)) || return nothing
        end
        residual ≤ threshold && gap > max(residual, eps(scale)) && return result
        k == maxiter && break

        # Twice project out Q before taking a rank-revealing basis of the residual.
        # The omitted singular directions together cost at most the residual budget.
        for _ in 1:2
            mul!(R, Q, Q' * R, -1, 1)
        end
        atol = max(eps(scale), threshold / rootdim)
        extra = first(left_orth!(R; trunc = trunctol(; atol)))
        added = dim(domain(extra))
        (iszero(added) || dim(domain(Q)) + added ≥ dim(codomain(A))) && break
        Q = catdomain(Q, extra)
        append = solve === eigh_trunc_no_error ? catdomain : catcodomain
        B = append(B, _block_product(solve, A, extra))
    end
    return nothing
end

"""Fall back to dense factorization for cold, incompatible or unconverged starts."""
function _block_solve(solve::F, A, alg, scale = norm(A)) where {F}
    d, trunc = alg.alg, alg.trunc
    start = d.starts[d.bond...]
    if start !== nothing && trunc isa TruncationSpace && trunc.by === abs && trunc.rev &&
            space(start) == (domain(A) ← trunc.space)
        result = _warm_solve(solve, A, start, trunc, something(d.tol, 1.0e-12), d.maxiter, scale)
        isnothing(result) || return result
    end
    return solve(A; trunc)
end

MatrixAlgebraKit.eigh_trunc_no_error!(A, alg::TruncatedAlgorithm{<:BlockKrylov}) =
    _block_solve(eigh_trunc_no_error, A, alg)
MatrixAlgebraKit.svd_trunc_no_error!(A, alg::TruncatedAlgorithm{<:BlockKrylov}) =
    _block_solve(svd_trunc_no_error, A, alg)

"""
Use orthogonality of the Ritz reconstruction and the remainder to avoid a full product.
Reconstruct explicitly when subtraction would lose more than half the significant digits.
"""
function _block_error(A, U, S, Vh, scale)
    kept = norm(S)
    if scale - kept > sqrt(eps(typeof(scale))) * scale
        return scale * sqrt(((scale - kept) / scale) * (1 + kept / scale))
    end
    return norm(mul!(copy(A), U * S, Vh, -1, 1))
end

function MatrixAlgebraKit.eigh_trunc!(A, alg::TruncatedAlgorithm{<:BlockKrylov})
    scale = norm(A)
    D, V = _block_solve(eigh_trunc_no_error, A, alg, scale)
    return D, V, _block_error(A, V, D, V', scale)
end
function MatrixAlgebraKit.svd_trunc!(A, alg::TruncatedAlgorithm{<:BlockKrylov})
    scale = norm(A)
    U, S, V = _block_solve(svd_trunc_no_error, A, alg, scale)
    return U, S, V, _block_error(A, U, S, V, scale)
end

"""Transport the right subspace on its outer environment leg into the new gauge."""
function _transport_start(V, rotation)
    p = ((1,), (numind(V), reverse(2:numout(V))...))
    invp = ((1, reverse(3:numind(V))...), (2,))
    return transpose(rotation * transpose(V, p), invp)
end

"""Refresh starts after all bonds have finished so that projector evaluation is read-only."""
_update_starts!(alg, info, env, prev, allocator) = nothing
@non_differentiable _update_starts!(args...)
function _update_starts!(alg::BlockCTMRG, info, env, prev, allocator)
    starts = alg.projector_alg.decomposition_alg.fwd_alg.starts
    V = env isa C4vCTMRGEnv ? fill(info.V, 1, 1, 1) : map(v -> copy(v'), info.V)
    size(starts) == size(V) || throw(DimensionMismatch("BlockKrylov requires the original unit cell"))
    if any(i -> space(env.edges[i]) != space(prev.edges[i]), eachindex(env.edges))
        fill!(starts, nothing)
        return nothing
    end
    rotations = if any(i -> isnothing(starts[i]) || space(starts[i]) != space(V[i]), eachindex(starts))
        gauges = compute_bond_gauges(env, prev, ScramblingEnvGauge(), allocator)
        map(CartesianIndices(V)) do I
            σ = copy(_incoming_gauge(gauges, I)')
            return scalartype(V[I]) <: Real ? project_isometric(real(σ)) : σ
        end
    else
        # The polar factors align whole retained subspaces, including degenerate multiplets.
        map((v, q) -> project_isometric(v' * q), V, starts)
    end
    dims = size(starts)[2:3]
    for I in CartesianIndices(V)
        # The outer leg of the right singular vectors belongs to the next corner's upper edge.
        J = env isa C4vCTMRGEnv ? Tuple(I) : _above(_next_coordinate(Tuple(I), dims...), dims...)
        starts[I] = _transport_start(V[I], rotations[J...])
    end
    return nothing
end
