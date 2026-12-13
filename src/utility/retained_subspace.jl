"""
Transport the retained subspaces during a CTMRG sweep with a full matrix cotangent for the compressed core.
Only the relative rotation of the left and right SVD frames is fixed by the core.
The common rotation is a gauge freedom, so no inverse gaps within the retained spectrum are needed.
"""
struct RetainedSubspace{A}
    alg::A
end

"""Store a diagonal spectrum in the input scalar type so its tangent can be a full matrix."""
_dense_core(A, D) = copy!(similar(A, space(D)), D)

function MatrixAlgebraKit.eigh_trunc!(A::TensorMap, alg::EighAdjoint{F, <:RetainedSubspace}) where {F}
    D, U, err = eigh_trunc!(A, alg.fwd_alg)
    return _dense_core(A, D), U, err
end
function MatrixAlgebraKit.svd_trunc!(A::TensorMap, alg::SVDAdjoint{F, <:RetainedSubspace}) where {F}
    U, S, Vh, err = svd_trunc!(A, alg.fwd_alg)
    return U, _dense_core(A, S), Vh, err
end

"""Sum the complementary Sylvester series by doubling."""
function _smith_frames(source, residual, weights, atol)
    (isempty(source) || all(iszero, weights)) && return source
    return MatrixAlgebraKit.accelerative_smith_iteration!(
        source, similar(source), copy(residual), copy(weights), atol, 100
    )
end

# The frame adjoints obey X S - R Y = ΔU⊥ and Y S - R′ X = ΔV⊥.
# Here w is the diagonal of S⁻¹ and left and right are the right-hand sides multiplied by S⁻¹.
"""Solve the two SVD frame equations on the smaller side by Smith iteration."""
function _coupled_frames(R, w, left, right, solver::TruncPullback)
    if size(R, 1) > size(R, 2)
        y, x = _coupled_frames(R', w, right, left, solver)
        return x, y
    end
    x = _smith_frames(left + (R * right) .* transpose(w), R * R', w .^ 2, solver.degeneracy_atol)
    return x, right + (R' * x) .* transpose(w)
end

"""Solve the same complementary equations with the selected Krylov algorithm."""
function _coupled_frames(R, w, left, right, solver::Union{GMRES, BiCGStab, Arnoldi})
    action((x, y)) = ((R * y) .* transpose(w), (R' * x) .* transpose(w))
    source = (left, right)
    return _solve_fixedpoint(action, source, zerovector(source), solver)
end

"""Overwrite the supplied matrix with its discarded part and cache the inverse retained spectrum."""
function _frame_operator!(A, U, S, Vh)
    weights = similar(S)
    weights.data .= _support_inv.(S.data)
    return mul!(A, U * S, Vh, -1, 1), weights
end

"""Prepare the complementary Sylvester equation using only the retained eigenpairs."""
function _frame_rule(A, alg::EighAdjoint{F, <:TruncPullback}) where {F}
    D, U, err = eigh_trunc(A, alg)
    residual, weights = _frame_operator!(copy!(similar(A, space(A)), A), U, D, U')
    function frame_back(dU)
        dU isa AbstractZero && return dU
        X = similar(U)
        for c in blocksectors(D)
            u = block(U, c)
            w = diagview(block(weights, c))
            source = (block(dU, c) - u * (u' * block(dU, c))) .* transpose(w)
            x = _smith_frames(source, block(residual, c), w, alg.rrule_alg.degeneracy_atol)
            copyto!(block(X, c), x)
        end
        return X
    end
    return (D, U, err), frame_back
end

"""Prepare the coupled complementary equations using only the retained singular triplets."""
function _frame_rule(A, alg::SVDAdjoint)
    U, S, Vh, err = svd_trunc(A, alg)
    residual, weights = _frame_operator!(copy!(similar(A, space(A)), A), U, S, Vh)
    solver = _svd_frame_solver(alg.rrule_alg, S)
    function frame_back(dU, dVh, Cu, Cv)
        dU isa AbstractZero && dVh isa AbstractZero && return dU, dVh
        X, Yh = similar(U), similar(Vh)
        for c in blocksectors(S)
            u, vh = block(U, c), block(Vh, c)
            w = diagview(block(weights, c))
            left = dU isa AbstractZero ? zero(u) : (block(dU, c) - u * block(Cu, c)) .* transpose(w)
            right = dVh isa AbstractZero ? zero(vh') : (block(dVh, c)' - vh' * block(Cv, c)) .* transpose(w)
            x, y = _coupled_frames(block(residual, c), w, left, right, solver)
            copyto!(block(X, c), x)
            copyto!(block(Yh, c), y')
        end
        return X, Yh
    end
    return (U, S, Vh, err), frame_back
end

"""Take the reciprocal on the nonzero support of a retained spectrum."""
_support_inv(s) = iszero(s) ? zero(s) : inv(s)

"""Find the discarded columns in a sector, including nonconsecutive choices for signed eigenvalues."""
function _discarded_indices(d, kept)
    discarded = similar(d, Bool)
    fill!(discarded, true)
    discarded[kept] .= false
    return findall(discarded)
end

"""Cache the reciprocal differences or sums between discarded and retained modes."""
function _cross_gaps(d, s, atol, sign)
    return broadcast(d, transpose(s)) do di, sj
        gap = sj + sign * di
        return abs(gap) > atol ? inv(gap) : zero(gap)
    end
end

"""Solve the Hermitian frame equation in the cached full eigenbasis."""
function _frame_rule(A, alg::EighAdjoint{F, <:FullPullback}) where {F}
    (D, Q), (B, U), inds, err = _split_full(A, alg)
    cache = map(collect(blocksectors(B))) do c
        d, s = diagview(block(D, c)), diagview(block(B, c))
        drop = _discarded_indices(d, inds[c])
        gap = _cross_gaps(d[drop], s, alg.rrule_alg.degeneracy_atol, -1)
        return (c, block(Q, c)[:, drop], gap)
    end
    function frame_back(dU)
        dU isa AbstractZero && return dU
        X = similar(U)
        for (c, q, gap) in cache
            a = q' * block(dU, c)
            a .*= gap
            mul!(block(X, c), q, a)
        end
        return X
    end
    return (B, U, err), frame_back
end

"""Solve the coupled left/right frame equations in the cached compact singular bases."""
function _frame_rule(A, alg::SVDAdjoint{F, <:FullPullback}) where {F}
    (L, D, Rh), (U, S, Vh), inds, err = _split_full(A, alg)
    cache = map(collect(blocksectors(S))) do c
        d, s = diagview(block(D, c)), diagview(block(S, c))
        drop = _discarded_indices(d, inds[c])
        discarded = d[drop]
        gap(sign) = _cross_gaps(discarded, s, alg.rrule_alg.degeneracy_atol, sign)
        return (c, block(L, c)[:, drop], block(Rh, c)[drop, :], gap(-1), gap(1))
    end
    function frame_back(dU, dVh, Cu, Cv)
        dU isa AbstractZero && dVh isa AbstractZero && return dU, dVh
        X, Yh = similar(U), similar(Vh)
        for (c, l, rh, minus, plus) in cache
            u, vh = block(U, c), block(Vh, c)
            du = dU isa AbstractZero ? zero(u) : block(dU, c)
            dv = dVh isa AbstractZero ? zero(vh') : block(dVh, c)'
            a, b = l' * du, rh * dv
            x, yh = block(X, c), block(Yh, c)
            # A rectangular compact SVD leaves a null space on its longer side.
            left_null = size(u, 1) > size(vh, 2) && !(dU isa AbstractZero)
            right_null = size(vh, 2) > size(u, 1) && !(dVh isa AbstractZero)
            if left_null
                x .= (du - u * block(Cu, c) - l * a) .* transpose(_support_inv.(diagview(block(S, c))))
            elseif right_null
                yh .= _support_inv.(diagview(block(S, c))) .* (dv - vh' * block(Cv, c) - rh' * b)'
            end
            # In the discarded basis the sum and difference of the two equations decouple.
            sum_part = @. minus * (a + b) / 2
            @. b = plus * (a - b) / 2
            @. a = sum_part + b
            @. b = sum_part - b
            mul!(x, l, a, true, left_null)
            mul!(yh, b', rh, true, right_null)
        end
        return X, Yh
    end
    return (U, S, Vh, err), frame_back
end

"""Solve the frame adjoint locally at each pullback."""
function _standalone_frames(A, alg)
    result, back = _frame_rule(A, alg)
    frames(_, _, ds...) = (back(ds...), nothing)
    return result, frames, nothing
end

# The augmented sweep owns A and uses its storage for the residual.
# Its caller already has the forward truncation error, so avoid reconstructing A twice.
"""Use the standalone adjoint for decompositions without an auxiliary frame equation."""
_augmented_frames(A, alg) = _standalone_frames(A, alg)

"""Project a frame seed onto the orthogonal complement without modifying the seed."""
_frame_source(dU, U, overlap) = mul!(copy(dU), U, overlap, -1, 1)

"""
Eliminate the left frame from ``X S = L + R Y`` and ``Y S = M + R^† X`` in one application of the outer operator.
The right frame equation returns ``M + R^† X`` in the units of ``Y S``.
Use the owned projected seeds `L` and `M` as workspace and skip the right equation in the final state pullback.
"""
function _coupled_step!(Y, R, weights, L, M)
    X = rmul!(mul!(L, R, Y, true, true), weights)
    isnothing(M) && return X, Y, nothing
    next = mul!(M, R', X, true, true)
    return X, mul!(Y, next, weights), next
end

"""
Use the Hermitian specialization of the coupled frame equations with equal left and right sources.
Since ``R = R^†``, the two frames coincide at the solution whenever the retained and discarded magnitudes are separated.
Their common value solves ``Y D = (I - U U^†) ΔU + R Y`` even for signed eigenvalues.
"""
function _augmented_frames(A, alg::EighAdjoint{F, TruncPullback}) where {F}
    D, U = eigh_trunc_no_error(A, alg.fwd_alg)
    residual, weights = _frame_operator!(A, U, D, U')
    function back(Z, ::Val{update}, dU) where {update}
        Y = Z * weights
        update || return Y, nothing
        source = _frame_source(dU, U, U' * dU)
        _, frame, next = _coupled_step!(Y, residual, weights, copy(source), source)
        return frame, next
    end
    return (D, U, nothing), back, zero(U)
end

"""
Approximate the inverse of ``Z ↦ Z - R^† R Z S^{-2}`` by the identity plus a cached low-rank correction.
In each sector, seed subspace iteration with the rows of ``R`` of largest norm, one per retained singular value.
"""
function _svd_frame_correction(R, weights, Vh)
    V = similar(Vh)
    factors = similar(R, real(scalartype(R)), space(weights))
    for c in blocksectors(weights)
        r, w = block(R, c), diagview(block(weights, c))
        rows = sortperm(vec(sum(abs2, r; dims = 2)); rev = true)[1:length(w)]
        Q, _ = qr_compact!(copy(r[rows, :]'))
        # Two passes of r' * r weight the seed modes by σ⁴, emphasizing discarded modes near the cutoff.
        # This fixed budget balances preconditioner setup cost against outer Krylov iterations.
        for _ in 1:2
            Q, _ = qr_compact!(r' * (r * Q))
        end
        _, D, Vt = svd_compact!(r * Q)
        mul!(block(V, c), Vt, Q')
        # Each captured mode needs a factor 1 / (1 - q), including the identity.
        q = abs2.(diagview(D) .* transpose(w))
        maximum(q) < 1 || throw(ArgumentError("No spectral gap at the SVD cutoff in sector $c."))
        block(factors, c) .= q ./ (1 .- q)
    end
    return Z -> V' * _elementwise_mult(V * Z, factors)
end

"""Right-precondition the scaled singular frame in the outer Krylov solve for a truncated SVD."""
function _augmented_frames(A, alg::SVDAdjoint{F, TruncPullback}) where {F}
    U, S, Vh = svd_trunc_no_error(A, alg.fwd_alg)
    residual, weights = _frame_operator!(A, U, S, Vh)
    correction = _svd_frame_correction(residual, weights, Vh)
    function back(Z, ::Val{update}, dU, dVh, Cu, Cv) where {update}
        left = _frame_source(dU, U, Cu)
        right = update ? _frame_source(dVh', Vh', Cv) : nothing
        # Y S = Z + Δ. Subtract Δ from the update so Z - next is the original frame residual.
        Δ = correction(Z)
        X, Y, next = _coupled_step!((Z + Δ) * weights, residual, weights, left, right)
        update && add!(next, Δ, -1)
        return (X, Y'), next
    end
    return (U, S, Vh, nothing), back, zero(Vh')
end

"""Add the compressed-core contribution to an owned thin frame cotangent."""
function _add_core_cotangent(X, U, B)
    B isa AbstractZero && return X
    X isa AbstractZero && return U * B
    T = promote_type(scalartype(X), scalartype(U), scalartype(B))
    return T === scalartype(X) ? mul!(X, U, B, true, true) : X + U * B
end

"""Return the retained eigenpairs and the thin factor of the Hermitian input cotangent."""
function _retained_factors(A, alg::EighAdjoint{F, <:RetainedSubspace}, prepare_frames = _standalone_frames) where {F}
    (D, U, err), frames, z₀ = prepare_frames(A, EighAdjoint(alg.fwd_alg, alg.rrule_alg.alg))
    function factor(dB, dU, z = nothing, update = Val(false))
        X, next = frames(z, update, dU)
        return _add_core_cotangent(X, U, dB isa AbstractZero ? dB : project_hermitian(dB)), next
    end
    return (_dense_core(A, D), U, err), factor, z₀
end

function ChainRulesCore.rrule(
        ::typeof(eigh_trunc!), A, alg::EighAdjoint{F, <:RetainedSubspace}
    ) where {F}
    result, factor, = _retained_factors(A, alg)
    _, U, _ = result
    pullback = _factor_pullback(Val(2)) do dB, dU
        X, _ = factor(dB, dU)
        return project_hermitian!(X * U')
    end
    return result, pullback
end

"""Adjoint of the relative left/right frame rotation in a balanced SVD."""
function _svd_core_cotangent(S, dB, left, right)
    B = dB isa AbstractZero ? dB : project_hermitian(dB)
    left isa AbstractZero && right isa AbstractZero && return B
    rotation = project_antihermitian(left - right)
    # With U' dU = -V' dV = K, the in-frame perturbation is dB + K S + S K.
    # Its Hermitian part changes the core; its anti-Hermitian part fixes the relative rotation.
    for (c, b) in blocks(rotation)
        s = diagview(block(S, c))
        b .*= _support_inv.(s .+ transpose(s))
    end
    return B + rotation
end

"""Return the balanced SVD and thin factors of its input cotangent ``X V^† + U Y^†``."""
function _retained_factors(A, alg::SVDAdjoint{F, <:RetainedSubspace}, prepare_frames = _standalone_frames) where {F}
    (U, S, Vh, err), frames, z₀ = prepare_frames(A, SVDAdjoint(alg.fwd_alg, alg.rrule_alg.alg))
    function factors(dU, dB, dVh, z = nothing, update = Val(false))
        # The same overlaps enter the relative rotation and the complementary projections.
        Cu = dU isa AbstractZero ? dU : U' * dU
        Cv = dVh isa AbstractZero ? dVh : Vh * dVh'
        (X, Yh), next = frames(z, update, dU, dVh, Cu, Cv)
        B = _svd_core_cotangent(S, dB, Cu, Cv)
        return (_add_core_cotangent(X, U, B), Yh), next
    end
    return (U, _dense_core(A, S), Vh, err), factors, z₀
end

function ChainRulesCore.rrule(
        ::typeof(svd_trunc!), A, alg::SVDAdjoint{F, <:RetainedSubspace}
    ) where {F}
    result, factors, = _retained_factors(A, alg)
    U, _, Vh, _ = result
    pullback = _factor_pullback(Val(3)) do dU, dB, dVh
        (X, Yh), _ = factors(dU, dB, dVh)
        G = X * Vh
        return Yh isa AbstractZero ? G : mul!(G, U, Yh, true, true)
    end
    return result, pullback
end
