"""Select a local basis for the retained subspaces while differentiating one CTMRG sweep."""
struct RetainedSubspace{A}
    alg::A
end

# Keep the diagonal primal in a dense container so its cotangent can be a full matrix.
function MatrixAlgebraKit.eigh_trunc!(A::TensorMap, alg::EighAdjoint{F, <:RetainedSubspace}) where {F}
    D, U, err = eigh_trunc!(A, alg.fwd_alg)
    return copy!(similar(A, space(D)), D), U, err
end
function MatrixAlgebraKit.svd_trunc!(A::TensorMap, alg::SVDAdjoint{F, <:RetainedSubspace}) where {F}
    U, S, Vh, err = svd_trunc!(A, alg.fwd_alg)
    return U, copy!(similar(A, space(S)), S), Vh, err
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
    function frame_back(dU, dVh)
        dU isa AbstractZero && dVh isa AbstractZero && return dU, dVh
        X, Yh = similar(U), similar(Vh)
        for c in blocksectors(S)
            u, vh = block(U, c), block(Vh, c)
            w = diagview(block(weights, c))
            left = dU isa AbstractZero ? zero(u) : (block(dU, c) - u * (u' * block(dU, c))) .* transpose(w)
            right = dVh isa AbstractZero ? zero(vh') : (block(dVh, c)' - vh' * (vh * block(dVh, c)')) .* transpose(w)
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

"""Cache inverse gaps only between retained and discarded modes."""
function _cross_gaps(d, s, kept, atol, sign)
    discarded = similar(d, Bool)
    fill!(discarded, true)
    discarded[kept] .= false
    return broadcast(discarded, d, transpose(s)) do active, di, sj
        gap = sj + sign * di
        return active && abs(gap) > atol ? inv(gap) : zero(gap)
    end
end

"""Solve the Hermitian frame equation in the cached full eigenbasis."""
function _frame_rule(A, alg::EighAdjoint{F, <:FullPullback}) where {F}
    (D, Q), (B, U), inds, err = _split_full(A, alg)
    gaps = map(collect(blocksectors(B))) do c
        gap = _cross_gaps(
            diagview(block(D, c)), diagview(block(B, c)), inds[c], alg.rrule_alg.degeneracy_atol, -1
        )
        return c => gap
    end
    function frame_back(dU)
        dU isa AbstractZero && return dU
        X = similar(U)
        for (c, gap) in gaps
            q = block(Q, c)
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
    gaps = map(collect(blocksectors(S))) do c
        d, s = diagview(block(D, c)), diagview(block(S, c))
        gap(sign) = _cross_gaps(d, s, inds[c], alg.rrule_alg.degeneracy_atol, sign)
        return (c, gap(-1), gap(1))
    end
    function frame_back(dU, dVh)
        dU isa AbstractZero && dVh isa AbstractZero && return dU, dVh
        X, Yh = similar(U), similar(Vh)
        for (c, minus, plus) in gaps
            l, rh, u, vh = block.((L, Rh, U, Vh), Ref(c))
            du = dU isa AbstractZero ? zero(u) : block(dU, c)
            dv = dVh isa AbstractZero ? zero(vh') : block(dVh, c)'
            a, b = l' * du, rh * dv
            x, yh = block(X, c), block(Yh, c)
            # A rectangular compact SVD leaves a null space on its longer side.
            s = block(S, c)
            left_null, right_null = size(l, 1) > size(l, 2), size(rh, 2) > size(rh, 1)
            if left_null
                x .= (du - l * a) * Diagonal(_support_inv.(diagview(s)))
            elseif right_null
                yh .= Diagonal(_support_inv.(diagview(s))) * (dv - rh' * b)'
            end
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

"""Use the standalone frame solve when the outer solver carries no auxiliary frame."""
function _frame_rule(A, alg, solver)
    result, back = _frame_rule(A, alg)
    frames(_, _, ds...) = (back(ds...), nothing)
    return result, frames, nothing
end

"""Apply one stationary update of the complementary frame equation."""
function _frame_update!(out, residual, previous, source, weights)
    mul!(out, residual, previous)
    for (c, b) in blocks(out)
        b .= (b .+ block(source, c)) .* transpose(diagview(block(weights, c)))
    end
    return out
end

"""Carry the complementary eigenframe in the outer Krylov solve for a truncated eigh."""
function _frame_rule(A, alg::EighAdjoint{F, TruncPullback}, ::KrylovKit.KrylovAlgorithm) where {F}
    D, U, err = eigh_trunc(A, alg.fwd_alg)
    residual, weights = _frame_operator!(A, U, D, U')
    function back(z, ::Val{update}, dU) where {update}
        if update
            source = mul!(dU, U, U' * dU, -1, 1)
            x, y = similar(z), similar(z)
            # Four stationary steps precondition the same frame equation z D = source + residual * z.
            for _ in 1:2
                _frame_update!(x, residual, z, source, weights)
                z = _frame_update!(y, residual, x, source, weights)
            end
        end
        return copy(z), z # The core is accumulated in the first result.
    end
    return (D, U, err), back, zero(U)
end

"""Carry the scaled right singular frame in the outer Krylov solve for a truncated SVD."""
function _frame_rule(A, alg::SVDAdjoint{F, TruncPullback}, ::KrylovKit.KrylovAlgorithm) where {F}
    U, S, Vh, err = svd_trunc(A, alg.fwd_alg)
    residual, weights = _frame_operator!(A, U, S, Vh)
    function back(z, ::Val{update}, dU, dVh) where {update}
        left = mul!(copy(dU), U, U' * dU, -1, 1)
        X, Y = similar(U), z * weights
        # X S = left + residual * Y and Y S = right + residual' * X.
        # Store z = Y S so the outer solver measures the residual in the units of the source.
        if update
            right = mul!(copy(dVh'), Vh', Vh * dVh', -1, 1)
            for _ in 1:2
                _frame_update!(X, residual, Y, left, weights)
                _frame_update!(Y, residual', X, right, weights)
            end
        else
            _frame_update!(X, residual, Y, left, weights)
        end
        return (X, Y'), update ? Y * S : nothing
    end
    return (U, S, Vh, err), back, zero(Vh')
end

"""Add the compressed-core contribution to an owned thin frame cotangent."""
function _add_core_cotangent(X, U, B)
    B isa AbstractZero && return X
    X isa AbstractZero && return U * B
    T = promote_type(scalartype(X), scalartype(U), scalartype(B))
    return T === scalartype(X) ? mul!(X, U, B, true, true) : X + U * B
end

"""Return the retained eigenpairs and the thin factor of the Hermitian input cotangent."""
function _retained_factors(A, alg::EighAdjoint{F, <:RetainedSubspace}, solver = nothing) where {F}
    (D, U, err), frames, z₀ = _frame_rule(A, EighAdjoint(alg.fwd_alg, alg.rrule_alg.alg), solver)
    function factor(dB, dU, z = nothing, update = Val(false))
        X, next = frames(z, update, dU)
        return _add_core_cotangent(X, U, dB isa AbstractZero ? dB : project_hermitian(dB)), next
    end
    return (copy!(similar(A, space(D)), D), U, err), factor, z₀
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
function _svd_core_cotangent(U, S, Vh, dU, dB, dVh)
    B = dB isa AbstractZero ? dB : project_hermitian(dB)
    dU isa AbstractZero && dVh isa AbstractZero && return B
    left = dU isa AbstractZero ? dU : U' * dU
    right = dVh isa AbstractZero ? dVh : Vh * dVh'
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
function _retained_factors(A, alg::SVDAdjoint{F, <:RetainedSubspace}, solver = nothing) where {F}
    (U, S, Vh, err), frames, z₀ = _frame_rule(A, SVDAdjoint(alg.fwd_alg, alg.rrule_alg.alg), solver)
    function factors(dU, dB, dVh, z = nothing, update = Val(false))
        (X, Yh), next = frames(z, update, dU, dVh)
        B = _svd_core_cotangent(U, S, Vh, dU, dB, dVh)
        return (_add_core_cotangent(X, U, B), Yh), next
    end
    return (U, copy!(similar(A, space(S)), S), Vh, err), factors, z₀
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
