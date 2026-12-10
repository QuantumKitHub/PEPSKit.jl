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

"""Prepare the complementary Sylvester equation using only the retained eigenpairs."""
function _frame_rule(A, alg::EighAdjoint{F, <:TruncPullback}) where {F}
    D, U, err = eigh_trunc(A, alg)
    residual = A - U * D * U'
    function frame_back(dU)
        dU isa AbstractZero && return dU
        G = zerovector(A)
        for c in blocksectors(D)
            u = block(U, c)
            w = _support_inv.(diagview(block(D, c)))
            source = (block(dU, c) - u * (u' * block(dU, c))) .* transpose(w)
            x = _smith_frames(source, block(residual, c), w, alg.rrule_alg.degeneracy_atol)
            block(G, c) .= x * u'
        end
        return project_hermitian!(G)
    end
    return (D, U, err), frame_back
end

"""Prepare the coupled complementary equations using only the retained singular triplets."""
function _frame_rule(A, alg::SVDAdjoint)
    U, S, Vh, err = svd_trunc(A, alg)
    residual = A - U * S * Vh
    solver = _svd_frame_solver(alg.rrule_alg, S)
    function frame_back(dU, dVh)
        dU isa AbstractZero && dVh isa AbstractZero && return ZeroTangent()
        G = zerovector(A)
        for c in blocksectors(S)
            u, vh = block(U, c), block(Vh, c)
            w = _support_inv.(diagview(block(S, c)))
            left = dU isa AbstractZero ? zero(u) : (block(dU, c) - u * (u' * block(dU, c))) .* transpose(w)
            right = dVh isa AbstractZero ? zero(vh') : (block(dVh, c)' - vh' * (vh * block(dVh, c)')) .* transpose(w)
            x, y = _coupled_frames(block(residual, c), w, left, right, solver)
            mul!(block(G, c), x, vh)
            mul!(block(G, c), u, y', true, true)
        end
        return G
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
        G = zerovector(A)
        for (c, gap) in gaps
            q = block(Q, c)
            a = q' * block(dU, c)
            a .*= gap
            mul!(block(G, c), q * a, block(U, c)')
        end
        return project_hermitian!(G)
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
        dU isa AbstractZero && dVh isa AbstractZero && return ZeroTangent()
        G = zerovector(A)
        for (c, minus, plus) in gaps
            l, rh, u, vh = block.((L, Rh, U, Vh), Ref(c))
            du = dU isa AbstractZero ? zero(u) : block(dU, c)
            dv = dVh isa AbstractZero ? zero(vh') : block(dVh, c)'
            a, b = l' * du, rh * dv
            sum_part = @. minus * (a + b) / 2
            diff_part = @. plus * (a - b) / 2
            x, y = l * (sum_part + diff_part), rh' * (sum_part - diff_part)
            # A rectangular compact SVD leaves a null space on its longer side.
            s = block(S, c)
            if size(l, 1) > size(l, 2)
                x .+= (du - l * a) * Diagonal(_support_inv.(diagview(s)))
            elseif size(rh, 2) > size(rh, 1)
                y .+= (dv - rh' * b) * Diagonal(_support_inv.(diagview(s)))
            end
            mul!(block(G, c), x, vh)
            mul!(block(G, c), u, y', true, true)
        end
        return G
    end
    return (U, S, Vh, err), frame_back
end

"""Accumulate a compressed-core cotangent into the fresh frame cotangent when scalar types permit."""
function _add_core_cotangent(G, L, B, R)
    B isa AbstractZero && return G
    G isa AbstractZero && return L * B * R
    T = promote_type(scalartype(G), scalartype(L), scalartype(B), scalartype(R))
    return T === scalartype(G) ? mul!(G, L * B, R, true, true) : G + L * B * R
end

function ChainRulesCore.rrule(
        ::typeof(eigh_trunc!), A, alg::EighAdjoint{F, <:RetainedSubspace}
    ) where {F}
    (D, U, err), back = _frame_rule(A, EighAdjoint(alg.fwd_alg, alg.rrule_alg.alg))
    pullback = _factor_pullback(Val(2)) do dB, dU
        return _add_core_cotangent(back(dU), U, dB isa AbstractZero ? dB : project_hermitian(dB), U')
    end
    return (copy!(similar(A, space(D)), D), U, err), pullback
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

function ChainRulesCore.rrule(
        ::typeof(svd_trunc!), A, alg::SVDAdjoint{F, <:RetainedSubspace}
    ) where {F}
    (U, S, Vh, err), back = _frame_rule(A, SVDAdjoint(alg.fwd_alg, alg.rrule_alg.alg))
    pullback = _factor_pullback(Val(3)) do dU, dB, dVh
        B = _svd_core_cotangent(U, S, Vh, dU, dB, dVh)
        return _add_core_cotangent(back(dU, dVh), U, B, Vh)
    end
    return (U, copy!(similar(A, space(S)), S), Vh, err), pullback
end
