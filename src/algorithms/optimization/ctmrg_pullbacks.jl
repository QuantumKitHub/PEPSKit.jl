"""Enlarge a northwest corner and pull it back with its cotangent written into scratch."""
function _fp_enlarge(E1, C, E2, O, allocator)
    M = E1 * C
    Q = @tensor allocator = allocator Q[a s1 s2; b e1 e2] :=
        M[a w1 w2; c] * E2[c n1 n2; b] *
        ket(O)[d; n1 e1 s1 w1] * conj(bra(O)[d; n2 e2 s2 w2])
    QT, QS = typeof(Q), space(Q)
    function back(write!, ::Val{wrt}) where {wrt}
        cp = allocator_checkpoint!(allocator)
        Δ = TensorOperations.tensoralloc(QT, QS, Val(true), allocator)
        dM, de, dO = try
            write!(Δ)
            _ec_pullback(Δ, M, E2, O, allocator, Val(wrt !== :env), Val((wrt !== :state, wrt !== :state)))
        finally
            tensorfree!(Δ, allocator)
            allocator_reset!(allocator, cp)
        end
        wrt === :state && return ZeroTangent(), ZeroTangent(), ZeroTangent(), dO
        return ProjectTo(E1)(dM * C'), ProjectTo(C)(E1' * dM), de, wrt === :env ? ZeroTangent() : dO
    end
    return Q, back
end

"""Cache a north edge and reuse the shared contraction adjoints and scratch allocator."""
function _fp_edge(E, PL, PR, O, allocator)
    EPL = contract_EPL(E, PL, O, allocator)
    edge = contract_PREPL(PR, EPL, allocator)
    function back(Δ, ::Val{wrt}) where {wrt}
        cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
        dEPL = _temp!(temps, EPL, allocator)
        dPR = zerovector(PR)
        _prepl_pullback!(dPR, dEPL, Δ, PR, EPL, allocator)
        de, dPL, dO = _epl_pullback(dEPL, E, PL, O, allocator, Val(wrt !== :env), Val((wrt !== :state, true)))
        _release!(allocator, cp, temps)
        return wrt === :state ? ZeroTangent() : de, dPL, dPR, wrt === :env ? ZeroTangent() : dO
    end
    return edge, back
end

"""Cache the ordinary spectral adjoint when the outer solve needs no frame variable."""
function _fp_factors(A, alg, solver)
    result, back = alg isa EighAdjoint ? _eigh_pullback_factor(A, alg) : _svd_pullback_factors(A, alg)
    return result, (z, which, ds...) -> (back(ds...), nothing), nothing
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
function _fp_factors(A, alg::EighAdjoint{F, RetainedSubspace{TruncPullback}}, ::KrylovKit.KrylovAlgorithm) where {F}
    D, U, err = eigh_trunc(A, alg.fwd_alg)
    residual = mul!(A, U * D, U', -1, 1)
    weights = similar(D)
    weights.data .= _support_inv.(D.data)
    function back(z, ::Val{wrt}, dB, dU) where {wrt}
        if wrt !== :state
            source = mul!(dU, U, U' * dU, -1, 1)
            x, y = similar(z), similar(z)
            # Four stationary steps precondition the same frame equation z D = source + residual * z.
            for _ in 1:2
                _frame_update!(x, residual, z, source, weights)
                z = _frame_update!(y, residual, x, source, weights)
            end
        end
        return _add_core_cotangent(copy(z), U, project_hermitian(dB)), z
    end
    return (copy!(similar(A, space(D)), D), U, err), back, zero(U)
end

"""Carry the scaled right singular frame in the outer Krylov solve for a truncated SVD."""
function _fp_factors(A, alg::SVDAdjoint{F, RetainedSubspace{TruncPullback}}, ::KrylovKit.KrylovAlgorithm) where {F}
    U, S, Vh, err = svd_trunc(A, alg.fwd_alg)
    residual = mul!(A, U * S, Vh, -1, 1)
    weights = similar(S)
    weights.data .= _support_inv.(S.data)
    function back(z, ::Val{wrt}, dU, dS, dVh) where {wrt}
        left = mul!(copy(dU), U, U' * dU, -1, 1)
        X, Y = similar(U), z * weights
        # X S = left + residual * Y and Y S = right + residual' * X.
        # Store z = Y S so the outer solver measures the residual in the units of the source.
        if wrt === :state
            _frame_update!(X, residual, Y, left, weights)
        else
            right = mul!(copy(dVh'), Vh', Vh * dVh', -1, 1)
            for _ in 1:2
                _frame_update!(X, residual, Y, left, weights)
                _frame_update!(Y, residual', X, right, weights)
            end
        end
        B = _svd_core_cotangent(U, S, Vh, dU, dS, dVh)
        return (_add_core_cotangent(X, U, B), Y'), wrt === :state ? nothing : Y * S
    end
    return (U, copy!(similar(A, space(S)), S), Vh, err), back, zero(Vh')
end

"""Cache balanced half-infinite projectors and reuse the retained-subspace SVD adjoint."""
function _fp_projectors(Q, Qnext, alg, solver)
    H = half_infinite_environment(Q, Qnext)
    n = norm(H)
    (U, S, V, err), factors, frame = _fp_factors(scale!(H, inv(n)), decomposition_algorithm(alg), solver)
    # Use the singular values of H. This rescales each projector by a positive scalar
    # that cancels when the compressed corners and edges are normalized.
    R, bR = rrule(inv_squareroot, n * S)
    X, Y = Qnext * V', U' * Q
    PL, PR = X * R, R * Y
    # For fermions the half-infinite contraction twists dual legs on the shared bond.
    _, legs = _twist_for_adjoint_legs(Qnext, (), codomainind(Qnext))
    Xt, Yt = twist(X, legs), twist(Y', legs)
    function back(dPL, dPR, corner, z, which)
        dX, dY = dPL * R', R' * dPR
        dS = bR(X' * dPL + dPR * Y')[2]
        # The frame gaps were computed for H/n. Only the frame cotangents need 1/n.
        dU = scale!(ProjectTo(U)(Q * dY'), inv(n))
        dV = scale!(ProjectTo(V)(dX' * Qnext), inv(n))
        (L, Rh), next_frame = factors(z, which, dU, dS, dV)
        # dH = L * V + U * Rh. Combine terms that share U or V before the large products.
        add!(dY, twist!(Qnext * Rh', legs)')
        add!(dX, twist!(Q' * L, legs))
        # PL = X * R, so the corner and spectral terms in dQ share the right factor Xt'.
        mul!(L, corner, R', true, true)
        function write_left!(dQ)
            mul!(dQ, U, dY)
            return mul!(dQ, L, Xt', true, true)
        end
        function add_right!(dQnext)
            mul!(dQnext, dX, V, true, true)
            return mul!(dQnext, Yt, Rh, true, true)
        end
        return (; write_left!, add_right!, frame = next_frame)
    end
    return (; PL, PR, U, S, V, err = err / norm(S), back, frame)
end

"""Retain automatic differentiation for contraction schemes without a manual sweep adjoint."""
function _fp_sweep(config, state, env, alg, allocator; solver = nothing)
    sweep(p, x) = ctmrg_iteration(InfiniteSquareNetwork(p), x, alg, allocator)
    result, pb = rrule_via_ad(config, sweep, state, env)
    function back(Δ, ::Val)
        _, dp, dx = pb((Δ, ZeroTangent()))
        return dp, dx
    end
    return result, back, nothing
end

"""Build simultaneous CTMRG's adjoint from cached contractions and spectral factors."""
function _fp_sweep(config, state::InfinitePEPS, env::CTMRGEnv, alg::SimultaneousCTMRG{<:HalfInfiniteProjector}, allocator; solver = nothing)
    network = InfiniteSquareNetwork(state)
    coordinates = eachcoordinate(env, 1:4)
    nr, nc = size(network)
    O = map(co -> _rotate_north_localsandwich(network[co[2], co[3]], co[1]), coordinates)
    enlarged = map(coordinates) do co
        _fp_enlarge(env.edges[_left(co, nr, nc)...], env.corners[_above_left(co, nr, nc)...], env.edges[_above(co, nr, nc)...], O[co...], allocator)
    end
    Q = map(first, enlarged)
    projectors = map(coordinates) do co
        next = _next_coordinate(co, nr, nc)
        trunc = truncation_strategy(alg.projector_alg, env.edges[co[1], next[2], next[3]])
        p = _set_decomposition_truncation(alg.projector_alg, trunc)
        _fp_projectors(Q[co...], Q[next...], p, solver)
    end
    PL, PR = map(p -> p.PL, projectors), map(p -> p.PR, projectors)
    compressed = map(coordinates) do co
        prev = _prev_coordinate(co, nr, nc)
        q = Q[co...]
        L = twistdual(PR[prev...]', codomainind(q))
        R = twistdual(PL[co...], codomainind(PL[co...]))
        X = L' * q
        C = X * R
        # Cache both sides of the compressed corner for the repeated pullbacks.
        Xt = twistdual(X', codomainind(R))
        Yt = twistdual!(q * R, codomainind(q))
        E, be = _fp_edge(env.edges[_above(co, nr, nc)...], PL[co...], PR[_left_projector(co, nr, nc)...], O[co...], allocator)
        nC, nE = norm(C), norm(E)
        (; C = C / nC, E = E / nE, nC, nE, L, Xt, Yt, be)
    end
    result = CTMRGEnv(map(x -> x.C, compressed), map(x -> x.E, compressed))
    info = (; contraction_metrics = (; truncation_error = maximum(x -> x.err, projectors)), U = map(x -> x.U, projectors), S = map(x -> x.S, projectors), V = map(x -> x.V, projectors))
    function back(Δ, which::Val{wrt}, z = nothing) where {wrt}
        dPL, dPR = similar(PL), similar(PR)
        dC = wrt === :state ? nothing : similar(env.corners)
        dE = wrt === :state ? nothing : similar(env.edges)
        dA = wrt === :env ? nothing : map(zero, state.A)
        for co in coordinates
            c = compressed[co...]
            de, dl, dr, da = c.be(_normalize_pullback(Δ.edges[co...], c.E, c.nE), which)
            dPL[co...] = dl
            dPR[_left_projector(co, nr, nc)...] = dr
            wrt === :state || (dE[_above(co, nr, nc)...] = de)
            wrt === :env || add!(dA[co[2], co[3]], rotate_north(da[1] + da[2], 6 - co[1]))
        end
        corner_terms = map(coordinates) do co
            c = compressed[co...]
            dc = _normalize_pullback(Δ.corners[co...], c.C, c.nC)
            mul!(dPL[co...], c.Xt, dc, true, true)
            mul!(dPR[_prev_coordinate(co, nr, nc)...], dc, c.Yt', true, true)
            return c.L * dc
        end
        parts = broadcast(projectors, dPL, dPR, corner_terms, z) do p, dl, dr, dc, frame
            return p.back(dl, dr, dc, frame, which)
        end
        for co in coordinates
            prev = _prev_coordinate(co, nr, nc)
            # Assemble and consume just this corner's two adjacent projector contributions.
            de1, dc, de2, da = enlarged[co...][2](which) do dQ
                parts[co...].write_left!(dQ)
                parts[prev...].add_right!(dQ)
            end
            if wrt !== :state
                dC[_above_left(co, nr, nc)...] = dc
                add!(dE[_left(co, nr, nc)...], de1)
                add!(dE[_above(co, nr, nc)...], de2)
            end
            wrt === :env || add!(dA[co[2], co[3]], rotate_north(da[1] + da[2], 6 - co[1]))
        end
        dx = wrt === :state ? ZeroTangent() : CTMRGEnv(dC, dE)
        dx_frame = isnothing(z) || wrt === :state ? dx : (dx, map(p -> p.frame, parts))
        return wrt === :env ? ZeroTangent() : InfinitePEPS(dA), dx_frame
    end
    frame = isnothing(first(projectors).frame) ? nothing : map(p -> p.frame, projectors)
    return (result, info), back, frame
end

"""Build the C4v sweep adjoint while caching its single eigendecomposition."""
function _fp_sweep(config, state::InfinitePEPS, env::C4vCTMRGEnv, alg::C4vCTMRG{<:C4vEighProjector}, allocator; solver = nothing)
    O = (state.A[1], state.A[1])
    Q, bQ = _fp_enlarge(env.edges[WEST], env.corners[1], env.edges[NORTH], O, allocator)
    H = project_hermitian!(Q)
    nH = norm(H)
    Hn = scale!(H, inv(nH))
    p = _set_decomposition_truncation(alg.projector_alg, truncation_strategy(alg.projector_alg, Hn))
    (D, U, err), factor, frame = _fp_factors(Hn, decomposition_algorithm(p), solver)
    Eraw, bE = _fp_edge(env.edges[NORTH], U, U', O, allocator)
    Eh = _project_hermitian(Eraw)
    nC, nE = norm(D), norm(Eh)
    C, E = D / nC, Eh / nE
    result = C4vCTMRGEnv(C, E)
    info = (; contraction_metrics = (; truncation_error = err), D, V = U)
    function back(Δ, which::Val{wrt}, z = nothing) where {wrt}
        dC, dy = _c4v_env_pullback(Δ, C, E)
        de, dl, dr, da = bE(_project_hermitian_pullback(_normalize_pullback(dy, E, nE, VI.add!!)), which)
        # C is also the normalized spectrum of H, and U is invariant under positive scaling.
        X, next_frame = factor(z, which, _normalize_pullback(dC, C, nC * nH), scale!(VI.add!!(dl, dr'), inv(nH)))
        de1, dc, de2, dq = bQ(which) do dH
            project_hermitian!(mul!(dH, X, U'))
        end
        dp = wrt === :env ? ZeroTangent() : InfinitePEPS(fill(ProjectTo(state.A[1])(da[1] + da[2] + dq[1] + dq[2]), 1, 1))
        dx = if wrt === :state
            ZeroTangent()
        else
            edges = [VI.add!!(de, de2), zero(env.edges[EAST]), zero(env.edges[SOUTH]), de1]
            C4vCTMRGEnv(fill(dc, 1, 1, 1), reshape(edges, size(env.edges)))
        end
        return dp, isnothing(z) || wrt === :state ? dx : (dx, next_frame)
    end
    return (result, info), back, frame
end

"""Cache the adjoint of frozen relative gauges and differentiable global overlap fixing."""
function _fp_alignment(env, reference, signs, allocator)
    relative = fix_relative_phases(env, signs, allocator)
    inverse_signs = adjoint.(signs)
    corners, edges = compute_global_phases(relative, reference)
    phase_back(d, x, r, a) = ProjectTo(x)(scale!(add(d, r, -dot(x, d) / conj(a)), inv(conj(a))))
    function back(Δ)
        dc = map(phase_back, Δ.corners, relative.corners, reference.corners, corners)
        de = map(phase_back, Δ.edges, relative.edges, reference.edges, edges)
        return fix_relative_phases(typeof(relative)(dc, de), inverse_signs, allocator)
    end
    return back
end

"""Use separate environment/state VJPs during a Krylov fixed-point solve."""
function _fp_gradient(b, back, alg::KrylovKit.KrylovAlgorithm)
    y = _solve_fixedpoint(x -> back(x, Val(:env))[2], b, b, alg)
    return back(y, Val(:state))[1]
end

"""Keep the coupled VJP for the explicit fixed-point summation algorithms."""
function _fp_gradient(b, back, alg)
    coupled(x) = (NoTangent(), back(x, Val(:both))...)
    return fixedpoint_gradient(b, coupled, b, alg)
end
