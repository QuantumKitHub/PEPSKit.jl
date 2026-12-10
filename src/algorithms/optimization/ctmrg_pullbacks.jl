"""Cache a northwest enlarged corner and reuse the allocator-aware contraction adjoint."""
function _fp_enlarge(E1, C, E2, O, allocator)
    M = E1 * C
    Q = @tensor allocator = allocator Q[a s1 s2; b e1 e2] :=
        M[a w1 w2; c] * E2[c n1 n2; b] *
        ket(O)[d; n1 e1 s1 w1] * conj(bra(O)[d; n2 e2 s2 w2])
    function back(Δ, ::Val{wrt}) where {wrt}
        dM, de, dO = _ec_pullback(Δ, M, E2, O, allocator, Val(wrt !== :env), Val((wrt !== :state, wrt !== :state)))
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
        dEPL = zerovector!(_temp!(temps, EPL, allocator))
        dPR = zerovector(PR)
        _prepl_pullback!(dPR, dEPL, Δ, PR, EPL, allocator)
        de, dPL, dO = _epl_pullback(dEPL, E, PL, O, allocator, Val(wrt !== :env), Val((wrt !== :state, true)))
        _release!(allocator, cp, temps)
        return wrt === :state ? ZeroTangent() : de, dPL, dPR, wrt === :env ? ZeroTangent() : dO
    end
    return edge, back
end

"""Cache balanced half-infinite projectors and reuse the retained-subspace SVD adjoint."""
function _fp_projectors(Q, Qnext, alg)
    H = half_infinite_environment(Q, Qnext)
    n = norm(H)
    Hn = H / n
    (U, S, V, err), bSVD = rrule(svd_trunc!, Hn, decomposition_algorithm(alg))
    R, bR = rrule(inv_squareroot, S)
    X, Y = Qnext * V', U' * Q
    PL, PR = X * R, R * Y
    function back(dQ, dQnext, dPL, dPR)
        dX, dY = dPL * R', R' * dPR
        dS = bR(X' * dPL + dPR * Y')[2]
        dHn = bSVD((ProjectTo(U)(Q * dY'), dS, ProjectTo(V)(dX' * Qnext), ZeroTangent()))[2]
        dH = _normalize_pullback(dHn, Hn, n, VI.add!!)
        mul!(dQ, U, dY, true, true)
        mul!(dQnext, dX, V, true, true)
        _mul_twistdual_adj!(dQ, dH, Qnext)
        _mul_adj_twistdual!(dQnext, Q, dH)
        return nothing
    end
    return (; PL, PR, U, S, V, err = err / norm(S), back)
end

"""Retain automatic differentiation for contraction schemes without a manual sweep adjoint."""
function _fp_sweep(config, state, env, alg, allocator)
    sweep(p, x) = ctmrg_iteration(InfiniteSquareNetwork(p), x, alg, allocator)
    result, pb = rrule_via_ad(config, sweep, state, env)
    function back(Δ, ::Val)
        _, dp, dx = pb((Δ, ZeroTangent()))
        return dp, dx
    end
    return result, back
end

"""Build simultaneous CTMRG's adjoint from cached contractions and spectral factors."""
function _fp_sweep(config, state::InfinitePEPS, env::CTMRGEnv, alg::SimultaneousCTMRG{<:HalfInfiniteProjector}, allocator)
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
        _fp_projectors(Q[co...], Q[next...], p)
    end
    PL, PR = map(p -> p.PL, projectors), map(p -> p.PR, projectors)
    compressed = map(coordinates) do co
        prev = _prev_coordinate(co, nr, nc)
        X = _contract_PR_M(PR[prev...], Q[co...])
        C = _contract_PR_PL(X, PL[co...])
        E, be = _fp_edge(env.edges[_above(co, nr, nc)...], PL[co...], PR[_left_projector(co, nr, nc)...], O[co...], allocator)
        nC, nE = norm(C), norm(E)
        (; C = C / nC, E = E / nE, nC, nE, X, be)
    end
    result = CTMRGEnv(map(x -> x.C, compressed), map(x -> x.E, compressed))
    info = (; contraction_metrics = (; truncation_error = maximum(x -> x.err, projectors)), U = map(x -> x.U, projectors), S = map(x -> x.S, projectors), V = map(x -> x.V, projectors))
    function back(Δ, which::Val{wrt}) where {wrt}
        cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
        dQ, dPL, dPR = map(X -> _temp_zeros_like!(temps, X, allocator), (Q, PL, PR))
        dC = wrt === :state ? nothing : map(zero, env.corners)
        dE = wrt === :state ? nothing : map(zero, env.edges)
        dA = wrt === :env ? nothing : map(zero, state.A)
        for co in coordinates
            c = compressed[co...]
            dc = _normalize_pullback(Δ.corners[co...], c.C, c.nC)
            dx = zerovector(c.X)
            _mul_twistdual_adj!(dx, dc, PL[co...])
            _mul_adj_twistdual!(dPL[co...], c.X, dc)
            _mul_twistdual_adj!(dPR[_prev_coordinate(co, nr, nc)...], dx, Q[co...])
            _mul_adj_twistdual!(dQ[co...], PR[_prev_coordinate(co, nr, nc)...], dx)
            de, dl, dr, da = c.be(_normalize_pullback(Δ.edges[co...], c.E, c.nE), which)
            add!(dPL[co...], dl)
            add!(dPR[_left_projector(co, nr, nc)...], dr)
            wrt === :state || add!(dE[_above(co, nr, nc)...], de)
            wrt === :env || add!(dA[co[2], co[3]], rotate_north(da[1] + da[2], 6 - co[1]))
        end
        for co in coordinates
            projectors[co...].back(dQ[co...], dQ[_next_coordinate(co, nr, nc)...], dPL[co...], dPR[co...])
        end
        for co in coordinates
            de1, dc, de2, da = enlarged[co...][2](dQ[co...], which)
            if wrt !== :state
                add!(dC[_above_left(co, nr, nc)...], dc)
                add!(dE[_left(co, nr, nc)...], de1)
                add!(dE[_above(co, nr, nc)...], de2)
            end
            wrt === :env || add!(dA[co[2], co[3]], rotate_north(da[1] + da[2], 6 - co[1]))
        end
        _release!(allocator, cp, temps)
        return wrt === :env ? ZeroTangent() : InfinitePEPS(dA), wrt === :state ? ZeroTangent() : CTMRGEnv(dC, dE)
    end
    return (result, info), back
end

"""Build the C4v sweep adjoint while caching its single eigendecomposition."""
function _fp_sweep(config, state::InfinitePEPS, env::C4vCTMRGEnv, alg::C4vCTMRG{<:C4vEighProjector}, allocator)
    O = (state.A[1], state.A[1])
    Q, bQ = _fp_enlarge(env.edges[WEST], env.corners[1], env.edges[NORTH], O, allocator)
    H = project_hermitian(Q)
    nH = norm(H)
    Hn = H / nH
    p = _set_decomposition_truncation(alg.projector_alg, truncation_strategy(alg.projector_alg, Hn))
    (D, U, err), bEig = rrule(eigh_trunc!, Hn, decomposition_algorithm(p))
    Eraw, bE = _fp_edge(env.edges[NORTH], U, U', O, allocator)
    Eh = _project_hermitian(Eraw)
    nC, nE = norm(D), norm(Eh)
    C, E = D / nC, Eh / nE
    result = C4vCTMRGEnv(C, E)
    info = (; contraction_metrics = (; truncation_error = err), D, V = U)
    function back(Δ, which::Val{wrt}) where {wrt}
        dC, dy = _c4v_env_pullback(Δ, C, E)
        de, dl, dr, da = bE(_project_hermitian_pullback(_normalize_pullback(dy, E, nE, VI.add!!)), which)
        dHn = bEig((_normalize_pullback(dC, C, nC), dl + dr', ZeroTangent()))[2]
        de1, dc, de2, dq = bQ(project_hermitian!(_normalize_pullback(dHn, Hn, nH, VI.add!!)), which)
        dp = wrt === :env ? ZeroTangent() : InfinitePEPS(fill(ProjectTo(state.A[1])(da[1] + da[2] + dq[1] + dq[2]), 1, 1))
        dx = if wrt === :state
            ZeroTangent()
        else
            edges = map(zero, env.edges)
            edges[NORTH] = de + de2
            edges[WEST] = de1
            C4vCTMRGEnv(fill(dc, 1, 1, 1), edges)
        end
        return dp, dx
    end
    return (result, info), back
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
