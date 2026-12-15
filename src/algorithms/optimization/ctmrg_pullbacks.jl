# A sweep pullback accepts Val(:env), Val(:state) or Val(:both).
# Each sweep selects its alignment rule so the source and the matvec use the same coordinates.
# The manual sweeps leave corners and edges unnormalized until overlap fixing.
# Krylov iterations only need the environment action, followed by a single state action.
# Each returned cotangent must outlive the allocator checkpoint and the next application.

"""Return the enlarged northwest corner, its pullback and the cached west edge times corner."""
function _fp_enlarge(E1, C, E2, O, allocator)
    M = E1 * C
    Q = _enlarge_northwest_corner(M, E2, O, allocator)
    QT, QS = typeof(Q), space(Q)
    function back(write!, ::Val{wrt}) where {wrt}
        cp = allocator_checkpoint!(allocator)
        Δ = TensorOperations.tensoralloc(QT, QS, Val(true), allocator)
        dM, de, dO = try
            write!(Δ)
            _site_pullback(
                Val(:corner), Δ, M, E2, O, allocator, Val(wrt !== :env), Val((wrt !== :state, wrt !== :state))
            )
        finally
            tensorfree!(Δ, allocator)
            allocator_reset!(allocator, cp)
        end
        wrt === :state && return ZeroTangent(), ZeroTangent(), ZeroTangent(), dO
        return ProjectTo(E1)(dM * C'), ProjectTo(C)(E1' * dM), de, wrt === :env ? ZeroTangent() : dO
    end
    return Q, back, M
end

"""Return the compressed north edge, its pullback and the cached partial contraction with the left projector."""
function _fp_edge(E, PL, PR, O, allocator)
    EPL = contract_EPL(E, PL, O, allocator)
    edge = contract_PREPL(PR, EPL, allocator)
    function back(Δ, ::Val{wrt}) where {wrt}
        cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
        try
            dEPL = _temp!(temps, EPL, allocator)
            dPR = zerovector(PR)
            _prepl_pullback!(dPR, dEPL, Δ, PR, EPL, allocator)
            de, dPL, dO = _site_pullback(
                Val(:edge), dEPL, E, PL, O, allocator, Val(wrt !== :env), Val((wrt !== :state, true))
            )
            return de, dPL, dPR, dO
        finally
            _release!(allocator, cp, temps)
        end
    end
    return edge, back, EPL
end

"""Keep the adjoint lazy for bosons and give it a consistent storage type when twists are possible."""
function _twisted_adjoint(A, legs = filter(i -> isdual(space(A', i)), codomainind(A')))
    BraidingStyle(sectortype(A)) isa Bosonic && return A'
    return twist(A', legs; copy = true)
end

"""Cache balanced half-infinite projectors and reuse the retained-subspace SVD adjoint."""
function _fp_projectors(Q, Qnext, alg::SVDAdjoint, prepare_frames)
    H = half_infinite_environment(Q, Qnext)
    invnorm = inv(norm(H))
    (U, S, V, _), factors, frame = _retained_factors(scale!(H, invnorm), alg, prepare_frames)
    R, bR = rrule(inv_squareroot, S)
    X, Y = Qnext * V', U' * Q
    PL, PR = X * R, R * Y
    # For fermions the half-infinite contraction twists dual legs on the shared bond.
    _, legs = _twist_for_adjoint_legs(Qnext, (), codomainind(Qnext))
    Xt, Yt = twist(X, legs), _twisted_adjoint(Y, legs)
    function back(dPL, dPR, corner, z, update)
        dX, dY = dPL * R', R' * dPR
        # Positive rescaling of H cancels in the normalized corners and edges.
        # Pull the remaining factor 1 / norm(H) through the linear spectral adjoint.
        dS = scale!(bR(X' * dPL + dPR * Y')[2], invnorm)
        dU = scale!(ProjectTo(U)(Q * dY'), invnorm)
        dV = scale!(ProjectTo(V)(dX' * Qnext), invnorm)
        (L, Rh), next_frame = factors(dU, dS, dV, z, update)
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
    return (; PL, PR, back, frame)
end

"""Compress a corner and cache the two partial contractions needed for the projector cotangents."""
function _fp_corner(Q, PL, PR)
    L = _twisted_adjoint(PR)
    R = twistdual(PL, codomainind(PL))
    X = L' * Q
    Xt = _twisted_adjoint(X)
    Yt = twistdual!(Q * R, codomainind(Q))
    function back!(dPL, dPR, dC)
        mul!(dPL, Xt, dC, true, true)
        mul!(dPR, dC, Yt', true, true)
        return L * dC
    end
    return X * R, back!
end

"""Differentiate a fixed-space sweep with AD for schemes without a manual adjoint."""
function _fp_sweep(config, state, env, alg::CTMRGAlgorithm, prepare_frames, allocator)
    sweep(p, x) = first(ctmrg_iteration(InfiniteSquareNetwork(p), x, alg, allocator))
    result, pb = rrule_via_ad(config, sweep, state, env)
    function back(Δ, ::Val)
        _, dp, dx = pb(Δ)
        return dp, dx
    end
    return result, back, nothing, _fp_alignment
end

"""Build the simultaneous sweep adjoint at the supplied boundary."""
function _fp_sweep(
        config, state::InfinitePEPS, env::CTMRGEnv, alg::SimultaneousCTMRG{<:HalfInfiniteProjector},
        prepare_frames, allocator
    )
    network = InfiniteSquareNetwork(state)
    coordinates = eachcoordinate(env, 1:4)
    nr, nc = size(network)
    O = _north_sandwiches(network, coordinates)
    enlarged = map(coordinates) do co
        q = EnlargedCorner(network, env, co)
        _fp_enlarge(q.E_1, q.C, q.E_2, O[co...], allocator)
    end
    Q = map(first, enlarged)
    """Build one projector pullback in the coordinate order of the forward step."""
    function projector(co)
        next = _next_coordinate(co, nr, nc)
        svd_alg = decomposition_algorithm(alg.projector_alg, co, next)
        return _fp_projectors(Q[co...], Q[next...], svd_alg, prepare_frames)
    end
    P = Base.promote_op(projector, eltype(coordinates))
    projectors = map!(projector, similar(coordinates, P), coordinates)
    PL, PR = map(p -> p.PL, projectors), map(p -> p.PR, projectors)
    compressed = map(coordinates) do co
        C, corner_back! = _fp_corner(Q[co...], PL[co...], PR[_prev_coordinate(co, nr, nc)...])
        E, edge_back, _ = _fp_edge(
            env.edges[_above(co, nr, nc)...], PL[co...], PR[_left_projector(co, nr, nc)...], O[co...], allocator
        )
        (; C, E, corner_back!, edge_back)
    end
    result = CTMRGEnv(map(x -> x.C, compressed), map(x -> x.E, compressed))
    function back(Δ, which::Val{wrt}, z = nothing) where {wrt}
        dPL, dPR = similar(PL), similar(PR)
        dC = wrt === :state ? nothing : similar(env.corners)
        dE = wrt === :state ? nothing : similar(env.edges)
        dO = wrt === :env ? nothing : similar(O)
        for co in coordinates
            c = compressed[co...]
            de, dl, dr, da = c.edge_back(Δ.edges[co...], which)
            dPL[co...] = dl
            dPR[_left_projector(co, nr, nc)...] = dr
            wrt === :state || (dE[_above(co, nr, nc)...] = de)
            wrt === :env || (dO[co...] = da)
        end
        corner_terms = map(coordinates) do co
            prev = _prev_coordinate(co, nr, nc)
            return compressed[co...].corner_back!(dPL[co...], dPR[prev...], Δ.corners[co...])
        end
        parts = broadcast(projectors, dPL, dPR, corner_terms, z) do p, dl, dr, dc, frame
            return p.back(dl, dr, dc, frame, Val(wrt !== :state))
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
            wrt === :env || _add_localsandwich!(dO[co...], da, true, true)
        end
        dx = wrt === :state ? ZeroTangent() : CTMRGEnv(dC, dE)
        dx_frame = isnothing(z) || wrt === :state ? dx : (dx, map(p -> p.frame, parts))
        dp = wrt === :env ? ZeroTangent() : _state_pullback_sum(dO, O, scalartype(state), coordinates)
        return dp, dx_frame
    end
    frame = isnothing(first(projectors).frame) ? nothing : map(p -> p.frame, projectors)
    return result, back, frame, _fp_alignment
end

"""Check the Hermitian coordinates and edge copies used by the fused C4v pullback."""
function _check_c4v_fp_environment(env::C4vCTMRGEnv)
    C, E = env.corners[1], env.edges[NORTH]
    C ≈ C' || throw(ArgumentError("C4v FP requires a Hermitian fixed-point corner."))
    E ≈ physical_flip(_dag(E)) ||
        throw(ArgumentError("C4v FP requires a north edge invariant under Hermitian reflection."))
    Ew = physical_flip(E)
    env.edges[EAST] ≈ E && env.edges[SOUTH] ≈ Ew && env.edges[WEST] ≈ Ew ||
        throw(ArgumentError("C4v FP requires the east edge to equal the north edge and the south and west edges to be its physical flip."))
    return nothing
end

"""Pull back a C4v eigensweep in the independent corner and north edge coordinates."""
function _fp_sweep(
        config, state::InfinitePEPS, env::C4vCTMRGEnv, alg::C4vCTMRG{<:C4vEighProjector},
        prepare_frames, allocator
    )
    _check_c4v_fp_environment(env)
    O = InfiniteSquareNetwork(state)[1, 1]
    C, E, Ew = env.corners[1], env.edges[NORTH], env.edges[WEST]
    Q, bQ, EwC = _fp_enlarge(Ew, C, E, O, allocator)
    H = project_hermitian!(Q)
    nH = norm(H)
    0 < nH < Inf || throw(ArgumentError("C4v FP cannot normalize the enlarged corner. Its norm is $nH."))
    Hn = scale!(H, inv(nH))
    eigh_alg = decomposition_algorithm(alg.projector_alg, alg.projector_alg.trunc)
    (D, U, _), factor, frame = _retained_factors(Hn, eigh_alg, prepare_frames)
    Eraw, bE, EPL = _fp_edge(E, U, U', O, allocator)
    """Pull back the edge and Q * U through their shared site contraction on Hermitian variations."""
    function env_back(ΔC, ΔE, z)
        cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
        try
            dEPL = _temp!(temps, EPL, allocator)
            dPR = zerovector(U')
            _prepl_pullback!(dPR, dEPL, ΔE, U', EPL, allocator)
            # Reflection makes the two edge projector cotangents adjoints of each other.
            X, next = factor(ΔC / nH, scale!(dPR, 2 / nH)', z, Val(true))
            dEwC = _eiciepl_pullback!(dEPL, X, EwC, EPL, allocator)
            de, _, _ = _site_pullback(Val(:edge), dEPL, E, U, O, allocator, Val(false), Val((true, false)))
            add!(de, _physical_flip_pullback(dEwC * C'))
            dx = _c4v_project_cotangents(Ew' * dEwC, de)
            return ZeroTangent(), isnothing(z) ? dx : (dx, next)
        finally
            _release!(allocator, cp, temps)
        end
    end
    function back((ΔC, ΔE), which::Val{wrt}, z = nothing) where {wrt}
        dE = _project_hermitian_pullback(ΔE)
        wrt === :env && return env_back(ΔC, dE, z)
        # State variations need not preserve C4v, so keep both paths for the state pullback.
        de, dl, dr, da = bE(dE, which)
        # The normalized corner and isometry are invariant under positive scaling of H.
        X, next_frame = factor(
            ΔC / nH, scale!(VI.add!!(dl, dr'), inv(nH)), z, Val(wrt !== :state)
        )
        de1, dc, de2, dq = bQ(which) do dH
            project_hermitian!(mul!(dH, X, U'))
        end
        dp = InfinitePEPS(fill(ProjectTo(state.A[1])(da[1] + da[2] + dq[1] + dq[2]), 1, 1))
        wrt === :state && return dp, ZeroTangent()
        # The west edge entering the enlarged corner is a flipped copy of the north edge.
        dx = _c4v_project_cotangents(dc, VI.add!!(VI.add!!(de, de2), _physical_flip_pullback(de1)))
        return dp, isnothing(z) ? dx : (dx, next_frame)
    end
    return C4vCTMRGEnv(D, _project_hermitian(Eraw)), back, frame, _c4v_fp_alignment
end

"""Pull back `x / dot(r, x)` with the reference tensor held fixed."""
_fp_phase_back(d, x, r, a) = ProjectTo(x)(scale!(add(d, r, -dot(x, d) / conj(a)), inv(conj(a))))

"""Fold the four edge sources once and apply the shared C4v gauge to one edge per iteration."""
function _c4v_fp_alignment(env, reference, gauges, allocator)
    C, E = reference.corners[1], reference.edges[NORTH]
    σ = first(gauges)
    function gauge_back(fix, x, r)
        relative = fix(x, σ, σ, allocator)
        a = dot(r, relative)
        return d -> fix(_fp_phase_back(d, relative, r, a), σ', σ', allocator)
    end
    corner_back = gauge_back(fix_gauge_corner, env.corners[1], C)
    edge_back = gauge_back(fix_gauge_edge, env.edges[NORTH], E)
    back((dc, de)) = (corner_back(dc), edge_back(de))
    return back, Δ -> _c4v_project_cotangents(_c4v_env_pullback(Δ, C, E)...)
end

"""Cache the adjoint of frozen relative gauges and differentiable global overlap fixing."""
function _fp_alignment(env, reference, gauges, allocator)
    relative, (corners, edges) = _gauge_overlaps(env, reference, gauges, allocator)
    inverse_gauges = adjoint.(gauges)
    function back(Δ)
        dc = map(_fp_phase_back, Δ.corners, relative.corners, reference.corners, corners)
        de = map(_fp_phase_back, Δ.edges, relative.edges, reference.edges, edges)
        return apply_bond_gauges(_rebuild_env(relative, dc, de), inverse_gauges, allocator)
    end
    return back, Δ -> _boundary_source(Δ, reference)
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
