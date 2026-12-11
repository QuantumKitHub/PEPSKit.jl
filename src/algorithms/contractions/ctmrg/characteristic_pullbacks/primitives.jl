# Adjoints of the contractions shared by the hand-written pullbacks of the characteristic equations
#
# Adjoints are taken in Re⟨·,·⟩, the ChainRules convention. For fermions they follow TensorKit's
# `tensorcontract!` rrule: in the adjoint with respect to X, every other factor is twisted on its
# legs contracted with X if they are not dual, and on its open legs if they are; a leg between
# ket and bra keeps one twist.

"""
    _twist_for_adjoint!(temps, B, allocator; contracted = (), open = (), always = ()) -> B′

Twist the factor `B` as it enters the adjoint of a contraction with respect to another factor:
on its legs `contracted` with that factor if they are not dual, on its `open` legs if they are
dual, and on the legs `always` regardless of duality. Returns `B` itself when nothing is twisted,
otherwise a temporary from `allocator` recorded in `temps`.
"""
function _twist_for_adjoint!(temps, B, allocator; contracted = (), open = (), always = ())
    BraidingStyle(sectortype(B)) isa Bosonic && return B
    inds = vcat(
        filter(i -> !isdual(space(B, i)), collect(contracted)),
        filter(i -> isdual(space(B, i)), collect(open)),
        collect(always),
    )
    return _twisted!(temps, B, inds, allocator)
end
"""
    _twisted!(temps, B, inds, allocator) -> B′

Return `B` twisted on the legs `inds`: `B` itself if that is trivial, otherwise a temporary from
`allocator` recorded in `temps`.
"""
function _twisted!(temps, B, inds, allocator)
    (isempty(inds) || BraidingStyle(sectortype(B)) isa Bosonic) && return B
    return twist!(_temp!(temps, B, allocator), B, inds)
end
"""
    _temp!(temps, X, allocator, TX = scalartype(X)) -> t

Return an uninitialized temporary from `allocator` with the space of `X` and scalar type `TX`, and
record it in `temps`.
"""
function _temp!(temps, X, allocator, TX = scalartype(X))
    t = tensoralloc_add(TX, X, (codomainind(X), domainind(X)), false, Val(true), allocator)
    push!(temps, t)
    return t
end

"""Allocate zero cotangents for intermediate tensors within the current allocator checkpoint."""
function _temp_zeros_like!(temps, X, allocator, T = scalartype(first(X)))
    return map(x -> zerovector!(_temp!(temps, x, allocator, T)), X)
end

"""
    _temp_contract!(temps, T, A, pA, conjA, B, pB, conjB, pAB, allocator) -> t

Return an uninitialized temporary from `allocator` with scalar type `T` for the output of the
contraction of `A` and `B`, from the arguments of `tensoralloc_contract`, and record it in `temps`.
"""
function _temp_contract!(temps, T, A, pA, conjA, B, pB, conjB, pAB, allocator)
    t = tensoralloc_contract(T, A, pA, conjA, B, pB, conjB, pAB, Val(true), allocator)
    push!(temps, t)
    return t
end
"""
    _release!(allocator, cp, temps)

Free the temporaries `temps` that a pullback took from `allocator`, and reset `allocator` to the
checkpoint `cp`.
"""
function _release!(allocator, cp, temps)
    foreach(t -> tensorfree!(t, allocator), temps)
    allocator_reset!(allocator, cp)
    return nothing
end
"""
    _twist_for_adjoint_legs(B, contracted, open) -> (legs in contracted, legs in open)

The legs that `_twist_for_adjoint!(temps, B, allocator; contracted, open)` twists, empty for
bosonic sectors.
"""
function _twist_for_adjoint_legs(B, contracted, open)
    BraidingStyle(sectortype(B)) isa Fermionic || return (), ()
    return filter(i -> !isdual(space(B, i)), collect(contracted)),
        filter(i -> isdual(space(B, i)), collect(open))
end
"""
    _mul_adj_twistdual!(ΔX, PR, Δ) -> ΔX

Add `twistdual(PR' * Δ, codomainind(ΔX))` to `ΔX`: the pullback with respect to `X` of
`_contract_PR_PL(PR, X)` and `_contract_PR_M(PR, X)`, which for fermions equal
`PR * twistdual(X, codomainind(X))`.
"""
function _mul_adj_twistdual!(ΔX, PR, Δ)
    BraidingStyle(sectortype(ΔX)) isa Fermionic || return mul!(ΔX, PR', Δ, true, true)
    M = PR' * Δ
    return add!(ΔX, twistdual!(M, codomainind(M)))
end
"""
    _mul_twistdual_adj!(ΔP, Δ, X) -> ΔP

Add `Δ * twistdual(X, codomainind(X))'` to `ΔP`: the pullback with respect to `P` of
`_contract_PR_PL(P, X)` and `_contract_PR_M(P, X)`.
"""
function _mul_twistdual_adj!(ΔP, Δ, X)
    BraidingStyle(sectortype(X)) isa Fermionic || return mul!(ΔP, Δ, X', true, true)
    # the legs of Δ X' that meet the legs `twistdual` twists in X
    legs = numout(Δ) .+ filter(i -> isdual(space(X, i)), collect(codomainind(X)))
    return add!(ΔP, twist!(Δ * X', legs))
end
# the legs 2 (ket) and 3 (bra) of a cotangent whose ket and bra leg `k`, respectively, is not dual
_sandwich_nondual_legs(A, Ā, k) = filter(i -> !isdual(space(i == 2 ? A : Ā, k)), [2, 3])

"""Pull back `absorb_left(A, X)` and accumulate the weight cotangent when `ΔX` is supplied."""
function _absorb_left_pullback!(ΔX, Δ, A, X, allocator)
    Xd = X'
    @tensor allocator = allocator ΔA[a b c; x] := Xd[a; a′] * Δ[a′ b c; x]
    isnothing(ΔX) && return ΔA
    cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
    At = _twist_for_adjoint!(temps, A, allocator; contracted = (1,), open = 2:numind(A))
    @tensor allocator = allocator ΔX[a; a′] += Δ[a b c; x] * conj(At[a′ b c; x])
    _release!(allocator, cp, temps)
    return ΔA
end
"""Pull back `absorb_right(A, X)` for a right projector and accumulate the weight cotangent when `ΔX` is supplied."""
function _absorb_right_pullback!(ΔX, Δ, A, X, allocator)
    Xd = X'
    @tensor allocator = allocator ΔA[x; a b c] := Δ[x; a′ b c] * Xd[a′; a]
    isnothing(ΔX) && return ΔA
    cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
    At = _twist_for_adjoint!(temps, A, allocator; contracted = (2,), open = (1, 3:numind(A)...))
    @tensor allocator = allocator ΔX[a′; a] += conj(At[x; a′ b c]) * Δ[x; a b c]
    _release!(allocator, cp, temps)
    return ΔA
end

"""Pull back `contract_EPL` to the edge, left projector and site sandwich."""
_epl_pullback(Δ, E, PL, O, allocator, flags...) =
    _site_pullback(Val(:edge), Δ, E, PL, O, allocator, flags...)

"""Pull back an enlarged northwest corner to the two boundary factors `E1 * C` and `E2` and the site sandwich."""
_ec_pullback(Δ, E1C, E2, O, allocator, flags...) =
    _site_pullback(Val(:corner), Δ, E1C, E2, O, allocator, flags...)

"""
Pull a site contraction back to its two boundary factors and its ket/bra pair, as selected by `env` and `state`.
For both geometries, `ΔLR[i la lb; ra rb j]` groups the legs of the left and right boundary factors.
"""
function _site_pullback(
        ::Val{geometry}, Δ, L, R, O::PEPSSandwich, allocator,
        ::Val{state} = Val(false), ::Val{env} = Val((true, true))
    ) where {geometry, state, env}
    corner = geometry === :corner
    cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
    try
        A0, Ā0 = ket(O), bra(O)
        open = corner ? (3, 4) : (4, 5)
        A = _twist_for_adjoint!(temps, A0, allocator; open, always = (1,))
        Ā = _twist_for_adjoint!(temps, Ā0, allocator; open)
        T = promote_type(scalartype(Δ), scalartype(A))
        # Store the ket contraction in its natural order so the bra can reuse it.
        pΔ = corner ? ((1, 3, 4, 6), (2, 5)) : ((1, 3, 5, 6), (2, 4))
        pA = corner ? ((4, 3), (1, 2, 5)) : ((5, 4), (1, 2, 3))
        K = _temp_contract!(temps, T, Δ, pΔ, false, A, pA, true, ((1, 2, 3, 4), (5, 6, 7)), allocator)
        if corner
            @tensor allocator = allocator K[i Sb j Eb; d Na Wa] = Δ[i Sa Sb; j Ea Eb] * conj(A[d; Na Ea Sa Wa])
        else
            @tensor allocator = allocator K[i Wb Sb j; d Na Ea] = Δ[i Wa Wb Sa Sb; j] * conj(A[d; Na Ea Sa Wa])
        end
        if any(env)
            ΔLR = _temp_contract!(
                temps, T, L, ((1, 2, 3), (4,)), false, R, ((1,), (2, 3, 4)), false,
                ((1, 2, 3), (4, 5, 6)), allocator
            )
            if corner
                @tensor allocator = allocator ΔLR[i Wa Wb; Na Nb j] = K[i Sb j Eb; d Na Wa] * Ā[d; Nb Eb Sb Wb]
            else
                @tensor allocator = allocator ΔLR[i Na Nb; Ea Eb j] = K[i Wb Sb j; d Na Ea] * Ā[d; Nb Eb Sb Wb]
            end
        end
        ΔL = ΔR = nothing
        if env[1]
            Rt = _twist_for_adjoint!(temps, R, allocator; contracted = (1,), open = (4,), always = (3,))
            @tensor allocator = allocator ΔL[i la lb; m] := ΔLR[i la lb; ra rb j] * conj(Rt[m ra rb; j])
            twist!(ΔL, _sandwich_nondual_legs(A0, Ā0, corner ? 5 : 2))
        end
        if env[2]
            Lt = _twist_for_adjoint!(temps, L, allocator; contracted = (4,), open = (1,), always = (3,))
            @tensor allocator = allocator ΔR[m ra rb; j] := conj(Lt[i la lb; m]) * ΔLR[i la lb; ra rb j]
            twist!(ΔR, _sandwich_nondual_legs(A0, Ā0, corner ? 2 : 3))
        end
        state || return ΔL, ΔR, nothing
        Āk = _twist_for_adjoint!(temps, Ā0, allocator; contracted = (1,), open)
        Lk = _twist_for_adjoint!(temps, L, allocator; contracted = (2,), open = (1,), always = (3,))
        Rk = _twist_for_adjoint!(temps, R, allocator; contracted = (2,), open = (4,), always = (3,))
        Lb = _twist_for_adjoint!(temps, L, allocator; contracted = (3,), open = (1,))
        Rb = _twist_for_adjoint!(temps, R, allocator; contracted = (3,), open = (4,))
        if corner
            @tensor allocator = allocator begin
                ΔA[d; Na Ea Sa Wa] := (Δ[i Sa Sb; j Ea Eb] * Āk[d; Nb Eb Sb Wb]) *
                    (conj(Lk[i Wa Wb; m]) * conj(Rk[m Na Nb; j]))
                ΔĀ[d; Nb Eb Sb Wb] := conj(K[i Sb j Eb; d Na Wa]) * (Lb[i Wa Wb; m] * Rb[m Na Nb; j])
            end
        else
            @tensor allocator = allocator begin
                ΔA[d; Na Ea Sa Wa] := (Δ[i Wa Wb Sa Sb; j] * Āk[d; Nb Eb Sb Wb]) *
                    (conj(Lk[i Na Nb; m]) * conj(Rk[m Ea Eb; j]))
                ΔĀ[d; Nb Eb Sb Wb] := conj(K[i Wb Sb j; d Na Ea]) * (Lb[i Na Nb; m] * Rb[m Ea Eb; j])
            end
        end
        # K already carries the ket's twist of the physical leg.
        isdual(space(A0, 1)) && twist!(ΔĀ, (1,))
        return ΔL, ΔR, (ΔA, ΔĀ)
    finally
        _release!(allocator, cp, temps)
    end
end

"""
    _state_cotangent(ΔO, O) -> ΔA::InfinitePEPS

The cotangent of an `InfinitePEPS` from the cotangents `(Δket, Δbra)` of its sandwiches `O`, summed
and projected onto the scalar type of the state.
"""
function _state_cotangent(ΔO, O)
    return InfinitePEPS(
        map(ΔO, O) do (ΔA, ΔĀ), (A, _)
            return ProjectTo(A)(ΔA + ΔĀ)
        end
    )
end

"""
    _characteristic_pullbacks(pullback, cache) -> (vjp_env, vjp_state)

The pullbacks `pullback(cache, ΔF, Val(false))` with respect to the environment and
`pullback(cache, ΔF, Val(true))` with respect to the state, as closures over `cache`.
"""
function _characteristic_pullbacks(pullback, cache)
    vjp_env(ΔF) = pullback(cache, ΔF, Val(false))
    vjp_state(ΔF) = pullback(cache, ΔF, Val(true))
    return vjp_env, vjp_state
end

"""
    _project_like(Δ, X)

The cotangents `Δ` projected onto the types of the inputs `X`, elementwise.
"""
_project_like(Δ, X) = map((d, x) -> ProjectTo(x)(d), Δ, X)

"""Pull back normalization at ``y = x / n``, using `VI.add!!` to reuse an owned cotangent."""
function _normalize_pullback(Δ, y, n, combine = add)
    return ProjectTo(y)(scale!(combine(Δ, y, -real(dot(y, Δ))), inv(n)))
end

"""Pull back normalization when only the unnormalized primal is available."""
function _normalize_pullback(Δ, x)
    n = norm(x)
    return _normalize_pullback(Δ, x / n, n)
end
