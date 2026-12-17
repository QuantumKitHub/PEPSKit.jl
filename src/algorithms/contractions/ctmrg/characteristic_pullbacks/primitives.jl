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

"""
    _absorb_left_pullback(Δ, A, X, allocator) -> (ΔA, ΔX)

Pullback of `Y = absorb_left(A, X)` for the cotangent `Δ` of `Y`.
"""
function _absorb_left_pullback(Δ, A, X, allocator)
    ΔA = absorb_left(Δ, X')
    cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
    At = _twist_for_adjoint!(temps, A, allocator; contracted = (1,), open = 2:numind(A))
    ΔX = _absorb_left_pullback_X(Δ, At, allocator)
    _release!(allocator, cp, temps)
    return ΔA, ΔX
end
# cotangent of X in `absorb_left(A, X)`
@generated function _absorb_left_pullback_X(
        Δ::AbstractTensorMap{<:Any, S, N, 1}, A, allocator
    ) where {S, N}
    D = ntuple(virtuallabel, N - 1)
    ΔX_e = tensorexpr(:ΔX, envlabel(:out), envlabel(:in))
    Δ_e = tensorexpr(:Δ, (envlabel(:out), D...), envlabel())
    A_e = tensorexpr(:A, (envlabel(:in), D...), envlabel())
    return macroexpand(
        @__MODULE__, :(return @tensor allocator = allocator $ΔX_e := $Δ_e * conj($A_e))
    )
end
"""
    _absorb_right_pullback(Δ, A, X, allocator) -> (ΔA, ΔX)

Pullback of `Y = absorb_right(A, X)`, for a `(1, N)` map `A`, for the cotangent `Δ` of `Y`.
"""
function _absorb_right_pullback(Δ, A, X, allocator)
    ΔA = absorb_right(Δ, X')
    cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
    At = _twist_for_adjoint!(temps, A, allocator; contracted = (2,), open = (1, 3:numind(A)...))
    ΔX = _absorb_right_pullback_X(Δ, At, allocator)
    _release!(allocator, cp, temps)
    return ΔA, ΔX
end
# cotangent of X in `absorb_right(A, X)`
@generated function _absorb_right_pullback_X(
        Δ::AbstractTensorMap{<:Any, S, 1, N}, A, allocator
    ) where {S, N}
    D = ntuple(virtuallabel, N - 1)
    ΔX_e = tensorexpr(:ΔX, envlabel(:in), envlabel(:out))
    A_e = tensorexpr(:A, envlabel(), (envlabel(:in), D...))
    Δ_e = tensorexpr(:Δ, envlabel(), (envlabel(:out), D...))
    return macroexpand(
        @__MODULE__, :(return @tensor allocator = allocator $ΔX_e := conj($A_e) * $Δ_e)
    )
end

"""
    _epl_pullback(ΔEPL, E, PL, O, allocator, Val(state) = Val(false), Val(env) = Val((true, true)))
        -> (ΔE, ΔPL, ΔO)

Pullback of `EPL = contract_EPL(E, PL, O)` for the cotangent `ΔEPL`. The flags `env` select which
of `ΔE` and `ΔPL` are formed, and `state` whether the cotangent `ΔO = (Δket, Δbra)` of the
sandwich is formed; the others are `nothing`.
"""
function _epl_pullback(
        ΔEPL, E, PL, O::PEPSSandwich, allocator,
        ::Val{state} = Val(false), ::Val{env} = Val((true, true))
    ) where {state, env}
    # the twisted copies, Δ_ket and Δ_sandwich are temporaries from the allocator, freed when this
    # call returns
    cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
    A0, Ā0 = ket(O), bra(O)
    A = _twist_for_adjoint!(temps, A0, allocator; open = (4, 5), always = (1,))
    Ā = _twist_for_adjoint!(temps, Ā0, allocator; open = (4, 5))
    Tel = promote_type(scalartype(ΔEPL), scalartype(A))
    Δ_ket = _temp_contract!(
        temps, Tel, ΔEPL, ((1, 3, 5, 6), (2, 4)), false, A, ((5, 4), (1, 2, 3)), true,
        ((1, 2, 3, 4), (5, 6, 7)), allocator
    )
    @tensor allocator = allocator Δ_ket[n Wb Sb e; d Na Ea] =
        ΔEPL[n Wa Wb Sa Sb; e] * conj(A[d; Na Ea Sa Wa])
    ΔE = ΔPL = nothing
    if any(env)
        Δ_sandwich = _temp_contract!(
            temps, Tel, Δ_ket, ((1, 4, 6, 7), (5, 2, 3)), false, Ā, ((1, 5, 4), (2, 3)), false,
            ((1, 3, 5), (4, 6, 2)), allocator
        )
        @tensor allocator = allocator Δ_sandwich[n Na Nb; Ea Eb e] =
            Δ_ket[n Wb Sb e; d Na Ea] * Ā[d; Nb Eb Sb Wb]
    end
    if env[1]
        PLt = _twist_for_adjoint!(
            temps, PL, allocator; contracted = (1,), open = (4,), always = (3,)
        )
        @tensor allocator = allocator ΔE[n Na Nb; m] :=
            Δ_sandwich[n Na Nb; Ea Eb e] * conj(PLt[m Ea Eb; e])
        twist!(ΔE, _sandwich_nondual_legs(A0, Ā0, 2))
    end
    if env[2]
        Et = _twist_for_adjoint!(temps, E, allocator; contracted = (4,), open = (1,), always = (3,))
        @tensor allocator = allocator ΔPL[m Ea Eb; e] :=
            Δ_sandwich[n Na Nb; Ea Eb e] * conj(Et[n Na Nb; m])
        twist!(ΔPL, _sandwich_nondual_legs(A0, Ā0, 3))
    end
    if !state
        _release!(allocator, cp, temps)
        return ΔE, ΔPL, nothing
    end
    Āk = _twist_for_adjoint!(temps, Ā0, allocator; contracted = (1,), open = (4, 5))
    Ek = _twist_for_adjoint!(temps, E, allocator; contracted = (2,), open = (1,), always = (3,))
    PLk = _twist_for_adjoint!(temps, PL, allocator; contracted = (2,), open = (4,), always = (3,))
    Eb = _twist_for_adjoint!(temps, E, allocator; contracted = (3,), open = (1,))
    PLb = _twist_for_adjoint!(temps, PL, allocator; contracted = (3,), open = (4,))
    @tensor allocator = allocator begin
        ΔA[d; Na Ea Sa Wa] := (ΔEPL[n Wa Wb Sa Sb; e] * Āk[d; Nb Eb Sb Wb]) *
            (conj(Ek[n Na Nb; m]) * conj(PLk[m Ea Eb; e]))
        ΔĀ[d; Nb Eb Sb Wb] := conj(Δ_ket[n Wb Sb e; d Na Ea]) * (Eb[n Na Nb; m] * PLb[m Ea Eb; e])
    end
    _release!(allocator, cp, temps)
    # Δ_ket carries the ket's twist of d
    if isdual(space(A0, 1))
        twist!(ΔĀ, (1,))
    end
    return ΔE, ΔPL, (ΔA, ΔĀ)
end

"""
    _ec_pullback(ΔEC, E1C, E2, O, allocator, Val(state) = Val(false), Val(env) = Val((true, true)))
        -> (ΔE1C, ΔE2, ΔO)

Pullback of `EC = enlarge_northwest_corner(E1, C, E2, O)` with respect to `E1C = E1 * C`, `E2` and
the sandwich `O`, for the cotangent `ΔEC`. The flags `env` and `state` select the cotangents that
are formed, as in `_epl_pullback`.
"""
function _ec_pullback(
        ΔEC, E1C, E2, O::PEPSSandwich, allocator,
        ::Val{state} = Val(false), ::Val{env} = Val((true, true))
    ) where {state, env}
    # the twisted copies, Δ_ket and Δ_sandwich are temporaries from the allocator, freed when this
    # call returns
    cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
    A0, Ā0 = ket(O), bra(O)
    A = _twist_for_adjoint!(temps, A0, allocator; open = (3, 4), always = (1,))
    Ā = _twist_for_adjoint!(temps, Ā0, allocator; open = (3, 4))
    Tel = promote_type(scalartype(ΔEC), scalartype(A))
    Δ_ket = _temp_contract!(
        temps, Tel, ΔEC, ((1, 3, 4, 6), (2, 5)), false, A, ((4, 3), (1, 2, 5)), true,
        ((1, 3, 2, 4), (5, 6, 7)), allocator
    )
    @tensor allocator = allocator Δ_ket[χS χE DSb DEb; d DNt DWt] =
        ΔEC[χS DSt DSb; χE DEt DEb] * conj(A[d; DNt DEt DSt DWt])
    ΔE1C = ΔE2 = nothing
    if any(env)
        Δ_sandwich = _temp_contract!(
            temps, Tel, Δ_ket, ((1, 2, 6, 7), (5, 4, 3)), false, Ā, ((1, 3, 4), (2, 5)), false,
            ((1, 2, 4, 3), (6, 5)), allocator
        )
        @tensor allocator = allocator Δ_sandwich[χS χE DWt DNt; DWb DNb] =
            Δ_ket[χS χE DSb DEb; d DNt DWt] * Ā[d; DNb DEb DSb DWb]
    end
    if env[1]
        E2t = _twist_for_adjoint!(
            temps, E2, allocator; contracted = (1,), open = (4,), always = (3,)
        )
        @tensor allocator = allocator ΔE1C[χS DWt DWb; χ2] :=
            Δ_sandwich[χS χE DWt DNt; DWb DNb] * conj(E2t[χ2 DNt DNb; χE])
        twist!(ΔE1C, _sandwich_nondual_legs(A0, Ā0, 5))
    end
    if env[2]
        E1Ct = _twist_for_adjoint!(
            temps, E1C, allocator; contracted = (4,), open = (1,), always = (3,)
        )
        @tensor allocator = allocator ΔE2[χ2 DNt DNb; χE] :=
            conj(E1Ct[χS DWt DWb; χ2]) * Δ_sandwich[χS χE DWt DNt; DWb DNb]
        twist!(ΔE2, _sandwich_nondual_legs(A0, Ā0, 2))
    end
    if !state
        _release!(allocator, cp, temps)
        return ΔE1C, ΔE2, nothing
    end
    Āk = _twist_for_adjoint!(temps, Ā0, allocator; contracted = (1,), open = (3, 4))
    E1Ck = _twist_for_adjoint!(temps, E1C, allocator; contracted = (2,), open = (1,), always = (3,))
    E2k = _twist_for_adjoint!(temps, E2, allocator; contracted = (2,), open = (4,), always = (3,))
    E1Cb = _twist_for_adjoint!(temps, E1C, allocator; contracted = (3,), open = (1,))
    E2b = _twist_for_adjoint!(temps, E2, allocator; contracted = (3,), open = (4,))
    @tensor allocator = allocator begin
        ΔA[d; DNt DEt DSt DWt] := (ΔEC[χS DSt DSb; χE DEt DEb] * Āk[d; DNb DEb DSb DWb]) *
            (conj(E1Ck[χS DWt DWb; χ2]) * conj(E2k[χ2 DNt DNb; χE]))
        ΔĀ[d; DNb DEb DSb DWb] := conj(Δ_ket[χS χE DSb DEb; d DNt DWt]) *
            (E1Cb[χS DWt DWb; χ2] * E2b[χ2 DNt DNb; χE])
    end
    _release!(allocator, cp, temps)
    # Δ_ket carries the ket's twist of d
    if isdual(space(A0, 1))
        twist!(ΔĀ, (1,))
    end
    return ΔE1C, ΔE2, (ΔA, ΔĀ)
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
