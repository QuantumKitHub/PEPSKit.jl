# Hand-written pullbacks of the half-infinite characteristic equations
#
# The forward map is `halfinfinite_characteristic_equation`, at fixed sandwiches and fixed
# (iSfp, Ufp, Vfp), and the pullbacks are its adjoints at the root u = v = 0. Every forward
# step has its own adjoint, in the forward's per-coordinate structure.

"""
    halfinfinite_characteristic_pullbacks(network, C, E, s, U, V, iSfp, allocator)

The characteristic equations `halfinfinite_characteristic_equation` at their root u = v = 0
for the fixed point `(C, E, s, U, V)` with inverse singular values `iSfp`, and their
hand-written pullbacks there. Returns `(F, vjp_env, vjp_state)`: `vjp_env` maps `(ΔF1, …, ΔF5)` to
`(ΔC, ΔE, Δu, Δs, Δv)`, and `vjp_state` maps it to the cotangent of the state.
"""
function halfinfinite_characteristic_pullbacks(network, C, E, s, U, V, iSfp, allocator)
    iSfp_diag = real.(DiagonalTensorMap.(iSfp))
    F, cache = halfinfinite_characteristic_equation(
        network, C, E, zerovector.(U), s, zerovector.(V), U, V, iSfp_diag, allocator
    )
    EiCiEPLt = map(X -> twistdual(X, codomainind(X)), cache.EiCiEPL)
    PLpartt = map(X -> twistdual(X, codomainind(X)), cache.PLpart)
    root_back(roots) = map(r -> _root_pullback(r, _root_kernel(fourthroot, r)), roots)
    backR, backL = root_back(cache.isqsR), root_back(cache.isqsL)
    vjp_env, vjp_state = _characteristic_pullbacks(
        _halfinfinite_characteristic_pullback, (; cache..., EiCiEPLt, PLpartt, backR, backL, allocator)
    )
    return F, vjp_env, vjp_state
end

# legs of EPL twisted in its adjoints in `contract_PREPL` and `contract_EiCiEPL`
_eplt_legs(EPL) = _twist_for_adjoint_legs(EPL, (1, 2, 3), (4, 5, 6))

"""
    _prepl_pullback!(ΔPR, ΔEPL, ΔE´, PR, EPL, allocator) -> (ΔPR, ΔEPL)

Write the cotangent of `EPL` and add the cotangent of `PR` for `E´ = contract_PREPL(PR, EPL)`.
"""
function _prepl_pullback!(ΔPR, ΔEPL, ΔE´, PR, EPL, allocator)
    # the twisted copies and ΔPRc are temporaries from the allocator
    cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
    PRt = _twist_for_adjoint!(temps, PR, allocator; contracted = (2, 3, 4), open = (1,))
    contracted, open = _eplt_legs(EPL)
    ΔE´t = _twisted!(temps, ΔE´, open .- 2, allocator)
    ΔPRc = isempty(contracted) ? ΔPR : zerovector!(_temp!(temps, ΔPR, allocator))
    @tensor allocator = allocator ΔPRc[x; a b c] += ΔE´t[x s1 s2; e] * conj(EPL[a b c s1 s2; e])
    isempty(contracted) || add!(ΔPR, twist!(ΔPRc, contracted .+ 1))
    @tensor allocator = allocator ΔEPL[a b c s1 s2; e] = conj(PRt[x; a b c]) * ΔE´[x s1 s2; e]
    _release!(allocator, cp, temps)
    return ΔPR, ΔEPL
end
"""
    _eiciepl_pullback!(ΔEPL, Δ, EiCi, EPL, allocator, Val(env) = Val(true)) -> ΔEiCi

Pullback of `EiCiEPL = contract_EiCiEPL(EiCi, EPL)` for the cotangent `Δ`: adds the cotangent of
`EPL` to `ΔEPL`, and returns that of `EiCi` if `env`, otherwise `nothing`.
"""
function _eiciepl_pullback!(ΔEPL, Δ, EiCi, EPL, allocator, ::Val{env} = Val(true)) where {env}
    # the twisted copies are temporaries from the allocator
    cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
    EiCit = _twist_for_adjoint!(temps, EiCi, allocator; contracted = (2, 3, 4), open = (1,))
    contracted, open = _eplt_legs(EPL)
    @tensor allocator = allocator ΔEPL[a b c s1 s2; e] += Δ[x s1 s2; e] * conj(EiCit[x b c; a])
    if !env
        _release!(allocator, cp, temps)
        return nothing
    end
    Δt = _twisted!(temps, Δ, open .- 2, allocator)
    @tensor allocator = allocator ΔEiCi[x b c; a] := Δt[x s1 s2; e] * conj(EPL[a b c s1 s2; e])
    _release!(allocator, cp, temps)
    return twist!(ΔEiCi, map(i -> i == 1 ? 4 : i, contracted))
end

"""
    _halfinfinite_characteristic_pullback(cache, ΔF, Val(state)) -> (ΔC, ΔE, Δu, Δs, Δv) or Δstate

Pullback of the half-infinite characteristic equations at their root, from the intermediates in
`cache`, for the cotangents `ΔF = (ΔF1, …, ΔF5)`: with respect to the environment for
`Val(false)`, and with respect to the state for `Val(true)`.
"""
function _halfinfinite_characteristic_pullback(cache, ΔF, ::Val{state}) where {state}
    (;
        coordinates, nrows, ncols, C, E, s, U, V, iSfp, is, isqsR, isqsL, Ud, Vd, iCi, Or, EC,
        PRpart, PR, PLpart, PL, EiCi, EPL, EiCiEPL, C´, E´, s´, λC, λE, λs, PREC, Y3, Y5,
        EiCiEPLt, PLpartt, backR, backL, allocator,
    ) = cache
    ΔF1, ΔF2, ΔF3, ΔF4, ΔF5 = ΔF

    # accumulate in the common scalar type; cotangents of real inputs are projected at the end
    T = promote_type(
        scalartype(C[1]), scalartype(U[1]), scalartype(V[1]), scalartype(EC[1]),
        map(d -> scalartype(first(d)), ΔF)...
    )
    # Each residual contains minus its own variable.
    ΔC, ΔE, Δu, Δs, Δv = map((C, E, U, s, V), ΔF) do X, dF
        return state ? nothing : map((x, d) -> scale!(similar(x, T), d, -1), X, dF)
    end
    # the cotangents of the intermediates are temporaries from the allocator, freed when this
    # call returns
    cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
    temp_zeros_like(X) = map(x -> zerovector!(_temp!(temps, x, allocator, T)), X)
    ΔEiCiEPL = temp_zeros_like(EiCiEPL)
    ΔEPL = map(x -> _temp!(temps, x, allocator, T), EPL)
    ΔPR = temp_zeros_like(PR)
    ΔPLpart = temp_zeros_like(PLpart)
    ΔEC = temp_zeros_like(EC)
    ΔEiCi, ΔiCi, Δis, ΔisqsR, ΔisqsL = map((EiCi, iCi, is, isqsR, isqsL)) do X
        return state ? nothing : temp_zeros_like(X)
    end
    ΔO = state ? map(o -> map(x -> zerovector(x, T), o), Or) : nothing

    for co in coordinates
        prev = _prev_coordinate(co, nrows, ncols)
        next = _next_coordinate(co, nrows, ncols)
        lp = _left_projector(co, nrows, ncols)
        lv = _leftvec_invfroot_indices(co, nrows, ncols)
        rv = _rightvec_invfroot_indices(co, nrows, ncols)

        # F1 = C´/λC − C,  C´ = PR[prev] EiCiEPL
        ΔλC = -dot(C´[co...], ΔF1[co...]) / conj(λC[co...])^2
        state || add!(ΔC[co...], C´[co...], conj(ΔλC))
        ΔC´ = add(C[co...], ΔF1[co...], inv(conj(λC[co...])), ΔλC) # ΔF1 / conj(λC) + ΔλC C
        mul!(ΔPR[prev...], ΔC´, EiCiEPLt[co...]', true, true)
        _mul_adj_twistdual!(ΔEiCiEPL[co...], PR[prev...], ΔC´)

        # F2 = E´/λE − E,  E´ = contract_PREPL(PR[lp], EPL)
        ΔλE = -dot(E´[co...], ΔF2[co...]) / conj(λE[co...])^2
        state || add!(ΔE[co...], E´[co...], conj(ΔλE))
        ΔE´ = add(E[co...], ΔF2[co...], inv(conj(λE[co...])), ΔλE) # ΔF2 / conj(λE) + ΔλE E
        _prepl_pullback!(ΔPR[lp...], ΔEPL[co...], ΔE´, PR[lp...], EPL[co...], allocator)

        # F4 = s´/λs − s,  s´ = PR PLpart; and the λs parts of F3, F5
        Δλs = -dot(s´[co...], ΔF4[co...]) / conj(λs[co...])^2
        Δλs += -dot(Y3[co...], ΔF3[co...]) / conj(λs[co...])^2
        Δλs += -dot(Y5[co...], ΔF5[co...]) / conj(λs[co...])^2
        state || add!(Δs[co...], s´[co...], conj(Δλs))
        Δs´ = add(s[co...], ΔF4[co...], inv(conj(λs[co...])), Δλs) # ΔF4 / conj(λs) + Δλs s
        mul!(ΔPR[co...], Δs´, PLpartt[co...]', true, true)
        _mul_adj_twistdual!(ΔPLpart[co...], PR[co...], Δs´)

        # F3 = perp_u(absorb_left(EiCiEPL, isqsR[lv])) iSfp/λs − u; ΔA3 is the cotangent of
        # the absorbed term
        ΔA3 = _temp!(temps, U[co...], allocator, T)
        mul!(ΔA3, ΔF3[co...], iSfp[co...]', inv(conj(λs[co...])), false)
        mul!(ΔA3, U[co...], U[co...]' * ΔA3, -1, true)
        ΔEiCiEPL_co = _absorb_left_pullback!(
            state ? nothing : ΔisqsR[lv...], ΔA3, EiCiEPL[co...], isqsR[lv...], allocator
        )
        add!(ΔEiCiEPL[co...], ΔEiCiEPL_co)

        # F5 = iSfp perp_v(absorb_right(PREC, isqsL[rv]))/λs − v,  PREC = PR EC[next]; ΔA5 is
        # the cotangent of the absorbed term
        ΔA5 = _temp!(temps, V[co...], allocator, T)
        mul!(ΔA5, iSfp[co...]', ΔF5[co...], inv(conj(λs[co...])), false)
        mul!(ΔA5, ΔA5 * V[co...]', V[co...], -1, true)
        ΔPREC = _absorb_right_pullback!(
            state ? nothing : ΔisqsL[rv...], ΔA5, PREC[co...], isqsL[rv...], allocator
        )
        _mul_twistdual_adj!(ΔPR[co...], ΔPREC, EC[next...])
        _mul_adj_twistdual!(ΔEC[next...], PR[co...], ΔPREC)
    end

    for co in coordinates
        # EiCiEPL = contract_EiCiEPL(EiCi, EPL)
        ΔEiCi_co = _eiciepl_pullback!(
            ΔEPL[co...], ΔEiCiEPL[co...], EiCi[co...], EPL[co...], allocator, Val(!state)
        )
        if !state
            add!(ΔEiCi[co...], ΔEiCi_co)
        end
    end

    for co in coordinates
        ab = _above(co, nrows, ncols)
        next = _next_coordinate(co, nrows, ncols)
        ps = _proj_sinv_indices(co, nrows, ncols)
        lv = _leftvec_invfroot_indices(co, nrows, ncols)
        rv = _rightvec_invfroot_indices(co, nrows, ncols)

        # EPL = contract_EPL(E[ab], PL, Or)
        ΔE_ab, ΔPL, ΔO_co = _site_pullback(
            Val(:edge), ΔEPL[co...], E[ab...], PL[co...], Or[co...], allocator,
            Val(state), Val((!state, true))
        )
        if state
            ΔO[co...] = _add_localsandwich(ΔO[co...], ΔO_co)
        else
            add!(ΔE[ab...], ΔE_ab)
        end

        # PL = absorb_left(PLpart, is[ps])
        Δis_ps = state ? nothing : Δis[ps...]
        ΔPLpart_co = _absorb_left_pullback!(Δis_ps, ΔPL, PLpart[co...], is[ps...], allocator)
        add!(ΔPLpart[co...], ΔPLpart_co)
        # PLpart = EC[next] Vd
        mul!(ΔEC[next...], ΔPLpart[co...], Vd[co...]', true, true)

        # PR = absorb_right(PRpart, is[ps]),  PRpart = Ud EC
        ΔPRpart = _absorb_right_pullback!(Δis_ps, ΔPR[co...], PRpart[co...], is[ps...], allocator)
        mul!(ΔEC[co...], Ud[co...]', ΔPRpart, true, true)

        state && continue
        # Ud = absorb_right(U', isqsR[lv]),  Vd = absorb_left(V', isqsL[rv]),
        # U = Ufp + perp_u(u),  V = Vfp + perp_v(v)
        ΔUd = ΔPRpart * EC[co...]'
        ΔVd = EC[next...]' * ΔPLpart[co...]
        ΔUdag = _absorb_right_pullback!(ΔisqsR[lv...], ΔUd, U[co...]', isqsR[lv...], allocator)
        ΔVdag = _absorb_left_pullback!(ΔisqsL[rv...], ΔVd, V[co...]', isqsL[rv...], allocator)
        mul!(add!(Δu[co...], ΔUdag'), U[co...], U[co...]' * ΔUdag', -1, true)
        mul!(add!(Δv[co...], ΔVdag'), ΔVdag' * V[co...]', V[co...], -1, true)
    end

    for co in coordinates
        # EC = enlarge_northwest_corner(E[left], iCi[above_left], E[ab], Or), whose first two
        # factors are EiCi
        ab = _above(co, nrows, ncols)
        ΔEiCi_co, ΔE_ab, ΔO_co = _site_pullback(
            Val(:corner), ΔEC[co...], EiCi[co...], E[ab...], Or[co...], allocator,
            Val(state), Val((!state, !state))
        )
        if state
            ΔO[co...] = _add_localsandwich(ΔO[co...], ΔO_co)
        else
            add!(ΔE[ab...], ΔE_ab)
            add!(ΔEiCi[co...], ΔEiCi_co)
        end
    end
    if state
        _release!(allocator, cp, temps)
        return _state_pullback_sum(ΔO, Or, T, coordinates)
    end

    for co in coordinates
        # EiCi = E[l] iCi[al]
        l = _left(co, nrows, ncols)
        al = _above_left(co, nrows, ncols)
        mul!(ΔE[l...], ΔEiCi[co...], iCi[al...]', true, true)
        mul!(ΔiCi[al...], E[l...]', ΔEiCi[co...], true, true)
    end

    for co in coordinates
        # iCi = is[prev] C is
        prev = _prev_coordinate(co, nrows, ncols)
        add!(ΔC[co...], is[prev...]' * ΔiCi[co...] * is[co...]')
        add!(Δis[prev...], ΔiCi[co...] * (C[co...] * is[co...])')
        add!(Δis[co...], (is[prev...] * C[co...])' * ΔiCi[co...])
    end

    for co in coordinates
        # isqsR = fourthroot(is' is),  isqsL = fourthroot(is is'),  is = inv(s)
        ΔtR = backR[co...](ΔisqsR[co...])[2]
        ΔtL = backL[co...](ΔisqsL[co...])[2]
        is_co = is[co...]
        add!(Δis[co...], is_co * (ΔtR + ΔtR') + (ΔtL + ΔtL') * is_co)
        add!(Δs[co...], is_co' * Δis[co...] * is_co', -1)
    end
    _release!(allocator, cp, temps)
    return _project_like(ΔC, C), _project_like(ΔE, E), _project_like(Δu, U),
        _project_like(Δs, s), _project_like(Δv, V)
end

"""
    _state_pullback_sum(ΔO, Or, T, coordinates) -> Δstate

The cotangent of the state from the cotangents `ΔO` of the rotated sandwiches `Or`: each is rotated
back and summed over the four directions in scalar type `T`.
"""
function _state_pullback_sum(ΔO, Or, T, coordinates)
    Os = Or[1, :, :]
    ΔOs = map(O -> map(x -> zerovector(x, T), O), Os)
    for (dir, r, c) in coordinates
        Δc = ΔO[dir, r, c]
        for _ in 1:(dir - 1)
            Δc = _rotr90_localsandwich(Δc)
        end
        ΔOs[r, c] = _add_localsandwich(ΔOs[r, c], Δc)
    end
    return _state_cotangent(ΔOs, Os)
end
