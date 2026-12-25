# Hand-written pullbacks of the C4v characteristic equations
#
# The forward map is `c4v_characteristic_equation`, at fixed sandwich and fixed (Ufp, ULfp,
# iCfp), and the pullbacks are its adjoints at the root u = 0.

"""
    c4v_characteristic_pullbacks(network, C, E, U, UL, allocator; projector_alg)

The characteristic equations `c4v_characteristic_equation` at their root u = 0 for the fixed
point `(C, E, U)` with null space `UL`, and their hand-written pullbacks there. The projector
algorithm `projector_alg` of the contraction selects how ``C^{-1}`` is computed: the corner is
diagonal for [`C4vEighProjector`](@ref), but only Hermitian for [`C4vQRProjector`](@ref).
Returns `(F, vjp_env, vjp_state)`: `vjp_env` maps `(ΔF1, ΔF2, ΔF3)` to `(ΔC, ΔE, Δu)`, and
`vjp_state` maps it to the cotangent of the state.
"""
function c4v_characteristic_pullbacks(network, C, E, U, UL, allocator; projector_alg)
    iC = _c4v_corner_inverse(projector_alg, C)
    u = zeros(storagetype(U), space(UL, numind(UL))' ← space(U, numind(U))')
    F, cache = c4v_characteristic_equation(network, C, E, u, U, UL, iC, allocator)
    EpC = cache.Ep * cache.Ch
    vjp_env, vjp_state = _characteristic_pullbacks(
        _c4v_characteristic_pullback, (; cache..., UL, iCd = iC', EpC, allocator)
    )
    return F, vjp_env, vjp_state
end

"""
    _c4v_characteristic_pullback(cache, ΔF, Val(state)) -> (ΔC, ΔE, Δu) or Δstate

Pullback of the C4v characteristic equations at their root, from the intermediates in `cache`, for
the cotangents `ΔF = (ΔF1, ΔF2, ΔF3)`: with respect to the environment for `Val(false)`, and with
respect to the state for `Val(true)`.
"""
function _c4v_characteristic_pullback(cache, (ΔF1, ΔF2, ΔF3), ::Val{state}) where {state}
    (; O, U, UL, iCd, Ch, Eh, Ep, EnVd, EpC, W, C´, E´, λC, λE, Y, allocator) = cache

    # F1 = C´/λC − Ch and F3 = Y/λC − u,  λC = ⟨Ch, C´⟩,  Y = UL' W iC
    ΔλC = -(dot(C´, ΔF1) + dot(Y, ΔF3)) / conj(λC)^2
    ΔC´ = add(Ch, ΔF1, inv(conj(λC)), ΔλC) # ΔF1 / conj(λC) + ΔλC Ch
    ΔY = ΔF3 / conj(λC)

    # C´ = project_hermitian(U' W)
    ΔC´raw = project_hermitian(ΔC´)
    ΔW = U * ΔC´raw + UL * (ΔY * iCd)

    # F2 = E´/λE − Eh,  λE = ⟨Eh, E´⟩
    ΔλE = -dot(E´, ΔF2) / conj(λE)^2
    ΔE´ = add(Eh, ΔF2, inv(conj(λE)), ΔλE) # ΔF2 / conj(λE) + ΔλE Eh

    # E´ = _project_hermitian(E´raw),  E´raw = contract_E´(U', EnVd)
    ΔE´raw = _project_hermitian_pullback(ΔE´)

    # EnVd enters E´raw and W = contract_EwCEnVd(Ep, Ch, EnVd), which is contract_EiCiEPL(EpC, EnVd)
    ΔEnVd = _c4v_EnVd_cotangent(U, ΔE´raw, allocator)
    ΔEnVd = _eiciepl_pullback_EPL!(ΔEnVd, ΔW, EpC, allocator)

    # EnVd = contract_EnVd(Eh, U, O), the network of contract_EPL
    if state
        _, _, ΔO = _epl_pullback(ΔEnVd, Eh, U, O, allocator, Val(true), Val((false, false)))
        return _state_cotangent(fill(ΔO, 1, 1), fill(O, 1, 1))
    end
    ΔEh_EnVd, ΔU_EnVd, _ = _epl_pullback(ΔEnVd, Eh, U, O, allocator)

    # the other paths to Ch, Eh and U: through λC, λE, C´, E´raw and W
    ΔCh = add(C´, ΔF1, -1, conj(ΔλC)) # conj(ΔλC) C´ - ΔF1
    ΔEh = add(E´, ΔF2, -1, conj(ΔλE)) # conj(ΔλE) E´ - ΔF2
    ΔU = W * ΔC´raw'
    ΔU = _c4v_U_cotangent!(ΔU, EnVd, ΔE´raw, allocator)
    ΔEpC = _eiciepl_pullback_EiCi(ΔW, EnVd, allocator)
    ΔCh = mul!(ΔCh, Ep', ΔEpC, true, true)
    ΔEp = ΔEpC * Ch'
    ΔEh = add!(ΔEh, _physical_flip_pullback(ΔEp))
    ΔEh = add!(ΔEh, ΔEh_EnVd)
    ΔU = add!(ΔU, ΔU_EnVd)

    # input projections: C → project_hermitian(C), E → _project_hermitian(E), U = Ufp + UL u
    ΔC = project_hermitian(ΔCh)
    ΔE = _project_hermitian_pullback(ΔEh)
    Δu = add!(UL' * ΔU, ΔF3, -1)
    return ΔC, ΔE, Δu
end

# cotangents through E´raw = contract_E´(U', EnVd): of EnVd, and of U added to ΔU
@generated function _c4v_EnVd_cotangent(U::EdgeTensor{S, N}, ΔE´, allocator) where {S, N}
    ΔEnVd_e = _leftprojector_expr(:ΔEnVd, :NNW, :E, N - 1)
    U_e = _edge_expr(:U, :NNW, :W, :W, N - 1)
    ΔE´_e = _edge_expr(:ΔE´, :W, :E, :S, N - 1)
    return macroexpand(
        @__MODULE__, :(return @tensor allocator = allocator $ΔEnVd_e := $U_e * $ΔE´_e)
    )
end
@generated function _c4v_U_cotangent!(ΔU::EdgeTensor{S, N}, EnVd, ΔE´, allocator) where {S, N}
    ΔU_e = _edge_expr(:ΔU, :NNW, :W, :W, N - 1)
    EnVd_e = _leftprojector_expr(:EnVd, :NNW, :E, N - 1)
    ΔE´_e = _edge_expr(:ΔE´, :W, :E, :S, N - 1)
    return macroexpand(
        @__MODULE__, :(return @tensor allocator = allocator $ΔU_e += $EnVd_e * conj($ΔE´_e))
    )
end
