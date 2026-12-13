# Hand-written pullbacks of the C4v characteristic equations
#
# The reference isometry and inverse corner are fixed when differentiating at u = 0.

"""
    c4v_characteristic_pullbacks(network, C, E, U, allocator; projector_alg)

Evaluate `c4v_characteristic_equation` and its hand-written pullbacks at ``u = 0`` for the fixed point `(C, E, U)`.
The inverse corner uses the diagonal structure for [`C4vEighProjector`](@ref) and Hermitian structure for [`C4vQRProjector`](@ref).
Returns `(F, vjp_env, vjp_state)`: `vjp_env` maps `(ΔF1, ΔF2, ΔF3)` to `(ΔC, ΔE, Δu)`, and
`vjp_state` maps it to the cotangent of the state.
"""
function c4v_characteristic_pullbacks(network, C, E, U, allocator; projector_alg)
    iC = _c4v_corner_inverse(projector_alg, C)
    F, cache = c4v_characteristic_equation(network, C, E, zerovector(U), U, iC, allocator)
    EpC = cache.Ep * cache.Ch
    vjp_env, vjp_state = _characteristic_pullbacks(
        _c4v_characteristic_pullback, (; cache..., iCd = iC', EpC, allocator)
    )
    return F, vjp_env, vjp_state
end

"""Use the same adjoint projections for the C4v operator and its source since the edge projection need not be self-adjoint."""
_c4v_project_cotangents(ΔC, ΔE) = project_hermitian(ΔC), _project_hermitian_pullback(ΔE)

"""
    _c4v_characteristic_pullback(cache, ΔF, Val(state)) -> (ΔC, ΔE, Δu) or Δstate

Pullback of the C4v characteristic equations at their root, from the intermediates in `cache`, for
the cotangents `ΔF = (ΔF1, ΔF2, ΔF3)`: with respect to the environment for `Val(false)`, and with
respect to the state for `Val(true)`.
"""
function _c4v_characteristic_pullback(cache, (ΔF1, ΔF2, ΔF3), ::Val{state}) where {state}
    (; O, U, iCd, Ch, Eh, Ep, EnVd, EpC, W, C´, E´, λC, λE, Y, allocator) = cache

    # F1 = C´/λC − Ch and F3 = Y/λC − u,  λC = ⟨Ch, C´⟩,  Y = P⊥ W iC
    ΔλC = -(dot(C´, ΔF1) + dot(Y, ΔF3)) / conj(λC)^2
    ΔC´ = add(Ch, ΔF1, inv(conj(λC)), ΔλC) # ΔF1 / conj(λC) + ΔλC Ch

    # C´ = project_hermitian(U' W)
    ΔC´raw = project_hermitian(ΔC´)
    # Combine U ΔC´raw and P⊥ ΔW into a single multiplication by U.
    ΔW = scale!(ΔF3 * iCd, inv(conj(λC)))
    mul!(ΔW, U, ΔC´raw - U' * ΔW, true, true)

    # F2 = E´/λE − Eh,  λE = ⟨Eh, E´⟩
    ΔλE = -dot(E´, ΔF2) / conj(λE)^2
    ΔE´ = add(Eh, ΔF2, inv(conj(λE)), ΔλE) # ΔF2 / conj(λE) + ΔλE Eh

    # E´ = _project_hermitian(E´raw),  E´raw = contract_E´(U', EnVd)
    ΔE´raw = _project_hermitian_pullback(ΔE´)

    # EnVd enters E´raw and W = contract_EwCEnVd(Ep, Ch, EnVd), contracted with EpC = Ep Ch
    cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
    T = promote_type(scalartype(EnVd), scalartype(ΔW), scalartype(ΔE´raw))
    ΔEnVd = _temp!(temps, EnVd, allocator, T)
    @tensor allocator = allocator ΔEnVd[n wa wb sa sb; e] =
        U[n wa wb; x] * ΔE´raw[x sa sb; e] + conj(EpC[w wa wb; n]) * ΔW[w sa sb; e]

    # EnVd = contract_EnVd(Eh, U, O), the network of contract_EPL
    ΔEh_EnVd, ΔU, ΔO = _site_pullback(
        Val(:edge), ΔEnVd, Eh, U, O, allocator, Val(state), Val((!state, !state))
    )
    _release!(allocator, cp, temps)
    state && return _state_cotangent(fill(ΔO, 1, 1), fill(O, 1, 1))

    # the other paths to Ch, Eh and U: through λC, λE, C´, E´raw and W
    ΔCh = add(C´, ΔF1, -1, conj(ΔλC)) # conj(ΔλC) C´ - ΔF1
    ΔEh = add(E´, ΔF2, -1, conj(ΔλE)) # conj(ΔλE) E´ - ΔF2
    mul!(ΔU, W, ΔC´raw', true, true)
    @tensor allocator = allocator begin
        ΔU[n wa wb; x] += EnVd[n wa wb sa sb; e] * conj(ΔE´raw[x sa sb; e])
        ΔEpC[w wa wb; n] := ΔW[w sa sb; e] * conj(EnVd[n wa wb sa sb; e])
    end
    ΔCh = mul!(ΔCh, Ep', ΔEpC, true, true)
    ΔEp = ΔEpC * Ch'
    ΔEh = add!(ΔEh, _physical_flip_pullback(ΔEp))
    ΔEh = add!(ΔEh, ΔEh_EnVd)

    ΔC, ΔE = _c4v_project_cotangents(ΔCh, ΔEh)
    # Only the contribution through U is projected. The direct term from −u is unrestricted.
    Δu = mul!(ΔU, U, U' * ΔU, -1, true)
    add!(Δu, ΔF3, -1)
    return ΔC, ΔE, Δu
end
