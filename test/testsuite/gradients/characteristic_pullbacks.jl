using Test, LinearAlgebra
using PEPSKit, TensorKit, Zygote
using PEPSKit: halfinfinite_characteristic_pullbacks, c4v_characteristic_pullbacks,
    _halfinfinite_characteristic_root, _c4v_characteristic_root, _c4v_corner_inverse,
    scheduler_allocator, halfinfinite_characteristic_equation, c4v_characteristic_equation,
    characteristic_residual_norms, absorb_inverse_roots, absorb_inverse_roots_pullback
using ..PullbackFixtures: pullback_fixtures, pullback_tol, randlike, gradient_error

function characteristic_pullbacks(AT = Vector)
    return @testset "Implicit gradient characteristic pullbacks ($AT)" verbose = true begin
        projectors = (:C4vEighProjector, :C4vQRProjector)
        pullback_fixtures(AT; projectors) do ψ, initial, alg, can_converge
            env = can_converge ? first(leading_boundary(initial, ψ, alg)) : initial
            test_characteristic_pullback(ψ, env, alg, can_converge)
        end
    end
end

"""Compare the two cached actions against one joint state and environment pullback."""
function compare_pullbacks(vjp_env, vjp_state, reference, ΔF)
    env, state = vjp_env(ΔF), vjp_state(ΔF)
    # A later Krylov matvec must leave both saved cotangents intact.
    vjp_env(map(x -> 2 * x, ΔF))
    state_ref, env_ref... = reference(ΔF)
    @test gradient_error(state.A, state_ref.A) < pullback_tol
    @test gradient_error(env, env_ref) < pullback_tol
    return env
end

"""Check the half-infinite characteristic equations and absorption of inverse roots."""
function test_characteristic_pullback(ψ, env, alg::SimultaneousCTMRG, isroot)
    allocator = scheduler_allocator(ψ)
    (; C̃, Ẽ, s, U, V, is) = _halfinfinite_characteristic_root(ψ, env, alg, allocator)
    F0, vjp_env, vjp_state = halfinfinite_characteristic_pullbacks(
        InfiniteSquareNetwork(ψ), C̃, Ẽ, s, U, V, is, allocator
    )
    isroot && @test all(<(100 * alg.tol), characteristic_residual_norms(alg.projector_alg, F0, s))
    iSfp = real.(DiagonalTensorMap.(is))
    _, reference = Zygote.pullback(ψ, C̃, Ẽ, zerovector.(U), s, zerovector.(V)) do A, C′, E′, u, s′, v
        first(halfinfinite_characteristic_equation(InfiniteSquareNetwork(A), C′, E′, u, s′, v, U, V, iSfp, allocator))
    end
    compare_pullbacks(vjp_env, vjp_state, reference, randlike.(F0))

    (Cn, En), pb_absorb = Zygote.pullback(absorb_inverse_roots, C̃, Ẽ, s)
    ΔCn, ΔEn = randlike(Cn), randlike(En)
    hand = absorb_inverse_roots_pullback(ΔCn, ΔEn, C̃, Ẽ, s, allocator)
    @test gradient_error(hand, pb_absorb((ΔCn, ΔEn))) < pullback_tol
    return nothing
end

"""Check the C4v eigenvalue and QR characteristic equations, including off-root cotangents."""
function test_characteristic_pullback(ψ, env, alg::C4vCTMRG, isroot)
    allocator = scheduler_allocator(ψ)
    (; C, E, U) = _c4v_characteristic_root(ψ, env, alg, allocator)
    F0, vjp_env, vjp_state = c4v_characteristic_pullbacks(
        InfiniteSquareNetwork(ψ), C, E, U, allocator; projector_alg = alg.projector_alg
    )
    isroot && @test all(<(100 * alg.tol), characteristic_residual_norms(alg.projector_alg, F0, C))
    iC = _c4v_corner_inverse(alg.projector_alg, C)
    _, reference = Zygote.pullback(ψ, C, E, zerovector(U)) do A, C′, E′, u
        first(c4v_characteristic_equation(InfiniteSquareNetwork(A), C′, E′, u, U, iC, allocator))
    end
    ΔF = randlike.(F0)
    _, _, Δu = compare_pullbacks(vjp_env, vjp_state, reference, ΔF)
    # Along U only the direct −u term of the third equation contributes.
    @test norm(U' * (Δu + ΔF[3])) ≤ pullback_tol * norm(Δu)
    return nothing
end
