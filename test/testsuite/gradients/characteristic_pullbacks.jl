using Test
using Random
using LinearAlgebra
using PEPSKit
using TensorKit
using Zygote
using ChainRulesCore: rrule_via_ad, ProjectTo
include("gradient_utility.jl")
using PEPSKit: halfinfinite_characteristic_pullbacks, c4v_characteristic_pullbacks,
    _halfinfinite_characteristic_root, _c4v_characteristic_root, _c4v_corner_inverse,
    scheduler_allocator, halfinfinite_characteristic_equation, c4v_characteristic_equation,
    characteristic_residual_norms, absorb_inverse_roots, absorb_inverse_roots_pullback, squareroot,
    fourthroot

## Test the hand-written pullbacks of the characteristic equations against Zygote
# -------------------------------------------

sd = 20261126
ctmrg_tol = 1.0e-10
pullback_tol = 1.0e-10 # relative difference between hand-written and Zygote pullbacks
# characteristic equations at the converged environment, as in the rule
residual_tol = 1.0e2 * ctmrg_tol

randlike(x::AbstractTensorMap) = randn(scalartype(x), space(x))
randlike(x::AbstractArray) = map(randlike, x)

function compare_pullbacks(vjp_env, vjp_state, pb_env, pb_full, ΔF)
    env, state = vjp_env(ΔF), vjp_state(ΔF)
    # A later Krylov matvec must leave both saved cotangents intact.
    vjp_env(map(x -> 2 * x, ΔF))
    for (h, a) in zip(env, pb_env(ΔF))
        @test gradient_error(h, a) < pullback_tol
    end
    @test gradient_error(state.A, pb_full(ΔF)[1].A) < pullback_tol
    return nothing
end

# finite-difference check of the `squareroot` and `fourthroot` rules, which give the adjoints of
# the matrix roots at a positive diagonal argument
function test_root_rrule(f, fref, t; h = 1.0e-5)
    dense(x) = x isa DiagonalTensorMap ? TensorMap(x) : x
    y, pb = rrule_via_ad(Zygote.ZygoteRuleConfig(), f, t)
    Δy = randlike(dense(y))
    Δt = dense(pb(Δy)[2])
    δ = dense(ProjectTo(t)(randlike(dense(t))))
    fd = (fref(dense(t) + h * δ) - fref(dense(t) - h * δ)) / 2h
    @test real(dot(Δt, δ)) ≈ real(dot(Δy, fd)) rtol = 1.0e-6
    return nothing
end

function test_halfinfinite_pullbacks(psi, χ)
    Random.seed!(sd)
    alg = PEPSKit.CTMRGAlgorithm(;
        alg = :SimultaneousCTMRG, projector_alg = :HalfInfiniteProjector, tol = ctmrg_tol,
        verbosity = 1,
    )
    env, = leading_boundary(CTMRGEnv(psi, χ), psi, alg)

    # the root of the characteristic equations, as in the `ImplicitGradient` rule
    network = InfiniteSquareNetwork(psi)
    allocator = scheduler_allocator(psi)
    (; C̃, Ẽ, s, U, V, is) = _halfinfinite_characteristic_root(psi, env, alg, allocator)
    u, v = zerovector.(U), zerovector.(V)

    F0, vjp_env, vjp_state = halfinfinite_characteristic_pullbacks(
        network, C̃, Ẽ, s, U, V, is, allocator
    )
    @test all(<(residual_tol), characteristic_residual_norms(alg.projector_alg, F0, s))
    iSfp = real.(DiagonalTensorMap.(is))
    function F(n, C′, E′, u′, s′, v′)
        return first(
            halfinfinite_characteristic_equation(n, C′, E′, u′, s′, v′, U, V, iSfp, allocator)
        )
    end
    _, pb_env = Zygote.pullback(
        (C′, E′, u′, s′, v′) -> F(network, C′, E′, u′, s′, v′), C̃, Ẽ, u, s, v
    )
    _, pb_full = Zygote.pullback(
        (A, C′, E′, u′, s′, v′) -> F(InfiniteSquareNetwork(A), C′, E′, u′, s′, v′),
        psi, C̃, Ẽ, u, s, v
    )
    compare_pullbacks(vjp_env, vjp_state, pb_env, pb_full, randlike.(F0))

    # the absorption of the inverse roots that the rule backpropagates through
    (Cn, En), pb_absorb = Zygote.pullback(absorb_inverse_roots, C̃, Ẽ, s)
    ΔCn, ΔEn = randlike(Cn), randlike(En)
    hand = absorb_inverse_roots_pullback(ΔCn, ΔEn, C̃, Ẽ, s, allocator)
    for (h, a) in zip(hand, pb_absorb((ΔCn, ΔEn)))
        @test gradient_error(h, a) < pullback_tol
    end
    return nothing
end

function test_c4v_pullbacks(psi, projector_alg, χ; isroot = true)
    Random.seed!(sd)
    alg = PEPSKit.CTMRGAlgorithm(;
        alg = :C4vCTMRG, projector_alg, tol = ctmrg_tol, maxiter = 400, verbosity = 1
    )
    env, = leading_boundary(PEPSKit.initialize_random_c4v_env(psi, χ), psi, alg)

    # the root of the characteristic equations, as in the `ImplicitGradient` rule
    network = InfiniteSquareNetwork(psi)
    allocator = scheduler_allocator(psi)
    (; C, E, U, UL) = _c4v_characteristic_root(psi, env, alg, allocator)
    u = zeros(storagetype(U), space(UL, numind(UL))' ← space(U, numind(U))')

    F0, vjp_env, vjp_state = c4v_characteristic_pullbacks(
        network, C, E, U, UL, allocator; projector_alg = alg.projector_alg
    )
    isroot && @test all(<(residual_tol), characteristic_residual_norms(alg.projector_alg, F0, C))
    iC = _c4v_corner_inverse(alg.projector_alg, C)
    F(n, C′, E′, u′) = first(c4v_characteristic_equation(n, C′, E′, u′, U, UL, iC, allocator))
    _, pb_env = Zygote.pullback((C′, E′, u′) -> F(network, C′, E′, u′), C, E, u)
    _, pb_full = Zygote.pullback(
        (A, C′, E′, u′) -> F(InfiniteSquareNetwork(A), C′, E′, u′), psi, C, E, u
    )
    compare_pullbacks(vjp_env, vjp_state, pb_env, pb_full, randlike.(F0))
    return nothing
end

function characteristic_pullbacks()
    return @testset "Hand-written pullbacks of the characteristic equations" verbose = true begin
        roots = ((squareroot, sqrt), (fourthroot, sqrt ∘ sqrt))
        @testset "$(nameof(f)) rule" for (f, fref) in roots
            Random.seed!(sd)
            t = DiagonalTensorMap(0.5 .+ rand(5), U1Space(0 => 2, 1 => 3))
            # real and diagonal, as the singular values
            test_root_rrule(f, fref, t)
            # complex and dense, as `s`
            test_root_rrule(f, fref, copy!(similar(t, ComplexF64, space(t)), t))
        end
        @testset "half-infinite, bosonic 2x2 PEPS" begin
            Random.seed!(sd)
            psi = InfinitePEPS(fill(ComplexSpace(2), 2, 2), fill(ComplexSpace(2), 2, 2))
            test_halfinfinite_pullbacks(psi, ComplexSpace(8))
        end
        @testset "half-infinite, fermionic 2x2 PEPS" begin
            Random.seed!(sd)
            V = Vect[FermionParity](0 => 1, 1 => 1)
            psi = InfinitePEPS(fill(V, 2, 2), fill(V, 2, 2))
            test_halfinfinite_pullbacks(psi, Vect[FermionParity](0 => 3, 1 => 3))
        end
        @testset "C4v, $projector_alg" for projector_alg in (:C4vEighProjector, :C4vQRProjector)
            Random.seed!(sd)
            psi = symmetrize!(InfinitePEPS(ComplexSpace(2), ComplexSpace(2)), RotateReflect())
            test_c4v_pullbacks(psi, projector_alg, ComplexSpace(8))
        end
        @testset "C4v, C4vEighProjector, real U(1) PEPS" begin
            Random.seed!(sd)
            V = U1Space(0 => 1, 1 // 2 => 1, -1 // 2 => 1)
            P = U1Space(1 // 2 => 1, -1 // 2 => 1)
            psi = symmetrize!(InfinitePEPS(randn, Float64, P, V), RotateReflect())
            χ = U1Space(0 => 2, 1 // 2 => 2, -1 // 2 => 2, 1 => 1, -1 => 1)
            test_c4v_pullbacks(psi, :C4vEighProjector, χ)
        end
        @testset "C4v, C4vEighProjector, real SU(2) PEPS" begin
            Random.seed!(sd)
            V = SU2Space(0 => 1, 1 // 2 => 1)
            P = SU2Space(1 // 2 => 1)
            psi = symmetrize!(InfinitePEPS(randn, Float64, P, V), RotateReflect())
            χ = SU2Space(0 => 2, 1 // 2 => 1, 1 => 1)
            # `symmetrize!` does not make this state C4v-invariant, so CTMRG does not converge; the
            # pullbacks are compared away from the root, where they hold as well
            test_c4v_pullbacks(psi, :C4vEighProjector, χ; isroot = false)
        end
    end
end
