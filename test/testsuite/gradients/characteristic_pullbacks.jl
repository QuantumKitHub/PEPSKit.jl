using Test
using Random
using LinearAlgebra
using PEPSKit
using TensorKit
using Zygote
using Adapt
include("gradient_utility.jl")
using PEPSKit: halfinfinite_characteristic_pullbacks, c4v_characteristic_pullbacks,
    _halfinfinite_characteristic_root, _c4v_characteristic_root, _c4v_corner_inverse,
    scheduler_allocator, halfinfinite_characteristic_equation, c4v_characteristic_equation,
    characteristic_residual_norms, absorb_inverse_roots, absorb_inverse_roots_pullback

## Compare the fixed-point sweep and characteristic-equation pullbacks with Zygote
# -------------------------------------------

sd = 20261126
ctmrg_tol = 1.0e-10
pullback_tol = 1.0e-10 # relative difference between hand-written and Zygote pullbacks
# characteristic equations at the converged environment, as in the rule
residual_tol = 1.0e2 * ctmrg_tol

randlike(x::AbstractTensorMap) = randn(storagetype(x), space(x))
randlike(x::AbstractArray) = map(randlike, x)

"""Compare the independent corner and edge cotangents separately."""
gradient_error(g::Tuple, ref::Tuple) = maximum(map(gradient_error, g, ref))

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

"""Compare the cached fixed-point sweep and its gauge alignment with independent AD pullbacks."""
function test_sweep_pullback(psi, env, alg, allocator)
    env = PEPSKit._fp_environment(env, alg.projector_alg)
    fixed = PEPSKit._fp_algorithm(alg)
    actual, back, _, alignment = PEPSKit._fp_sweep(Zygote.ZygoteRuleConfig(), psi, env, fixed, allocator)
    expected, reference = Zygote.pullback(psi, env) do p, x
        first(PEPSKit.ctmrg_iteration(InfiniteSquareNetwork(p), x, fixed, allocator))
    end
    @test typeof(actual)(normalize.(actual.corners), normalize.(actual.edges)) ≈ expected rtol = pullback_tol
    seed = typeof(actual)(randlike(actual.corners), randlike(actual.edges))
    signs = map(e -> randisometry(storagetype(e), space(e, 1) ← space(e, 1)), actual.edges)
    env isa C4vCTMRGEnv && fill!(signs, first(signs)) # one shared C4v gauge
    # Compare the raw sweep followed by overlap fixing to AD through the normalized sweep.
    align(x) = PEPSKit.fix_global_phases(PEPSKit.fix_relative_phases(x, signs, allocator), env)
    aligned, align_ref = Zygote.pullback(align, expected)
    @test align(actual) ≈ aligned rtol = pullback_tol
    align_back, project = alignment(actual, env, signs, allocator)
    b = align_back(project(seed))
    dp, dx = back(b, Val(:both))
    rp, rx = reference(only(align_ref(seed)))
    @test back(b, Val(:state))[1] ≈ dp
    @test gradient_error(back(b, Val(:env))[2], dx) < pullback_tol
    # Saved results must still match AD after the next call reuses the scratch space.
    back(align_back(project(2 * seed)), Val(:both))
    @test gradient_error(dp, rp) < pullback_tol
    @test gradient_error(dx, project(rx)) < pullback_tol

    if env isa C4vCTMRGEnv
        _, fold = Zygote.pullback(C4vCTMRGEnv, env.corners[1], env.edges[PEPSKit.NORTH])
        @test gradient_error(project(seed), fold(seed)) < pullback_tol
        # Both sweeps use the same edge projection. Its adjoint depends on the symmetry sector.
        e, d = env.edges[PEPSKit.NORTH], seed.edges[PEPSKit.NORTH]
        h = randlike(e)
        _, project_back = Zygote.pullback(PEPSKit._project_hermitian, e)
        @test real(dot(d, PEPSKit._project_hermitian(h))) ≈ real(dot(only(project_back(d)), h)) atol = pullback_tol
    end

    _, raw_back = Zygote.pullback(align, actual)
    @test gradient_error(b, project(only(raw_back(seed)))) < pullback_tol
    return nothing
end

function test_halfinfinite_pullbacks(psi, χ)
    Random.seed!(sd)
    alg = PEPSKit.CTMRGAlgorithm(;
        alg = :SimultaneousCTMRG, projector_alg = :HalfInfiniteProjector, tol = ctmrg_tol,
        verbosity = 1,
    )
    initial = CTMRGEnv(psi, χ)
    env, = leading_boundary(initial, psi, alg)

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
    @testset "Fixed-point sweep" begin
        test_sweep_pullback(psi, initial, alg, allocator)
    end
    return nothing
end

function test_c4v_pullbacks(psi, projector_alg, χ; isroot = true)
    Random.seed!(sd)
    alg = PEPSKit.CTMRGAlgorithm(;
        alg = :C4vCTMRG, projector_alg, tol = ctmrg_tol, maxiter = 400, verbosity = 1
    )
    initial = PEPSKit.initialize_random_c4v_env(psi, χ)
    env = isroot ? first(leading_boundary(initial, psi, alg)) : initial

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
    if projector_alg === :C4vEighProjector
        @testset "Fixed-point sweep" begin
            test_sweep_pullback(psi, initial, alg, allocator)
        end
    end
    return nothing
end

function characteristic_pullbacks(AT = Vector)
    return @testset "CTMRG pullbacks ($AT)" verbose = true begin
        fermion = Vect[FermionParity](0 => 1, 1 => 1)
        @testset "half-infinite, 2x2, $P" for (P, E, χ) in (
                (ℂ^2, ℂ^3, ℂ^8), (fermion, fermion, Vect[FermionParity](0 => 3, 1 => 3)),
            )
            Random.seed!(sd)
            psi = adapt(AT, InfinitePEPS(P, P, E; unitcell = (2, 2)))
            test_halfinfinite_pullbacks(psi, χ)
        end
        @testset "C4v, $projector_alg" for projector_alg in (:C4vEighProjector, :C4vQRProjector)
            Random.seed!(sd)
            psi = symmetrize!(adapt(AT, InfinitePEPS(ℂ^2, ℂ^2)), RotateReflect())
            test_c4v_pullbacks(psi, projector_alg, ComplexSpace(8))
        end
        # The SU(2) fixture exercises the adjoint away from a fixed point.
        @testset "C4v, real $P" for (P, V, χ, isroot) in (
                (
                    U1Space(1 // 2 => 1, -1 // 2 => 1), U1Space(0 => 1, 1 // 2 => 1, -1 // 2 => 1),
                    U1Space(0 => 2, 1 // 2 => 2, -1 // 2 => 2, 1 => 1, -1 => 1), true,
                ),
                (SU2Space(1 // 2 => 1), SU2Space(0 => 1, 1 // 2 => 1), SU2Space(0 => 2, 1 // 2 => 1, 1 => 1), false),
            )
            Random.seed!(sd)
            psi = symmetrize!(adapt(AT, InfinitePEPS(randn, Float64, P, V)), RotateReflect())
            test_c4v_pullbacks(psi, :C4vEighProjector, χ; isroot)
        end
    end
end
