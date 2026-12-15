using Test, LinearAlgebra
using Adapt, PEPSKit, TensorKit, Zygote
using ..PullbackFixtures: pullback_fixtures, pullback_tol, randlike, gradient_error

function fixedpoint_pullbacks(AT = Vector)
    return @testset "Fixed-point sweep pullbacks ($AT)" verbose = true begin
        pullback_fixtures(AT) do ψ, initial, alg, _
            PEPSKit.check_input(leading_boundary, InfiniteSquareNetwork(ψ), initial, alg)
            test_sweep_pullback(ψ, initial, alg, PEPSKit.scheduler_allocator(ψ))
        end
        @testset "C4v input checks" begin
            ψ = adapt(AT, InfinitePEPS(randn, ComplexF32, ℂ^2, ℂ^2))
            env = PEPSKit.initialize_random_c4v_env(ψ, ℂ^4)
            check = p -> PEPSKit.check_input(leading_boundary, InfiniteSquareNetwork(p), env, C4vCTMRG())
            @test_throws "nonzero" check(0 * ψ)
            @test_throws "90° rotation" check(1.0f-14 * ψ)
            @test_throws "Hermitian reflection" check(symmetrize!(deepcopy(ψ), Rotate()))
            @test isnothing(check(symmetrize!(ψ, RotateReflect())))
            C, E = env.corners[1], env.edges[PEPSKit.NORTH]
            @test isnothing(PEPSKit._check_c4v_fp_environment(env))
            @test_throws "Hermitian fixed-point corner" PEPSKit._check_c4v_fp_environment(C4vCTMRGEnv(im * C, E))
            @test_throws "north edge" PEPSKit._check_c4v_fp_environment(C4vCTMRGEnv(C, im * E))
            env.edges[PEPSKit.WEST] = -env.edges[PEPSKit.WEST]
            @test_throws "west" PEPSKit._check_c4v_fp_environment(env)
        end
        @testset "C4v virtual spin parity" begin
            χ = SU2Space(0 => 2, 1 => 1)
            """Check the C4v input conditions for the given physical and virtual spins."""
            function check_spins(P, V)
                ψ = adapt(AT, symmetrize!(InfinitePEPS(randn, Float64, P, V), RotateReflect()))
                env = PEPSKit.initialize_random_c4v_env(ψ, χ)
                return PEPSKit.check_input(leading_boundary, InfiniteSquareNetwork(ψ), env, C4vCTMRG())
            end
            # For uniform half-integer virtual spins the ket and bra signs cancel.
            @test isnothing(check_spins(SU2Space(2 => 1), SU2Space(1 // 2 => 1)))
            @test_throws "Frobenius" check_spins(SU2Space(1 // 2 => 1), SU2Space(0 => 1, 1 // 2 => 1))
        end
    end
end

"""Compare the cached fixed-point sweep and its gauge alignment with independent AD pullbacks."""
function test_sweep_pullback(psi, env, alg, allocator)
    env = PEPSKit._gradient_environment(env, alg.projector_alg)
    fixed = PEPSKit._fp_algorithm(alg, env)
    actual, back, _, alignment = PEPSKit._fp_sweep(
        Zygote.ZygoteRuleConfig(), psi, env, fixed, PEPSKit._standalone_frames, allocator
    )
    expected, reference = Zygote.pullback(psi, env) do p, x
        first(PEPSKit.ctmrg_iteration(InfiniteSquareNetwork(p), x, fixed, allocator))
    end
    @test typeof(actual)(normalize.(actual.corners), normalize.(actual.edges)) ≈ expected rtol = pullback_tol
    seed = typeof(actual)(randlike(actual.corners), randlike(actual.edges))
    gauges = map(e -> randisometry(storagetype(e), space(e, 1) ← space(e, 1)), actual.edges)
    env isa C4vCTMRGEnv && fill!(gauges, first(gauges)) # one shared C4v gauge
    # Compare the raw sweep followed by overlap fixing to AD through the normalized sweep.
    align(x) = PEPSKit.gauge_fix(x, env, gauges, allocator)
    _, align_ref = Zygote.pullback(align, expected)
    align_back, project = alignment(actual, env, gauges, allocator)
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
        @test gradient_error(project(seed), PEPSKit._c4v_project_cotangents(fold(seed)...)) < pullback_tol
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
