using Test, LinearAlgebra
using PEPSKit, TensorKit, Zygote
using ..PullbackFixtures: pullback_fixtures, pullback_tol, randlike, gradient_error

function fixedpoint_pullbacks(AT = Vector)
    return @testset "Fixed-point sweep pullbacks ($AT)" verbose = true begin
        pullback_fixtures(AT) do ψ, initial, alg, _
            test_sweep_pullback(ψ, initial, alg, PEPSKit.scheduler_allocator(ψ))
        end
    end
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
    _, align_ref = Zygote.pullback(align, expected)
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
