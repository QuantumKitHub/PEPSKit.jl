using Test, Random, LinearAlgebra
using PEPSKit, TensorKit, Zygote

"""Compare a complete manual sweep and its partial VJPs with automatic differentiation."""
function test_sweep_pullback(psi, χ, algorithm)
    allocator = PEPSKit.scheduler_allocator(psi)
    config = Zygote.ZygoteRuleConfig()
    env = if algorithm isa C4vCTMRG
        e = initialize_random_c4v_env(psi, χ)
        C4vCTMRGEnv(map(c -> copy!(similar(c, scalartype(e), space(c)), c), e.corners), e.edges)
    else
        CTMRGEnv(psi, χ)
    end
    alg = PEPSKit._fp_algorithm(algorithm)
    (actual, _), back = PEPSKit._fp_sweep(config, psi, env, alg, allocator)
    (expected, _), reference = invoke(PEPSKit._fp_sweep, Tuple{Any, Any, Any, Any, Any}, config, psi, env, alg, allocator)
    @test norm(actual - expected) < 1.0e-10 * norm(expected)
    seed = typeof(actual)(
        map(x -> randn(scalartype(x), space(x)), actual.corners),
        map(x -> randn(scalartype(x), space(x)), actual.edges)
    )
    dp, dx = back(seed, Val(:both))
    rp, rx = reference(seed, Val(:both))
    @test norm(dp - rp) < 1.0e-9 * max(norm(rp), 1)
    @test norm(dx - rx) < 1.0e-9 * max(norm(rx), 1)
    @test back(seed, Val(:state))[1] ≈ dp
    @test back(seed, Val(:env))[2] ≈ dx
    # Later matvecs may reuse scratch storage, but must preserve returned cotangents.
    back(2 * seed, Val(:both))
    @test dp ≈ rp
    @test dx ≈ rx

    # Keep relative gauges fixed and differentiate the global overlaps as in FP.
    signs = map(actual.edges) do e
        a = randn(scalartype(e), space(e, 1) ← space(e, 1))
        exp(a - a')
    end
    align(x) = PEPSKit.fix_global_phases(PEPSKit.fix_relative_phases(x, signs, allocator), env)
    _, align_ref = Zygote.pullback(align, actual)
    align_back = PEPSKit._fp_alignment(actual, env, signs, allocator)
    @test norm(align_back(seed) - only(align_ref(seed))) < 1.0e-9 * max(norm(only(align_ref(seed))), 1)
    return nothing
end

@testset "Fixed-point sweep pullbacks" begin
    Random.seed!(285)
    @testset "C4v, complex" begin
        psi = symmetrize!(InfinitePEPS(ℂ^2, ℂ^2), RotateReflect())
        test_sweep_pullback(psi, ℂ^4, C4vCTMRG())
    end
    @testset "Simultaneous, 2x2" begin
        psi = InfinitePEPS(fill(ℂ^2, 2, 2), fill(ℂ^2, 2, 2))
        test_sweep_pullback(psi, ℂ^4, SimultaneousCTMRG())
    end
    @testset "Simultaneous, fermionic 2x2" begin
        V = Vect[FermionParity](0 => 1, 1 => 1)
        psi = InfinitePEPS(fill(V, 2, 2), fill(V, 2, 2))
        test_sweep_pullback(psi, Vect[FermionParity](0 => 2, 1 => 2), SimultaneousCTMRG())
    end
    @testset "C4v, real SU(2)" begin
        V, P = SU2Space(0 => 1, 1 // 2 => 1), SU2Space(1 // 2 => 1)
        psi = symmetrize!(InfinitePEPS(randn, Float64, P, V), RotateReflect())
        test_sweep_pullback(psi, SU2Space(0 => 2, 1 // 2 => 1, 1 => 1), C4vCTMRG())
    end
end
