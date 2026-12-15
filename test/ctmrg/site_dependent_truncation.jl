using Test, Random
using TestExtras: @testinferred
using TensorKit
using PEPSKit

"""Orient a bond space as required by `truncspace`."""
nondual(V) = isdual(V) ? flip(V) : V

"""Read the truncation space of every environment bond."""
edgespaces(env) = map(e -> nondual(space(e, 1)), env.edges)

"""Vary the target dimension by bond while keeping all U(1) sectors present."""
smaller(V::ComplexSpace, k) = ℂ^(dim(V) - (k % 3))
smaller(V, k) = U1Space(c => max(dim(V, c) - (k % 3), 1) for c in sectors(V))

Random.seed!(20261102)
PA = U1Space(-1 => 1, 0 => 1)
PB = U1Space(0 => 1, 1 => 1)
Vpeps = U1Space(-1 => 1, 0 => 1, 1 => 1)
Venv = U1Space(-1 => 2, 0 => 3, 1 => 2)
peps_u1 = InfinitePEPS(randn, ComplexF64, [PA PB; PB PA], [Vpeps Vpeps'; Vpeps' Vpeps], [Vpeps Vpeps'; Vpeps' Vpeps])
peps_rect = InfinitePEPS(randn, ComplexF64, fill(ℂ^2, 2, 3), [ℂ^2 ℂ^3 ℂ^2; ℂ^3 ℂ^2 ℂ^3], [ℂ^3 ℂ^2 ℂ^2; ℂ^2 ℂ^3 ℂ^3])

@testset "SiteDependentTruncation of the environment bonds, $name" for (name, peps, χenv) in
    (("U(1), 2 × 2", peps_u1, Venv), ("trivial, 2 × 3", peps_rect, ℂ^5))
    network = InfiniteSquareNetwork(peps)
    allocator = PEPSKit.scheduler_allocator(network)
    env0 = CTMRGEnv(randn, ComplexF64, peps, χenv)
    targets = [smaller(V, sum(Tuple(I))) for (I, V) in pairs(edgespaces(env0))]
    trunc = SiteDependentTruncation(map(truncspace, targets))

    @testset "$ctmrg_alg, $projector_alg" for ctmrg_alg in (SimultaneousCTMRG, SequentialCTMRG),
            projector_alg in (:HalfInfiniteProjector, :FullInfiniteProjector)
        alg = ctmrg_alg(; projector_alg, trunc)
        env, = @testinferred PEPSKit.ctmrg_iteration(network, env0, alg, allocator)
        @test edgespaces(env) == targets
        fixed = @testinferred PEPSKit._set_fixed_truncation(alg, env0)
        @test map(t -> t.space, fixed.projector_alg.trunc.truncs) == edgespaces(env0)
    end

    # environment bond truncations rotate along with the environment
    env, = PEPSKit.ctmrg_iteration(network, env0, SimultaneousCTMRG(; trunc), allocator)
    @testset "$rot" for rot in (rotl90, rotr90, rot180)
        @test map(t -> t.space, rot(trunc).truncs) == edgespaces(rot(env))
    end

    # FixedSpaceTruncation is a truncation to the current spaces
    projector_alg = PEPSKit.fix_spaces(SimultaneousCTMRG().projector_alg, env0)
    @test map(t -> t.space, projector_alg.trunc.truncs) == edgespaces(env0)
end

@testset "Rotating mixed environment truncations" begin
    strategies = PEPSKit.TruncationStrategy[truncrank(1), truncspace(ℂ^2), truncrank(3), truncspace(ℂ^4)]
    trunc = SiteDependentTruncation(reshape(strategies, 4, 1, 1))
    for (rot, shift) in ((rotl90, -1), (rotr90, 1), (rot180, 2))
        @test vec((@inferred rot(trunc)).truncs) == circshift(strategies, shift)
    end
end

@testset "Half turn with mixed PEPS bond truncations" begin
    space_trunc = truncspace(U1Space(0 => 1, 1 => 2); by = identity, rev = false)
    strategies = PEPSKit.TruncationStrategy[truncrank(2), space_trunc, space_trunc, truncerror(; atol = 1.0e-6)]
    trunc = SiteDependentTruncation(reshape(strategies, 2, 1, 2))
    @test rot180(trunc).truncs == rotl90(rotl90(trunc)).truncs
    @test rot180(rot180(trunc)).truncs == trunc.truncs
end

@testset "Unsupported truncations" begin
    env = CTMRGEnv(peps_rect, ℂ^5)
    # incompatible truncation array size
    for ctor in (SimultaneousCTMRG, SequentialCTMRG), (rows, cols) in ((1, 3), (2, 2))
        trunc = SiteDependentTruncation(fill(truncrank(4), 4, rows, cols))
        @test_throws DimensionMismatch leading_boundary(env, peps_rect, ctor(; trunc, maxiter = 1))
    end
    # FixedSpaceTruncation is replaced by the spaces of the initial environment in `leading_boundary`
    projector = HalfInfiniteProjector()
    @test_throws ArgumentError PEPSKit.decomposition_algorithm(projector, projector.trunc)
    # no environment coordinates in C4vCTMRG, no environment bonds in a PEPS-bond truncation
    trunc = SiteDependentTruncation(fill(truncrank(4), 4, 1, 1))
    @test_throws ArgumentError C4vCTMRG(; projector_alg = :C4vEighProjector, trunc)
    @test_throws ArgumentError C4vCTMRG(; projector_alg = :C4vQRProjector, trunc)
    @test_throws ArgumentError C4vCTMRG(; projector_alg = :C4vQRProjector, trunc = truncrank(4))
    trunc = SiteDependentTruncation(fill(truncrank(4), 2, 2, 2))
    @test_throws ArgumentError SimultaneousCTMRG(; trunc)
    @test_throws ArgumentError SequentialCTMRG(; trunc)
end
