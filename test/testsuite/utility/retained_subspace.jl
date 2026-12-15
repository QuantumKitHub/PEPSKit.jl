using Test, Random, LinearAlgebra
using Accessors, Adapt, ChainRulesCore, Zygote
using PEPSKit, TensorKit
using MatrixAlgebraKit: TruncatedAlgorithm

function utility_retained_subspace(AT; eigh_alg = :QRIteration)
    return @testset "Retained subspaces ($AT)" begin
        test_retained_subspaces(AT, EighAdjoint; fwd_alg = (; alg = eigh_alg))
        test_retained_subspaces(AT, SVDAdjoint)
        test_augmented_svd_frames(AT)
    end
end

"""Check both Sylvester equations when the discarded subspace fits in the preconditioner."""
function test_augmented_svd_frames(AT)
    return @testset "Right-preconditioned SVD frames" begin
        rng = MersenneTwister(245)
        L, N = SU2Space(0 => 4, 1 // 2 => 3), SU2Space(0 => 5, 1 // 2 => 2)
        keep = SU2Space(0 => 2, 1 // 2 => 1)
        A = adapt(AT, randn(rng, ComplexF64, L ← N))
        alg = SVDAdjoint(; rrule_alg = (; alg = :TruncPullback))
        alg = @set alg.fwd_alg = TruncatedAlgorithm(alg.fwd_alg, truncspace(keep))
        (U, S, Vh, _), back, z = @inferred PEPSKit._augmented_frames(copy(A), alg)
        R = A - U * S * Vh
        dU, dVh = (adapt(AT, randn(rng, ComplexF64, space(t))) for t in (U, Vh))
        Cu, Cv = U' * dU, Vh * dVh'

        # With an exact frame inverse, the first update solves the isolated frame system.
        _, b = back(z, Val(true), dU, dVh, Cu, Cv)
        _, next = back(b, Val(true), dU, dVh, Cu, Cv)
        (X, Yh), _ = back(b, Val(false), dU, dVh, Cu, Cv)
        @test next ≈ b
        @test X * S - R * Yh' ≈ dU - U * Cu
        @test Yh' * S - R' * X ≈ dVh' - Vh' * Cv

        # The same truncation splits the degenerate spectrum of the identity.
        @test_throws "No spectral gap at the SVD cutoff" PEPSKit._augmented_frames(adapt(AT, id(ComplexF64, L)), alg)
    end
end

"""Check retained frames by finite differences and isolate an off-diagonal perturbation of an exact doublet."""
function test_retained_subspaces(AT, factor; fwd_alg = (;))
    hermitian = factor === EighAdjoint
    decompose! = hermitian ? eigh_trunc! : svd_trunc!
    sizes = hermitian ? ((4, 4),) : ((4, 5), (5, 4))
    rng = MersenneTwister(245)
    return @testset "Retained subspace, $m × $n, gap $gap" for (m, n) in sizes, gap in (0.0, 1.0e-10)
        spectrum = [2 + gap, 2, hermitian ? -0.5 : 0.5, 0.1]
        data = complex.(diagm(m, n, 0 => spectrum))
        if !iszero(gap)
            L = randisometry(rng, ComplexF64, (m, m))
            data = L * data * (hermitian ? L : randisometry(rng, ComplexF64, (n, n)))'
        end
        A = adapt(AT, TensorMap(hermitian ? (data + data') / 2 : data, ℂ^m ← ℂ^n))
        H, W, probe = (adapt(AT, randn(rng, ComplexF64, V)) for V in (space(A), space(A), ℂ^m ← ℂ^m))
        hermitian && (H = (H + H') / 2)
        solvers = hermitian ? (:FullPullback, :TruncPullback) : (:FullPullback, :TruncPullback, :Arnoldi, :GMRES, :BiCGStab)
        @testset "$reverse" for reverse in solvers
            rrule_alg = reverse === :FullPullback ? (; alg = reverse, degeneracy_atol = 0.0) : (; alg = reverse)
            alg = factor(; fwd_alg, rrule_alg)
            alg = @set alg.fwd_alg = TruncatedAlgorithm(alg.fwd_alg, truncspace(ℂ^2))
            alg = @set alg.rrule_alg = PEPSKit.RetainedSubspace(alg.rrule_alg)
            function objective(x, alg)
                if hermitian
                    B, U, = decompose!(copy(x), alg)
                    return real(dot(W, U * B * U'))
                end
                U, B, Vh, = decompose!(copy(x), alg)
                iB = PEPSKit.inv_squareroot(B)^2
                return real(dot(W, U * B * Vh) + dot(W', Vh' * iB * U') + dot(probe, U * iB * U'))
            end
            h = 1.0e-5
            # Also exercise nonconsecutive signed eigenvalues or the rectangular null space.
            ranks = reverse === :FullPullback ? (2, hermitian ? 3 : 4) : (2,)
            for rank in ranks
                truncated = @set alg.fwd_alg.trunc = truncspace(ℂ^rank)
                f(x) = objective(x, truncated)
                g = only(Zygote.gradient(f, A))
                @test storagetype(g) === storagetype(A)
                # Richardson extrapolation cancels the leading error in the central difference.
                central_difference(δ) = (f(A + δ * H) - f(A - δ * H)) / (2δ)
                fd = (4 * central_difference(h / 2) - central_difference(h)) / 3
                @test real(dot(g, H)) ≈ fd rtol = 1.0e-7 atol = 1.0e-8
            end

            if iszero(gap) && reverse === :FullPullback
                factors, back = rrule(decompose!, copy(A), alg)
                U, Vh = hermitian ? (factors[2], factors[2]') : (factors[1], factors[3])
                B = adapt(AT, TensorMap([0.0 1; 1 0], domain(U) ← domain(U)))
                z = ZeroTangent()
                @test back(hermitian ? (B, z, z) : (z, B, z, z))[2] ≈ U * B * Vh
            end
        end
    end
end
