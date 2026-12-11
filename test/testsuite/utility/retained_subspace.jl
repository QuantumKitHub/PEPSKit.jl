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
        solvers = m < n && iszero(gap) ? (:FullPullback, :TruncPullback, :Arnoldi, :GMRES, :BiCGStab) : (:FullPullback, :TruncPullback)
        @testset "$reverse" for reverse in solvers
            rrule_alg = reverse === :FullPullback ? (; alg = reverse, degeneracy_atol = 0.0) : (; alg = reverse)
            alg = factor(; fwd_alg, rrule_alg)
            alg = @set alg.fwd_alg = TruncatedAlgorithm(alg.fwd_alg, truncspace(ℂ^2))
            alg = @set alg.rrule_alg = PEPSKit.RetainedSubspace(alg.rrule_alg)
            function objective(x)
                if hermitian
                    B, U, = decompose!(copy(x), alg)
                    return real(dot(W, U * B * U'))
                end
                U, B, Vh, = decompose!(copy(x), alg)
                iB = PEPSKit.inv_squareroot(B)^2
                return real(dot(W, U * B * Vh) + dot(W', Vh' * iB * U') + dot(probe, U * iB * U'))
            end
            h = 1.0e-5
            g = only(Zygote.gradient(objective, A))
            @test storagetype(g) === storagetype(A)
            @test real(dot(g, H)) ≈ (objective(A + h * H) - objective(A - h * H)) / (2h) rtol = 1.0e-7 atol = 1.0e-8

            if m == 4 && iszero(gap) && reverse === :FullPullback
                factors, back = rrule(decompose!, copy(A), alg)
                U, Vh = hermitian ? (factors[2], factors[2]') : (factors[1], factors[3])
                B = adapt(AT, TensorMap([0.0 1; 1 0], domain(U) ← domain(U)))
                z = ZeroTangent()
                @test back(hermitian ? (B, z, z) : (z, B, z, z))[2] ≈ U * B * Vh
            end
        end
    end
end
