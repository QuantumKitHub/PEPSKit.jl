using Test, LinearAlgebra, Random
using Accessors, ChainRulesCore, PEPSKit, TensorKit, Zygote
using MatrixAlgebraKit: TruncatedAlgorithm

@testset "Fixed-point retained subspaces" begin
    rng = MersenneTwister(245)
    unitary(n) = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
    for (m, n) in ((4, 4), (4, 5), (5, 4)), gap in (0.0, 1.0e-10)
        hermitian = m == n
        L = unitary(m)
        R = hermitian ? L : unitary(n)
        spectrum = Diagonal([2 + gap, 2.0, hermitian ? -0.5 : 0.5, 0.1])
        A = TensorMap(L[:, 1:4] * spectrum * R[:, 1:4]', ℂ^m ← ℂ^n)
        H = randn(rng, ComplexF64, space(A))
        W = randn(rng, ComplexF64, space(A))
        if hermitian
            H = (H + H') / 2
            A = (A + A') / 2
        end
        weight = randn(rng, ComplexF64, ℂ^m ← ℂ^m)
        probe = (weight + weight') / 2
        # Exercise Krylov variants at exact degeneracy; dense and Smith rules also cover a small gap.
        solvers = hermitian || !iszero(gap) ? (:FullPullback, :TruncPullback) : (:FullPullback, :TruncPullback, :Arnoldi, :GMRES, :BiCGStab)
        for reverse in solvers
            alg = (hermitian ? EighAdjoint : SVDAdjoint)(; rrule_alg = (; alg = reverse))
            alg = @set alg.fwd_alg = TruncatedAlgorithm(alg.fwd_alg, truncspace(ℂ^2))
            alg = @set alg.rrule_alg = PEPSKit.RetainedSubspace(alg.rrule_alg)
            function objective(x)
                if hermitian
                    B, U, = PEPSKit.eigh_trunc!(copy(x), alg)
                    return real(dot(W, U * B * U'))
                end
                U, B, Vh, = PEPSKit.svd_trunc!(copy(x), alg)
                Rinv = PEPSKit.inv_squareroot(B)
                # Both the truncated matrix and its pseudoinverse are independent of frame choice.
                return real(
                    dot(W, U * B * Vh) + dot(W', Vh' * Rinv * Rinv * U') +
                        dot(probe, U * Rinv * Rinv * U')
                )
            end
            h = 1.0e-5
            fd = (objective(A + h * H) - objective(A - h * H)) / (2h)
            ad = real(dot(only(Zygote.gradient(objective, A)), H))
            @test ad ≈ fd rtol = 1.0e-7 atol = 1.0e-8
        end
    end
end

@testset "Off-diagonal variation of an exact retained doublet" begin
    A = TensorMap(Matrix(Diagonal([2.0, 2.0, 1.0])), ℂ^3 ← ℂ^3)
    H = TensorMap([0.0 1 0; 1 0 0; 0 0 0], space(A))
    for factor in (EighAdjoint, SVDAdjoint)
        alg = factor(; rrule_alg = (; alg = :FullPullback, degeneracy_atol = 0.0))
        alg = @set alg.fwd_alg = TruncatedAlgorithm(alg.fwd_alg, truncspace(ℂ^2))
        alg = @set alg.rrule_alg = PEPSKit.RetainedSubspace(alg.rrule_alg)
        factors, back = rrule(factor === EighAdjoint ? PEPSKit.eigh_trunc! : PEPSKit.svd_trunc!, A, alg)
        # A perturbation confined to the doublet changes the full core and leaves both frames fixed.
        if factor === EighAdjoint
            _, u, = factors
            seed = (u' * H * u, ZeroTangent(), ZeroTangent())
        else
            u, _, vh, = factors
            seed = (ZeroTangent(), u' * H * vh', ZeroTangent(), ZeroTangent())
        end
        @test real(dot(back(seed)[2], H)) ≈ 2
    end
end
