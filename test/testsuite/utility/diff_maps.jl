using Test
using Random: MersenneTwister
using LinearAlgebra: Diagonal, dot
using ChainRulesCore: rrule, AbstractZero, ZeroTangent
using ChainRulesTestUtils
using Adapt, TensorKit, Zygote
using PEPSKit: dtmap, sdiag_pow, squareroot, fourthroot, inv_squareroot

function utility_diff_maps(AT)
    return @testset "Differentiable maps ($AT)" begin
        if AT === Vector
            test_rrule(dtmap, x -> x^3, randn(5, 5); check_inferred = false)
        end
        @testset "Diagonal powers ($T)" for T in (Float32, ComplexF32, Float64, ComplexF64)
            d, V = T[1.0e-16, 0.25, 4], ℂ^3
            s = adapt(AT, DiagonalTensorMap(d, V))
            for p in (0.25, 0.5, -0.5)
                y = sdiag_pow(s, p)
                g = only(Zygote.gradient(x -> real(sum(sdiag_pow(x, p).data)), s))
                expected = p .* d .^ (p - 1)
                p < 0 && (expected[1] = 0) # Only inverse powers apply the cutoff.
                @test storagetype(y) === storagetype(g) === storagetype(s)
                @test y ≈ sdiag_pow(TensorMap(s), p)
                @test all(isapprox.(g.data, adapt(AT, expected)))
            end
        end
        zero_mode = adapt(AT, DiagonalTensorMap([0.0, 1.0], ℂ^2))
        @test iszero(only(Zygote.gradient(x -> real(sum(sdiag_pow(x, 0).data)), zero_mode)))

        @testset "Matrix roots" begin
            V = U1Space(0 => 3, 1 => 1)
            values = ComplexF64[2 + im, 2 + im, 4, 3]
            sdiag = adapt(AT, DiagonalTensorMap(values, V))
            s = TensorMap(sdiag)
            probe = randn(MersenneTwister(245), Float64, V ← V)
            diagW = DiagonalTensorMap(probe).data
            W = adapt(AT, probe)
            diagonal_gradient(n) = adapt(AT, DiagonalTensorMap(conj.((1 / n) .* values .^ (1 / n - 1)) .* diagW, V))

            _, back = Zygote.pullback(x -> sdiag_pow(x, 0.25), s)
            @test only(back(W)) ≈ diagonal_gradient(4)
            for (root, n) in ((squareroot, 2), (fourthroot, 4), (inv_squareroot, -2))
                C, back = rrule(root, s)
                if n > 0
                    @test C^n ≈ s
                    # Differentiate C^n = s within each block, including the repeated doublet.
                    G = back(W)[2]
                    @test sum(C'^k * G * C'^(n - 1 - k) for k in 0:(n - 1)) ≈ W
                else
                    @test C ≈ squareroot(inv(s))
                    @test back(W)[2] ≈ only(Zygote.gradient(x -> real(dot(W, squareroot(inv(x)))), s))
                    @test back(ZeroTangent())[2] isa AbstractZero
                end
                _, back = Zygote.pullback(root, sdiag)
                @test only(back(W)) ≈ diagonal_gradient(n)
            end
        end

        @testset "Inverse-root cutoff" begin
            d = adapt(AT, DiagonalTensorMap([1.0, 1.0e-16, 0.0], ℂ^3))
            W = adapt(AT, TensorMap(ones(3, 3), ℂ^3 ← ℂ^3))
            for (t, seed, expected) in ((d, one(d), Diagonal([-0.5, 0, 0])), (TensorMap(d), W, [-0.5 1 1; 1 0 0; 1 0 0]))
                C, back = Zygote.pullback(inv_squareroot, t)
                @test C ≈ adapt(AT, DiagonalTensorMap([1.0, 0, 0], ℂ^3))
                @test only(back(seed)) ≈ adapt(AT, TensorMap(Matrix(expected), space(W)))
            end
            tiny = TensorMap(adapt(AT, DiagonalTensorMap([1.0, 1.0e-16, 1.0e-16], ℂ^3)))
            strict = only(Zygote.gradient(x -> real(dot(W, inv_squareroot(x; tol = 0))), tiny))
            @test strict ≈ only(Zygote.gradient(x -> real(dot(W, squareroot(inv(x)))), tiny))
        end
    end
end
