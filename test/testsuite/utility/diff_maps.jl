using Test
using LinearAlgebra: Diagonal, diag, dot
using ChainRulesCore: rrule, AbstractZero, ZeroTangent
using ChainRulesTestUtils
using Adapt, TensorKit, Zygote
using PEPSKit: dtmap, sdiag_pow, squareroot, fourthroot, inv_squareroot

function utility_diff_maps(AT)
    # Can the rrule of dtmap be made inferable? (if check_inferred=true, tests error at the moment)
    return @testset "Differentiable maps ($AT)" begin
        test_rrule(dtmap, x -> x^3, randn(5, 5); check_inferred = false)

        @testset "Diagonal powers ($T)" for T in (Float32, ComplexF32, Float64, ComplexF64)
            s = adapt(AT, DiagonalTensorMap(T[0.25, 4], ComplexSpace(2)))
            for power in (0.5, -0.5)
                powered = sdiag_pow(s, power)
                @test storagetype(powered) === storagetype(s)
                @test powered ≈ sdiag_pow(TensorMap(s), power)
                gradient = only(Zygote.gradient(X -> real(sum(sdiag_pow(X, power).data)), s))
                @test storagetype(gradient) === storagetype(s)
                @test gradient.data ≈ power .* s.data .^ (power - 1)
            end
        end

        @testset "Small diagonal roots" begin
            s = adapt(AT, DiagonalTensorMap([1.0, 1.0e-16], ComplexSpace(2)))
            for power in (0.5, 0.25)
                gradient = only(Zygote.gradient(x -> real(sum(sdiag_pow(x, power).data)), s))
                @test gradient.data ≈ power .* s.data .^ (power - 1)
            end
            s = adapt(AT, DiagonalTensorMap([0.0, 1.0], ComplexSpace(2)))
            @test iszero(only(Zygote.gradient(x -> real(sum(sdiag_pow(x, 0).data)), s)))
        end

        @testset "Matrix roots" begin
            V = ComplexSpace(3)
            values = ComplexF64[2 + im, 2 + im, 4]
            s = adapt(AT, TensorMap(Matrix(Diagonal(values)), V ← V))
            sdiag = adapt(AT, DiagonalTensorMap(values, V))
            Welem = [1.0 2 3; 4 5 6; 7 8 9]
            W = adapt(AT, TensorMap(Welem, V ← V))

            # Literal diagonal powers discard off-diagonal variations.
            _, diagonal_back = Zygote.pullback(x -> sdiag_pow(x, 0.25), s)
            expected = conj.(0.25 .* values .^ -0.75) .* diag(Welem)
            @test only(diagonal_back(W)) ≈ adapt(AT, DiagonalTensorMap(expected, V))

            for (root, n) in ((squareroot, 2), (fourthroot, 4), (inv_squareroot, -2))
                C, back = rrule(root, s)
                if n > 0
                    @test C^n ≈ s
                    # Differentiate C^n = s at repeated and distinct eigenvalues.
                    G = back(W)[2]
                    @test sum(C'^k * G * C'^(n - 1 - k) for k in 0:(n - 1)) ≈ W
                else
                    @test C ≈ squareroot(inv(s))
                    reference = only(Zygote.gradient(x -> real(dot(W, squareroot(inv(x)))), s))
                    @test back(W)[2] ≈ reference
                    @test back(ZeroTangent())[2] isa AbstractZero
                end
                _, diagonal_back = Zygote.pullback(root, sdiag)
                expected = conj.((1 / n) .* values .^ (1 / n - 1)) .* diag(Welem)
                @test only(diagonal_back(W)) ≈ adapt(AT, DiagonalTensorMap(expected, V))
            end

            @testset "Inverse-root cutoff" for diagonal in (true, false)
                d = DiagonalTensorMap([1.0, 1.0e-16, 0.0], V)
                t = adapt(AT, diagonal ? d : TensorMap(d))
                seed = adapt(AT, diagonal ? one(d) : TensorMap(ones(3, 3), V ← V))
                C, back = Zygote.pullback(inv_squareroot, t)
                @test C ≈ adapt(AT, DiagonalTensorMap([1.0, 0, 0], V))
                expected = diagonal ? Diagonal([-0.5, 0, 0]) : [-0.5 1 1; 1 0 0; 1 0 0]
                @test only(back(seed)) ≈ adapt(AT, TensorMap(Matrix(expected), V ← V))
            end

            # Disabling the cutoff must also restore the small modes in the derivative.
            tiny = adapt(AT, TensorMap(Matrix(Diagonal([1.0, 1.0e-16, 1.0e-16])), V ← V))
            strict = only(Zygote.gradient(x -> real(dot(W, inv_squareroot(x; tol = 0))), tiny))
            reference = only(Zygote.gradient(x -> real(dot(W, squareroot(inv(x)))), tiny))
            @test strict ≈ reference
        end
    end
end
