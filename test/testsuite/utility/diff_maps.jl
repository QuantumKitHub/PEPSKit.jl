using Test
using LinearAlgebra: Diagonal
using ChainRulesCore: rrule, AbstractZero, ZeroTangent
using ChainRulesTestUtils
using Adapt, TensorKit, Zygote
using PEPSKit: dtmap, sdiag_pow, squareroot, fourthroot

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

        @testset "Matrix roots" begin
            V = ComplexSpace(3)
            values = ComplexF64[2 + im, 2 + im, 4] # Repeated and distinct eigenvalues.
            s = adapt(AT, TensorMap(Matrix(Diagonal(values)), V ← V))
            W = adapt(AT, TensorMap([1.0 2 3; 4 5 6; 7 8 9], V ← V)) # Real cotangent, complex primal.
            for (root, n) in ((squareroot, 2), (fourthroot, 4))
                C, back = rrule(root, s)
                G = back(W)[2]
                @test C^n ≈ s
                # Differentiate C^n = s: its adjoint sends the root's pullback back to W.
                @test sum(C'^k * G * C'^(n - 1 - k) for k in 0:(n - 1)) ≈ W
                @test back(ZeroTangent())[2] isa AbstractZero

                _, diagonal_back = rrule(root, adapt(AT, DiagonalTensorMap(values, V)))
                expected = conj.((1 / n) .* values .^ (1 / n - 1)) .* [1, 5, 9]
                @test diagonal_back(W)[2] ≈ adapt(AT, DiagonalTensorMap(expected, V))
            end
        end
    end
end
