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

        @testset "Matrix roots" begin
            V = ComplexSpace(3)
            # Repeated and distinct eigenvalues
            values = ComplexF64[2 + im, 2 + im, 4]
            # allow all elements to vary
            s = adapt(AT, TensorMap(Matrix(Diagonal(values)), V ← V))
            # allow only diagonal elements to vary
            sdiag = adapt(AT, DiagonalTensorMap(values, V))
            # real gradient, complex input
            Welem = [1.0 2 3; 4 5 6; 7 8 9]
            W = adapt(AT, TensorMap(Welem, V ← V))

            # n-th root (n = 2, 4)
            for (root, n) in ((squareroot, 2), (fourthroot, 4))
                C, back = rrule(root, s)
                G = back(W)[2]
                @test C^n ≈ s
                # Differentiate C^n = s: ∑ₖ (C†)^{k} G (C†)^{n-1-k} = W
                @test sum(C'^k * G * C'^(n - 1 - k) for k in 0:(n - 1)) ≈ W
                @test back(ZeroTangent())[2] isa AbstractZero

                _, diagonal_back = rrule(root, sdiag)
                expected = conj.((1 / n) .* values .^ (1 / n - 1)) .* diag(Welem)
                @test diagonal_back(W)[2] ≈ adapt(AT, DiagonalTensorMap(expected, V))
            end

            # inverse n-th roots (n = 2)
            C, back = rrule(inv_squareroot, s)
            @test C ≈ squareroot(inv(s))
            reference = only(Zygote.gradient(x -> real(dot(W, squareroot(inv(x)))), s))
            @test back(W)[2] ≈ reference
            @test back(ZeroTangent())[2] isa AbstractZero
            _, diagonal_back = rrule(inv_squareroot, sdiag)
            expected = conj.(-0.5 .* values .^ -1.5) .* diag(Welem)
            @test diagonal_back(W)[2] ≈ adapt(AT, DiagonalTensorMap(expected, V))
        end
    end
end
