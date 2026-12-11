using Test
using Random
using LinearAlgebra
using TensorKit
using ChainRulesCore, Zygote
using Accessors
using PEPSKit
using Adapt
using MatrixAlgebraKit: TruncatedAlgorithm, diagview

include("retained_subspace.jl")

# Gauge-invariant loss function
function lossfun(A, alg, R = randn(space(A)), trunc = notrunc())
    alg = @set alg.fwd_alg = TruncatedAlgorithm(alg.fwd_alg, trunc)
    D, V, = eigh_trunc(A, alg)
    return real(dot(R, V * V')) + dot(D, D)  # Overlap with random tensor R is gauge-invariant and differentiable
end

function utility_eigh_wrapper(AT; default_alg = :QRIteration)
    return @testset "eigh_wrapper ($AT)" begin
        test_retained_subspaces(AT, EighAdjoint; fwd_alg = (; alg = default_alg))
        dtype = ComplexF64
        n = 20
        χ = 10
        trunc = truncspace(ℂ^χ)
        rtol = 1.0e-9
        Random.seed!(123456789)
        r = adapt(AT, randn(dtype, ℂ^n, ℂ^n))
        r = 0.5 * (r + r') # make r Hermitian
        R = adapt(AT, randn(space(r)))
        R = 0.5 * (R + R')

        full_alg = EighAdjoint(; fwd_alg = (; alg = default_alg), rrule_alg = (; alg = :FullPullback))
        trunc_alg = EighAdjoint(; fwd_alg = (; alg = default_alg), rrule_alg = (; alg = :TruncPullback))
        iter_alg = EighAdjoint(; fwd_alg = (; alg = :Lanczos), rrule_alg = (; alg = :TruncPullback))

        @testset "Non-truncated eigh" begin
            l_full, g_full = withgradient(A -> lossfun(A, full_alg, R), r)
            l_trunc, g_trunc = withgradient(A -> lossfun(A, trunc_alg, R), r)
            l_iter, g_iter = withgradient(A -> lossfun(A, iter_alg, R), r)

            @test l_full ≈ l_trunc ≈ l_iter
            @test g_full[1] ≈ g_trunc[1] rtol = rtol
            @test g_full[1] ≈ g_iter[1] rtol = rtol
            @test g_trunc[1] ≈ g_iter[1] rtol = rtol
        end

        @testset "Truncated eigh with χ=$χ" begin
            l_full, g_full = withgradient(A -> lossfun(A, full_alg, R, trunc), r)
            l_trunc, g_trunc = withgradient(A -> lossfun(A, trunc_alg, R, trunc), r)
            l_iter, g_iter = withgradient(A -> lossfun(A, iter_alg, R, trunc), r)

            @test l_full ≈ l_trunc ≈ l_iter
            @test g_full[1] ≈ g_trunc[1] rtol = rtol
            @test g_full[1] ≈ g_iter[1] rtol = rtol
            @test g_trunc[1] ≈ g_iter[1] rtol = rtol
        end

        @testset "Thunked eigen cotangents $(alg.rrule_alg)" for alg in (full_alg, trunc_alg)
            alg = @set alg.fwd_alg = TruncatedAlgorithm(alg.fwd_alg, trunc)
            (D, V, _), back = @inferred rrule(eigh_trunc!, copy(r), alg)
            cot = (2D, zero(V))
            thunked = Tangent{Any}(map(x -> Thunk(() -> x), cot)...)
            @test (@inferred back(thunked))[2] ≈ (@inferred back(cot))[2] rtol = rtol
        end

        @testset "Reverse rule keeps the input intact $(alg.rrule_alg)" for alg in (full_alg, trunc_alg)
            alg = @set alg.fwd_alg = TruncatedAlgorithm(alg.fwd_alg, trunc)
            t = copy(r)
            rrule(eigh_trunc!, t, alg)
            @test t == r
        end

        @testset "Truncated eigh broadening for $(alg.rrule_alg)" for alg in [full_alg, trunc_alg]
            d, v = eigh_full(r)
            d.data[1:2:n] .= d.data[2:2:n] # make every eigenvalue two-fold degenerate
            r_degen = v * d * v'

            no_broadening_no_cutoff_alg = @set alg.rrule_alg.degeneracy_atol = 1.0e-30
            small_broadening_alg = @set alg.rrule_alg.degeneracy_atol = 1.0e-13

            l_only_cutoff, g_only_cutoff = withgradient(
                A -> lossfun(A, alg, R, trunc), r_degen
            ) # cutoff sets degenerate difference to zero
            l_no_broadening_no_cutoff, g_no_broadening_no_cutoff = withgradient( # degenerate singular value differences lead to divergent contributions
                A -> lossfun(A, no_broadening_no_cutoff_alg, R, trunc), r_degen,
            )
            l_small_broadening, g_small_broadening = withgradient( # broadening smoothens divergent contributions
                A -> lossfun(A, small_broadening_alg, R, trunc), r_degen,
            )

            @test l_only_cutoff ≈ l_no_broadening_no_cutoff ≈ l_small_broadening
            @test norm(g_no_broadening_no_cutoff[1] - g_small_broadening[1]) > 1.0e-2 # divergences mess up the gradient
            @test g_only_cutoff[1] ≈ g_small_broadening[1] rtol = rtol # cutoff and broadening have similar effect
        end

        symm_m, symm_n = 18, 24
        symm_space = Z2Space(0 => symm_m, 1 => symm_n)
        symm_trspace = truncspace(Z2Space(0 => symm_m ÷ 2, 1 => symm_n ÷ 3))
        symm_r = randn(dtype, symm_space, symm_space)
        symm_r = 0.5 * (symm_r + symm_r')
        symm_R = randn(dtype, space(symm_r))
        symm_R = 0.5 * (symm_R + symm_R')

        @testset "IterEig of symmetric tensors" begin
            l_full, g_full = withgradient(A -> lossfun(A, full_alg, symm_R), symm_r)
            l_trunc, g_trunc = withgradient(A -> lossfun(A, trunc_alg, symm_R), symm_r)
            l_iter, g_iter = withgradient(A -> lossfun(A, iter_alg, symm_R), symm_r)
            @test l_full ≈ l_trunc ≈ l_iter
            @test g_full[1] ≈ g_trunc[1] rtol = rtol
            @test g_full[1] ≈ g_iter[1] rtol = rtol
            @test g_trunc[1] ≈ g_iter[1] rtol = rtol

            l_full_tr, g_full_tr = withgradient(
                A -> lossfun(A, full_alg, symm_R, symm_trspace), symm_r
            )
            l_trunc_tr, g_trunc_tr = withgradient(
                A -> lossfun(A, trunc_alg, symm_R, symm_trspace), symm_r
            )
            l_iter_tr, g_iter_tr = withgradient(
                A -> lossfun(A, iter_alg, symm_R, symm_trspace), symm_r
            )
            @test l_full_tr ≈ l_trunc_tr ≈ l_iter_tr
            @test g_full_tr[1] ≈ g_trunc_tr[1] rtol = rtol
            @test g_full_tr[1] ≈ g_iter_tr[1] rtol = rtol
            @test g_trunc_tr[1] ≈ g_iter_tr[1] rtol = rtol

            iter_alg_fallback = @set iter_alg.fwd_alg.fallback_threshold = 0.4  # Do dense decomposition in one block, sparse one in the other
            l_iter_fb, g_iter_fb = withgradient(
                A -> lossfun(A, iter_alg_fallback, symm_R, symm_trspace), symm_r
            )
            @test l_iter_fb ≈ l_trunc_tr ≈ l_full_tr
            @test g_full_tr[1] ≈ g_iter_fb[1] rtol = rtol
            @test g_trunc_tr[1] ≈ g_iter_fb[1] rtol = rtol
        end

        @testset "Truncated symmetric eigh broadening for $(alg.rrule_alg)" for alg in [full_alg, trunc_alg]
            d, v = eigh_full(symm_r)
            # make every singular value in the 0-sector three-fold degenerate
            b0 = diagview(block(d, Z2Irrep(0)))
            b0[1:3:symm_m] .= b0[3:3:symm_m]
            b0[2:3:symm_m] .= b0[3:3:symm_m]
            # make every singular value in the 1-sector two-fold degenerate
            b1 = diagview(block(d, Z2Irrep(1)))
            b1[1:2:symm_n] .= b1[2:2:symm_n]
            symm_r_degen = v * d * v'

            no_broadening_no_cutoff_alg = @set alg.rrule_alg.degeneracy_atol = 1.0e-30
            small_broadening_alg = @set alg.rrule_alg.degeneracy_atol = 1.0e-13

            l_only_cutoff, g_only_cutoff = withgradient(
                A -> lossfun(A, alg, symm_R, symm_trspace), symm_r_degen
            ) # cutoff sets degenerate difference to zero
            l_no_broadening_no_cutoff, g_no_broadening_no_cutoff = withgradient( # degenerate singular value differences lead to divergent contributions
                A -> lossfun(A, no_broadening_no_cutoff_alg, symm_R, symm_trspace),
                symm_r_degen,
            )
            l_small_broadening, g_small_broadening = withgradient( # broadening smoothens divergent contributions
                A -> lossfun(A, small_broadening_alg, symm_R, symm_trspace),
                symm_r_degen,
            )

            @test l_only_cutoff ≈ l_no_broadening_no_cutoff ≈ l_small_broadening
            @test norm(g_no_broadening_no_cutoff[1] - g_small_broadening[1]) > 1.0e-2 # divergences mess up the gradient
            @test g_only_cutoff[1] ≈ g_small_broadening[1] rtol = rtol # cutoff and broadening have similar effect
        end
    end
end
