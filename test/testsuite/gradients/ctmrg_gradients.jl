using Test, Random
using Adapt, TensorKit, PEPSKit, OptimKit
using ..GradientUtils: energy_and_gradient, test_gradients, implicit_gmres, solver_cases

"""Build the same seeded state and direction for each asymmetric forward algorithm."""
function test_asymmetric(AT, H, P, V, χ, scheme, projector, cases; naive = false)
    Random.seed!(42039482030)
    dir = adapt(AT, InfinitePEPS(P, V))
    ψ = adapt(AT, InfinitePEPS(P, V))
    test_gradients(ψ, dir, CTMRGEnv(ψ, χ), adapt(AT, H), scheme, projector, cases; naive)
    return nothing
end

function gradients_asymmetric(AT; minimal::Bool = false)
    simultaneous_half = (:SimultaneousCTMRG, :HalfInfiniteProjector)
    sequential_full = (:SequentialCTMRG, :FullInfiniteProjector)
    # Isolate each reason for rejecting IG once.
    unsupported = ((:SimultaneousCTMRG, :FullInfiniteProjector), (:SequentialCTMRG, :HalfInfiniteProjector))
    algorithms = minimal ? (simultaneous_half, sequential_full) : (simultaneous_half, unsupported..., sequential_full)
    H = heisenberg_XYZ(InfiniteSquare())
    F = Vect[FermionParity](0 => 1, 1 => 1)
    return @testset "CTMRG gradients ($AT)" verbose = true begin
        @testset "Unsupported IG, $alg, $projector_alg" for (alg, projector_alg) in unsupported
            @test_throws ArgumentError PEPSOptimize(;
                boundary_alg = (; alg, projector_alg), gradient_alg = (; alg = :ImplicitGradient),
            )
        end
        @testset "$scheme, $projector" for (scheme, projector) in algorithms
            pair = (scheme, projector)
            svd_arnoldi = (FixedPointGradient, :GMRES, :Arnoldi)
            if !minimal || pair == simultaneous_half
                @testset "Heisenberg" begin
                    extra = pair == simultaneous_half ? solver_cases : ()
                    cases = ((FixedPointGradient, :GMRES, :TruncPullback), svd_arnoldi, extra...)
                    test_asymmetric(AT, H, ℂ^2, ℂ^2, ℂ^6, scheme, projector, cases; naive = pair != sequential_full)
                end
            end
            if !minimal || pair == sequential_full
                @testset "p-wave superconductor" begin
                    χ = Vect[FermionParity](0 => 3, 1 => 3)
                    pwave = pwave_superconductor(InfiniteSquare())
                    # Exercise fermionic contractions with both IG and the augmented FP solve.
                    extra = pair == simultaneous_half ? (implicit_gmres, (FixedPointGradient, :Arnoldi, :TruncPullback)) : ()
                    test_asymmetric(AT, pwave, F, F, χ, scheme, projector, (svd_arnoldi, extra...))
                end
            end
        end
        if !minimal
            @testset "Heisenberg with stronger truncation, D = 3, χ = 16" begin
                test_asymmetric(AT, H, ℂ^2, ℂ^3, ℂ^16, simultaneous_half..., (implicit_gmres,))
            end
        end
    end
end

function gradients_asymmetric_276(AT)
    return @testset "CTMRG energy gradient accuracy (#276) ($AT)" begin
        Random.seed!(1234)
        alg = PEPSKit.CTMRGAlgorithm(; tol = 1.0e-10)
        mode = PEPSKit.GradientAlgorithm(; tol = 5.0e-8)
        H = adapt(AT, heisenberg_XYZ(InfiniteSquare()))
        ψ = PEPSKit.peps_normalize(adapt(AT, InfinitePEPS(randn, ComplexF64, physicalspace(H)[1], ℂ^3)))
        env = CTMRGEnv(randn, ComplexF64, ψ, ℂ^20)
        fg((p, e)) = energy_and_gradient(p, e, alg, mode, H)
        Δx = 1.0e-5
        _, _, dfs1, dfs2 = OptimKit.optimtest(
            fg, (ψ, env); alpha = LinRange(-Δx, Δx, 2), retract = PEPSKit.peps_retract, inner = PEPSKit.real_inner,
        )
        @test dfs1 ≈ dfs2 rtol = 1.0e-2 * Δx
    end
end
