using Test, Random, LinearAlgebra
using Adapt, TensorKit, PEPSKit
using Zygote: pullback
using ..GradientUtils: ctmrg_algorithm, energy_and_gradient, finite_difference_derivative,
    gradient_derivative, solver_tol

function degenerate_gradients(AT)
    return @testset "AKLT gradients, D = 2, χ = 4 ($AT)" verbose = true begin
        @testset "Magnitude-ordered eigenvalues" begin
            values = [1.0, -1.0, prevfloat(1.0)]
            D = adapt(AT, DiagonalTensorMap(copy(values), ℂ^3))
            Dblocks = adapt(AT, DiagonalTensorMap(values, Z2Space(0 => 2, 1 => 1)))
            @test PEPSKit.is_degenerate_spectrum(D)
            @test D == adapt(AT, DiagonalTensorMap(values, ℂ^3))
            @test !PEPSKit.is_degenerate_spectrum(Dblocks)
        end
        @testset "Degenerate eigenvalues" begin
            test_degenerate_gradient(AT, :C4vCTMRG, :C4vEighProjector)
        end
        @testset "Degenerate singular values" begin
            test_degenerate_gradient(AT, :SimultaneousCTMRG, :HalfInfiniteProjector)
        end
    end
end

"""Refine a spectrally converged boundary until the gauge-aligned tensors also agree."""
function refine_boundary(ψ, env, alg, tol)
    network = InfiniteSquareNetwork(ψ)
    allocator = PEPSKit.scheduler_allocator(ψ)
    alg = PEPSKit.fix_spaces(alg, env)
    for _ in 1:alg.maxiter
        next, info = PEPSKit.ctmrg_iteration(network, env, alg, allocator)
        aligned = PEPSKit.gauge_fix(next, env, PEPSKit.ScramblingEnvGauge(), allocator)
        isapprox(aligned, env; atol = tol) && return next, info
        env = next
    end
    error("The gauge-aligned CTMRG tensors did not converge.")
end

"""Check both fixed-point adjoints on a dense spin-2 AKLT state with a retained triplet."""
function test_degenerate_gradient(AT, scheme::Symbol, projector::Symbol)
    full = ctmrg_algorithm(scheme, projector)
    Random.seed!(142)
    # Symmetrize four virtual spins into a physical spin 2 in the sublattice-rotated basis.
    V = ℂ^2
    data = zeros(ComplexF64, 5, 2, 2, 2, 2)
    for I in CartesianIndices((2, 2, 2, 2))
        k = sum(Tuple(I)) - 4
        data[k + 1, Tuple(I)...] = inv(sqrt(binomial(4, k)))
    end
    ψ = adapt(AT, PEPSKit.peps_normalize(InfinitePEPS(TensorMap(data, ℂ^5 ← V ⊗ V ⊗ V' ⊗ V'))))
    H = adapt(AT, heisenberg_XYZ(InfiniteSquare(); spin = 2, Jx = -0.7, Jy = 0.9, Jz = -1.2))
    c4v = full isa C4vCTMRG
    initial = c4v ? PEPSKit.initialize_singlet_c4v_env(ψ, ℂ^4) : CTMRGEnv(ψ, ℂ^4)
    env, info = leading_boundary(initial, ψ, full)
    @test info.converged
    # Near a multiplet the spectra can settle before the environment tensors do.
    mode = FixedPointGradient(; solver_alg = (; alg = :GMRES), tol = solver_tol)
    env, sweep = refine_boundary(ψ, env, full, mode.solver_alg.tol)
    @test PEPSKit.is_degenerate_spectrum(c4v ? sweep.D : first(sweep.S))

    # Break spin symmetry so that the response within the triplet contributes to the energy.
    dir = adapt(AT, InfinitePEPS(ℂ^5, V))
    c4v && symmetrize!(dir, RotateReflect())
    dir = dir / norm(dir)
    fd = finite_difference_derivative(ψ, env, dir, full, H)
    @testset "$rule" for rule in (:FullPullback, :TruncPullback)
        alg = ctmrg_algorithm(scheme, projector, rule)
        _, g = energy_and_gradient(ψ, env, alg, mode, H)
        @test gradient_derivative(ψ, env, dir, g) ≈ fd rtol = 1.0e-7 atol = 1.0e-8
    end
    @testset "Warm block Krylov" begin
        fwd_alg = BlockKrylov(env)
        decomposition_alg = (c4v ? EighAdjoint : SVDAdjoint)(; fwd_alg)
        alg = ctmrg_algorithm(scheme, projector; decomposition_alg)
        warm, stats = leading_boundary(env, ψ, alg)
        @test stats.converged && all(!isnothing, fwd_alg.starts)
        _, g = energy_and_gradient(ψ, warm, alg, mode, H)
        @test gradient_derivative(ψ, warm, dir, g) ≈ fd rtol = 1.0e-7 atol = 1.0e-8
    end
    @testset "Boundary and convergence diagnostics" begin
        allocator = PEPSKit.scheduler_allocator(ψ)
        expected, stats = leading_boundary(env, ψ, full; allocator)
        for alg_rrule in (mode, ImplicitGradient())
            (boundary, diagnostics), _ = pullback(ψ) do state
                PEPSKit.hook_pullback(leading_boundary, env, state, full; allocator, alg_rrule)
            end
            @test boundary ≈ expected
            @test keys(diagnostics) == keys(stats)
            @test diagnostics.converged == stats.converged
            @test diagnostics.convergence_error ≈ stats.convergence_error atol = solver_tol
        end
    end
    return nothing
end
