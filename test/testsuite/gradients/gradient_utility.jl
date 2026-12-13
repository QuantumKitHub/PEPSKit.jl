using Test, LinearAlgebra
using PEPSKit, Zygote

const solver_tol = 1.0e-10
const rtol = 1.0e-7

# Each case specifies the gradient algorithm, its solver and the decomposition pullback.
# Full-pullback GMRES is the reference for every fixture.
const implicit_gmres = (ImplicitGradient, :GMRES, :FullPullback)
const solver_cases = (
    implicit_gmres,
    (ImplicitGradient, :BiCGStab, :FullPullback),
    (FixedPointGradient, :Arnoldi, :TruncPullback),
    ((FixedPointGradient, solver, :FullPullback) for solver in (:GeomSum, :ManualIter, :BiCGStab, :Arnoldi))...,
)

"""Select the decomposition pullback while keeping the forward CTMRG settings fixed."""
function ctmrg_algorithm(alg::Symbol, projector_alg::Symbol, rule::Symbol = :FullPullback; kwargs...)
    factor = if projector_alg === :C4vEighProjector
        EighAdjoint
    elseif projector_alg === :C4vQRProjector
        OrthAdjoint
    else
        SVDAdjoint
    end
    decomposition_alg = factor(; rrule_alg = (; alg = rule))
    # The C4v QR fixture can take about 250 iterations.
    settings = alg === :C4vCTMRG ? (; maxiter = 300, verbosity = 1) : (; verbosity = 0)
    return PEPSKit.CTMRGAlgorithm(; alg, projector_alg, decomposition_alg, tol = 1.0e-12, settings..., kwargs...)
end

"""Differentiate the energy through the selected reverse rule of `leading_boundary`."""
function energy_and_gradient(psi, env, alg, mode, H)
    E, gs = Zygote.withgradient(psi) do ψ
        env′, = PEPSKit.hook_pullback(leading_boundary, env, ψ, alg; alg_rrule = mode)
        return cost_function(ψ, env′, H)
    end
    return E, only(gs)
end

"""Estimate a directional derivative by Richardson extrapolation, reconverging each boundary."""
function finite_difference_derivative(psi, env, dir, alg, H; h = 1.0e-4)
    function f(α)
        (ψ, e), = PEPSKit.peps_retract((psi, env), dir, α)
        e′, = leading_boundary(e, ψ, alg)
        return cost_function(ψ, e′, H)
    end
    d(h) = (f(h) - f(-h)) / (2h)
    return (4 * d(h) - d(2h)) / 3
end

"""Evaluate the gradient along the same retraction as the finite difference."""
function gradient_derivative(psi, env, dir, g)
    _, ξ = PEPSKit.peps_retract((psi, env), dir, 0)
    return PEPSKit.real_inner(nothing, ξ, g)
end

"""Check one reference against finite differences and compare each solver on the same boundary."""
function test_gradients(ψ, dir, initial, H, scheme, projector, cases; naive = false)
    alg = ctmrg_algorithm(scheme, projector)
    env, = leading_boundary(initial, ψ, alg)
    project(g) = alg isa C4vCTMRG ? symmetrize!(g, RotateReflect()) : g
    reference = FixedPointGradient(; solver_alg = (; alg = :GMRES), tol = solver_tol)
    _, g = energy_and_gradient(ψ, env, alg, reference, H)
    ref = project(g)
    @testset "FP GMRES vs finite differences" begin
        fd = finite_difference_derivative(ψ, env, dir, alg, H)
        @test gradient_derivative(ψ, env, dir, ref) ≈ fd rtol = rtol
    end

    if naive
        @testset "Naive AD" begin
            unrolled = ctmrg_algorithm(scheme, projector; miniter = 30)
            _, grad = energy_and_gradient(ψ, env, unrolled, nothing, H)
            @test norm(project(grad) - ref) / norm(ref) < rtol
        end
    end
    @testset "$method, $solver, $rule" for (method, solver, rule) in cases
        mode = method(; solver_alg = (; alg = solver), tol = solver_tol)
        _, grad = energy_and_gradient(ψ, env, ctmrg_algorithm(scheme, projector, rule), mode, H)
        @test norm(project(grad) - ref) / norm(ref) < rtol
    end
    return nothing
end
