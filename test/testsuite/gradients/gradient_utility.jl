# Shared helpers for the CTMRG gradient tests

# energy and gradient through the reverse rule of `leading_boundary`, starting from `env`
function energy_and_gradient(psi, env, ctmrg_alg, gradient_alg, H)
    E, gs = Zygote.withgradient(psi) do ψ
        env′, = PEPSKit.hook_pullback(leading_boundary, env, ψ, ctmrg_alg; alg_rrule = gradient_alg)
        return cost_function(ψ, env′, H)
    end
    return E, only(gs)
end

# relative distance of a gradient to the reference
gradient_error(g, gref) = norm(g - gref) / norm(gref)

# directional derivative of the energy along `dir` by a Richardson-extrapolated central
# difference, reconverging the environment at every point
function finite_difference_derivative(psi, env, dir, ctmrg_alg, H; h = 1.0e-4)
    function f(α)
        (ψ, e), = PEPSKit.peps_retract((psi, env), dir, α)
        e′, = leading_boundary(e, ψ, ctmrg_alg)
        return cost_function(ψ, e′, H)
    end
    d(h) = (f(h) - f(-h)) / (2h)
    return (4 * d(h) - d(2h)) / 3
end

# the same directional derivative from a gradient
function gradient_derivative(psi, env, dir, g)
    _, ξ = PEPSKit.peps_retract((psi, env), dir, 0)
    return PEPSKit.real_inner(nothing, ξ, g)
end

"""Refine a spectrally converged boundary until the gauge-aligned tensors also agree."""
function refine_boundary(ψ, env, alg, tol)
    network = InfiniteSquareNetwork(ψ)
    allocator = PEPSKit.scheduler_allocator(ψ)
    for _ in 1:alg.maxiter
        next, info = PEPSKit.ctmrg_iteration(network, env, alg, allocator)
        aligned = PEPSKit.gauge_fix(next, env, PEPSKit.ScramblingEnvGauge(), allocator)
        isapprox(aligned, env; atol = tol) && return next, info
        env = next
    end
    error("The gauge-aligned CTMRG tensors did not converge.")
end

"""Check both fixed-point adjoints on a dense spin-2 AKLT state with a retained triplet."""
function test_degenerate_gradient(AT, full, truncated)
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
    mode = FixedPointGradient(; solver_alg = (; alg = :GMRES, tol = 1.0e-10))
    env, sweep = refine_boundary(ψ, env, full, mode.solver_alg.tol)
    @test PEPSKit.is_degenerate_spectrum(c4v ? sweep.D : first(sweep.S))

    # Break spin symmetry so that the response within the triplet contributes to the energy.
    dir = adapt(AT, InfinitePEPS(ℂ^5, V))
    c4v && symmetrize!(dir, RotateReflect())
    dir = dir / norm(dir)
    fd = finite_difference_derivative(ψ, env, dir, full, H)
    for alg in (full, truncated)
        _, g = energy_and_gradient(ψ, env, alg, mode, H)
        @test gradient_derivative(ψ, env, dir, g) ≈ fd rtol = 1.0e-7 atol = 1.0e-8
    end
    return nothing
end
