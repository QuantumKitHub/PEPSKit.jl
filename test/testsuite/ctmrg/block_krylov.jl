using Test, Random, LinearAlgebra
using Adapt, PEPSKit, TensorKit
using Accessors: @set
using MatrixAlgebraKit: TruncatedAlgorithm, eigh_trunc_no_error, svd_trunc_no_error

function ctmrg_block_krylov(AT)
    return @testset "Block Krylov ($AT)" begin
        @testset "$solve" for solve in (eigh_trunc_no_error, svd_trunc_no_error)
            @testset "Ritz pairs ($T)" for T in (Float64, ComplexF64)
                test_ritz(AT, T, solve)
            end
            @testset "Invariant sector" begin
                test_sectors(AT, solve)
            end
        end
        @testset "Warm sweeps ($T, $scheme)" for T in (Float64, ComplexF64), scheme in (C4vCTMRG, SimultaneousCTMRG)
            test_sweeps(AT, T, scheme)
        end
        @testset "Line search" begin
            alg, ψ, env = test_sweeps(AT, ComplexF64, SimultaneousCTMRG; unitcell = (2, 1))
            test_trials(alg, ψ, env)
        end
    end
end

"""Build a single-bond solver with a replaceable right frame."""
function block_algorithm(q, trunc, maxiter)
    starts = Array{Union{Nothing, typeof(q)}}(nothing, 1, 1, 1)
    starts[1] = q
    return TruncatedAlgorithm(BlockKrylov(starts, (1, 1, 1), 1.0e-12, maxiter), trunc)
end

"""Compare projectors and reconstruction independently of phases and multiplet rotations."""
function check_ritz(result, ref)
    @test !isnothing(result)
    isnothing(result) && return
    return if length(ref) == 2
        D, V = result
        D₀, V₀ = ref
        @test V * V' ≈ V₀ * V₀'
        @test V * D * V' ≈ V₀ * D₀ * V₀'
    else
        U, S, V = result
        U₀, S₀, V₀ = ref
        @test U * U' ≈ U₀ * U₀'
        @test V' * V ≈ V₀' * V₀
        @test U * S * V ≈ U₀ * S₀ * V₀
    end
end

"""Check that a crossing outside the old frame is resolved for different probes."""
function check_crossing(solve, A, q, trunc)
    alg = block_algorithm(q, trunc, 4)
    ref = solve(A; trunc)
    for seed in (1, 18, 29, 102)
        Random.seed!(seed)
        check_ritz((@inferred PEPSKit._block_solve(solve, A, alg)), ref)
    end
    return
end

"""Exercise immediate convergence, expansion, dense fallback and truncation errors."""
function test_ritz(AT, T, solve)
    Random.seed!(121)
    hermitian = solve === eigh_trunc_no_error
    m = hermitian ? 9 : 11
    """Construct the diagonal fixture on the host before adapting its storage."""
    matrix(tail...) = adapt(AT, TensorMap(diagm(m, 9, 0 => T[-6, 4, 4, 2, tail...]), ℂ^m ← ℂ^9))
    A = matrix(1.9999, 0.01, 0.001)
    trunc = truncspace(ℂ^4)
    ref = solve(A; trunc)
    q = hermitian ? last(ref) : copy(last(ref)')
    bad = adapt(AT, randn(T, space(q)))
    check_ritz(PEPSKit._warm_solve(solve, A, q, trunc, 1.0e-12, 1), ref)
    @test isnothing(PEPSKit._warm_solve(solve, A, bad, trunc, 1.0e-12, 1))
    check_ritz(PEPSKit._warm_solve(solve, A, bad, trunc, 1.0e-12, 4), ref)

    alg = block_algorithm(q, trunc, 1)
    decompose! = hermitian ? PEPSKit.eigh_trunc! : PEPSKit.svd_trunc!
    lowrank = matrix()
    @test last(decompose!(copy(A), alg)) ≈ norm(A - lowrank)
    @test last(decompose!(lowrank, alg)) < 1.0e-12
    for start in (nothing, bad, adapt(AT, randn(T, ℂ^7 ← ℂ^4)))
        alg.alg.starts[1] = start
        check_ritz((@inferred PEPSKit._block_solve(solve, A, alg)), ref)
    end

    tied = matrix(hermitian ? -2 : 2)
    @test isnothing(PEPSKit._warm_solve(solve, tied, q, trunc, 1.0e-12, 1))
    return check_crossing(solve, matrix(2.0001, 0.01, 0.001), q, trunc)
end

"""Expand the even sector while the odd frame is invariant, first dominant and then overtaken."""
function test_sectors(AT, solve)
    Random.seed!(983)
    V, W = Z2Space(0 => 10, 1 => 6), Z2Space(0 => 2, 1 => 1)
    even, odd = sectors(W)
    A = zeros(Float64, V ← V)
    block(A, even) .= diagm(10, 10, 0 => [6, 4, 3, 1])
    block(A, odd) .= diagm(0 => [6, 2.0001, 1.99, 1.9, 1, 0.5])
    q = randn(Float64, V ← W)
    block(q, odd) .= [1, 0, 0, 0, 0, 0]
    q = adapt(AT, q)
    trunc = truncspace(W)
    B = adapt(AT, A)
    @test isnothing(PEPSKit._warm_solve(solve, B, q, trunc, 1.0e-12, 1))
    check_ritz(PEPSKit._warm_solve(solve, B, q, trunc, 1.0e-12, 4), solve(B; trunc))

    # An invariant frame can also be dominant without a conclusive norm bound.
    block(A, odd)[1, 1] = 3
    @test isnothing(PEPSKit._warm_solve(solve, adapt(AT, A), q, trunc, 1.0e-12, 4))
    block(A, odd)[1, 1] = 2
    return check_crossing(solve, adapt(AT, A), q, trunc)
end

"""Check automatic and explicit tolerances and transport the frames through two sweeps."""
function test_sweeps(AT, T, scheme; unitcell = (1, 1))
    Random.seed!(415)
    c4v = scheme === C4vCTMRG
    ψ = InfinitePEPS(randn, T, ℂ^2, ℂ^2; unitcell)
    c4v && symmetrize!(ψ, RotateReflect())
    ψ = adapt(AT, ψ)
    env = c4v ? initialize_random_c4v_env(ψ, ℂ^4) : CTMRGEnv(ψ, ℂ^4)
    fwd_alg = BlockKrylov(env)
    decomposition_alg = (c4v ? EighAdjoint : SVDAdjoint)(; fwd_alg)
    alg = scheme(; tol = 1.0e-8, decomposition_alg)
    dynamic = PEPSKit.DynamicTol(alg, 1.0e-12, 1.0e-4, 0.01)
    adapted = PEPSKit.adapt_solver(dynamic; iter = 4, g_global = 1.0e-4)
    explicit = @set alg.projector_alg.decomposition_alg.fwd_alg.tol = 1.0e-11
    @test adapted.tol != alg.tol
    for resolve in (PEPSKit.fix_spaces, PEPSKit._fp_algorithm)
        for (a, tol) in ((alg, alg.tol), (adapted, adapted.tol), (explicit, 1.0e-11))
            @test (@inferred resolve(a, env)).projector_alg.decomposition_alg.fwd_alg.tol == tol
        end
    end
    @test isnothing(fwd_alg.tol)

    fixed = PEPSKit.fix_spaces(alg, env)
    network, allocator = InfiniteSquareNetwork(ψ), PEPSKit.scheduler_allocator(ψ)
    for _ in 1:2
        next, info = @inferred PEPSKit.ctmrg_iteration(network, env, fixed, allocator)
        @inferred PEPSKit._update_starts!(fixed, info, next, env, allocator)
        @test all(q -> q !== nothing && storagetype(q) <: AT, fwd_alg.starts)
        env = next
    end
    return alg, ψ, env
end

"""Accept an earlier trial and check isolation with and without environment reuse."""
function test_trials(alg, ψ, env)
    """Extract the mutable array of right frames from a boundary algorithm."""
    starts(a) = a.projector_alg.decomposition_alg.fwd_alg.starts
    parent = copy(starts(alg))
    trial, accept! = PEPSKit._trial_boundaries(alg, env, true, PEPSKit.OptimKit._finalize!)
    a, b = deepcopy(env), deepcopy(env)
    selected = starts(@inferred trial(alg, a))
    @test first(selected) === first(parent)
    selected[1] = nothing
    rejected = starts(trial(alg, b))
    @test rejected == parent == starts(alg)
    rejected[2] = nothing
    tracked = PEPSKit.TrackedFinalizer(
        (; iter = 0, gradnorm = 1.0), NamedTuple[], Matrix{Float64}[], Float64[], accept!
    )
    @inferred tracked((ψ, a), 0.0, ψ, 1)
    @test starts(alg) == selected == starts(trial(alg, deepcopy(a)))
    @test starts(alg) !== selected

    fresh, unchanged! = PEPSKit._trial_boundaries(alg, env, false, PEPSKit.OptimKit._finalize!)
    @test unchanged! === PEPSKit.OptimKit._finalize!
    @test all(isnothing, starts(@inferred fresh(alg, env)))
    @test starts(fresh(alg, env)) !== starts(fresh(alg, env))
    @test starts(alg) == selected

    """Simulate a finalizer returning an environment with no known frame."""
    replace_env(x, f, g, _) = (x[1], deepcopy(x[2])), f, g
    _, finalize! = PEPSKit._trial_boundaries(alg, a, true, replace_env)
    finalize!((ψ, a), 0.0, ψ, 2)
    return @test all(isnothing, starts(alg))
end
