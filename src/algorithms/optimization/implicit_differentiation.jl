abstract type GradientAlgorithm{A} end

const GRADIENT_ALGORITHM_SYMBOLS = IdDict{Symbol, Type{<:GradientAlgorithm}}()

# default solver algorithm for each gradient algorithm type
_default_solver_alg(::Type{T}) where {T <: GradientAlgorithm} =
    throw(ArgumentError("No default solver algorithm defined for gradient algorithm $(T)"))
# map solver algorithm symbol to solver algorithm type for each gradient algorithm type
_select_solver_alg_symbol(::Type{T}, solver_alg) where {T <: GradientAlgorithm} =
    throw(ArgumentError("No solver algorithm symbols specified for gradient algorithm $(T)"))
# add algorithm-specific keyword arguments to solver kwargs if needed
_pad_solver_kwargs(::Type, solver_kwargs) = solver_kwargs

"""
    GradientAlgorithm(; kwargs...)

Keyword argument parser returning the appropriate `GradientAlgorithm` algorithm struct.
"""
function GradientAlgorithm(;
        alg = Defaults.gradient_alg,
        tol = Defaults.gradient_tol,
        maxiter = Defaults.gradient_maxiter,
        verbosity = Defaults.gradient_verbosity,
        solver_alg = (;),
    )
    # replace symbol with GradientAlgorithm alg type
    haskey(GRADIENT_ALGORITHM_SYMBOLS, alg) ||
        throw(ArgumentError("unknown GradientAlgorithm algorithm: $alg"))
    alg_type = GRADIENT_ALGORITHM_SYMBOLS[alg]

    # parse solver algorithm
    solver = if solver_alg isa NamedTuple # determine linear/eigen solver algorithm
        solver_kwargs = (;
            alg = _default_solver_alg(alg_type),
            tol,
            maxiter,
            verbosity,
            solver_alg...,
        ) # overwrite with specified kwargs

        # parse solver algorithm type
        solver_alg_type = _select_solver_alg_symbol(alg_type, solver_kwargs.alg)

        # pad solver_kwargs based on solver type requirements
        solver_kwargs = _pad_solver_kwargs(solver_alg_type, solver_kwargs)

        # remove `alg` keyword argument
        solver_kwargs = Base.structdiff(solver_kwargs, (; alg = nothing))

        solver_alg_type(; solver_kwargs...)
    else
        solver_alg
    end

    return alg_type(solver)
end

# a `GradientAlgorithm` has no top-level `tol` field (it lives on `solver_alg`), so the
# default `MPSKit.DynamicTols._updatetol` (which sets `alg.tol`) doesn't apply
_updatetol(alg::GradientAlgorithm, tol::Real) = @set alg.solver_alg.tol = tol

#
# Fixed-point gradient computation
#


"""
$(TYPEDEF)

Gradient algorithm for computing the gradient of a fixed-point problem through
implicit fixed-point differentiation.

## Fields

$(TYPEDFIELDS)

## Constructors

    FixedPointGradient(; kwargs...)

Construct a fixed-point gradient algorithm struct based on keyword arguments.
The supported keywords are:

* `tol::Real=$(Defaults.gradient_tol)`
* `maxiter::Int=$(Defaults.gradient_maxiter)`
* `verbosity::Int=$(Defaults.gradient_verbosity)`
* `solver_alg::Union{Algorithm,NamedTuple}=(; alg::Symbol=:$(Defaults.gradient_fixedpoint_solver_alg))`: solver algorithm for the `FixedPointGradient` gradient algorithm.
    - `:GMRES` : GMRES iterative linear solver, see [`KrylovKit.GMRES`](@extref) for details
    - `:BiCGStab` : BiCGStab iterative linear solver, see [`KrylovKit.BiCGStab`](@extref) for details
    - `:Arnoldi` : Arnoldi Krylov algorithm, see [`KrylovKit.Arnoldi`](@extref) for details
    - `:GeomSum` : Geometric sum approximation of the Neumann series of the inverse Jacobian, see [`PEPSKit.GeomSum`](@ref) for details
    - `:ManualIter` : Manual fixed-point iteration, see [`PEPSKit.ManualIter`](@ref) for details

For a gauge-invariant observable, the differentiation sweep transports the retained frames and allows a full matrix variation of the compressed corner or singular block.
For C4v eigenprojectors and simultaneous half-infinite SVD projectors with `TruncPullback`, Krylov solvers determine the complementary frame response jointly with the environment adjoint.
The selected space must remain separated from the discarded spectrum even when it contains degenerate modes.
The gradient assumes convergence of the gauge-aligned tensors.
Near a degeneracy the spectra can converge earlier, in which case increasing `miniter` in the boundary algorithm can improve accuracy.
See also [`fixedpoint_gradient`](@ref) for details on the underlying procedure.
"""
struct FixedPointGradient{A} <: GradientAlgorithm{A}
    solver_alg::A
end
FixedPointGradient(; kwargs...) = GradientAlgorithm(; alg = :FixedPointGradient, kwargs...)
GRADIENT_ALGORITHM_SYMBOLS[:FixedPointGradient] = FixedPointGradient

const FIXEDPOINT_SOLVER_SYMBOLS = IdDict{Symbol, Type{<:Any}}(
    :GMRES => GMRES, :BiCGStab => BiCGStab, :Arnoldi => Arnoldi,
)

_default_solver_alg(::Type{<:FixedPointGradient}) = Defaults.gradient_fixedpoint_solver_alg
_select_solver_alg_symbol(::Type{<:FixedPointGradient}, solver_alg) =
    FIXEDPOINT_SOLVER_SYMBOLS[solver_alg]
function _pad_solver_kwargs(::Type{<:Arnoldi}, solver_kwargs)
    solver_kwargs = (;
        eager = Defaults.gradient_fixedpoint_solver_eager,
        solver_kwargs...,
    )
    return solver_kwargs
end

"""
$(TYPEDEF)

Algorithm for solving the fixed-point gradient linear problem as a geometric sum.

## Fields

$(TYPEDFIELDS)

## Constructors

    GeomSum(; kwargs...)

Construct the `GeomSum` algorithm struct based on the following keyword arguments:

* `tol::Real=$(Defaults.gradient_tol)` : Convergence tolerance for the difference of norms of two consecutive summands in the geometric sum.
* `maxiter::Int=$(Defaults.gradient_maxiter)` : Maximal number of gradient iterations.
* `verbosity::Int=$(Defaults.gradient_verbosity)` : Output information verbosity that can be one of the following:
    0. Suppress output information
    1. Print convergence warnings
    2. Information at each gradient iteration
"""
@kwdef struct GeomSum
    tol::Real = Defaults.gradient_tol
    maxiter::Int = Defaults.gradient_maxiter
    verbosity::Int = Defaults.gradient_verbosity
end
FIXEDPOINT_SOLVER_SYMBOLS[:GeomSum] = GeomSum

"""
$(TYPEDEF)

Algorithm for solving the fixed-point gradient linear problem using manual iteration.

## Fields

$(TYPEDFIELDS)

## Constructors

    ManualIter(; kwargs...)

Construct the `ManualIter` algorithm struct based on the following keyword arguments:

* `tol::Real=$(Defaults.gradient_tol)` : Convergence tolerance for the norm difference of two consecutive `dx` contributions.
* `maxiter::Int=$(Defaults.gradient_maxiter)` : Maximal number of gradient iterations.
* `verbosity::Int=$(Defaults.gradient_verbosity)` : Output information verbosity that can be one of the following:
    0. Suppress output information
    1. Print convergence warnings
    2. Information at each gradient iteration
"""
@kwdef struct ManualIter
    tol::Real = Defaults.gradient_tol
    maxiter::Int = Defaults.gradient_maxiter
    verbosity::Int = Defaults.gradient_verbosity
end
FIXEDPOINT_SOLVER_SYMBOLS[:ManualIter] = ManualIter

"""
    _check_algorithm_combination(boundary_alg, gradient_alg_or_symmetrization)
    _check_algorithm_combination(boundary_alg, gradient_alg, symmetrization)

Check for allowed combinations of gradient algorithm and boundary algorithm to be used for
computing the gradient of a `leading_boundary` call. Throws an error containing a
recommended fix if the combination is not allowed or broken.
"""
function _check_algorithm_combination(boundary_alg, gradient_alg_or_symmetrization) end
function _check_algorithm_combination(boundary_alg, gradient_alg, symmetrization)
    _check_algorithm_combination(boundary_alg, gradient_alg)
    _check_algorithm_combination(boundary_alg, symmetrization)
    return nothing
end
function _check_algorithm_combination(::C4vCTMRG, symm::Union{Nothing, <:SymmetrizationStyle})
    if !(symm isa RotateReflect)
        msg = "C4vCTMRG optimization is compatible only with combined Hermitian reflection and rotation symmetrization. \
            Make sure to set `symmetrization = RotateReflect()` or implement an equivalent custom symmetrization scheme."
        @warn msg
    end
    return nothing
end

#=
Evaluating the gradient of the cost function for CTMRG:
- The gradient of the cost function for CTMRG can be computed using automatic differentiation (AD) or explicit evaluation of the geometric sum.
- With AD, the gradient is computed by differentiating the cost function with respect to the PEPS tensors, including computing the environment tensors.
- With explicit evaluation of the geometric sum, the gradient is computed by differentiating the cost function with the environment kept fixed, and then manually adding the gradient contributions from the environments.
=#

_scrambling_env_gauge(::CTMRGAlgorithm) = ScramblingEnvGauge()

function _set_fixed_truncation(alg::CTMRGAlgorithm)
    alg_fixed = @set alg.projector_alg = _set_truncation(alg.projector_alg, FixedSpaceTruncation())
    return alg_fixed
end

"""Fix the boundary spaces and select the retained-subspace pullback for a differentiation sweep."""
function _fp_algorithm(alg::CTMRGAlgorithm)
    fixed = _set_fixed_truncation(alg)
    p = fixed.projector_alg
    p isa Union{C4vEighProjector, HalfInfiniteProjector, FullInfiniteProjector} || return fixed
    return @set fixed.projector_alg.decomposition_alg.rrule_alg = RetainedSubspace(p.decomposition_alg.rrule_alg)
end

"""Allow full Hermitian corner variations in the eigenprojector fixed-point solve."""
_fp_environment(env, projector) = env
function _fp_environment(env::C4vCTMRGEnv, ::C4vEighProjector)
    corners = map(c -> _dense_core(env.edges[NORTH], c), env.corners)
    return C4vCTMRGEnv(corners, env.edges)
end

# compute the CTMRG gradient through fixed-point differentiation
function _rrule(
        gradmode::FixedPointGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        envinit::AbstractCTMRGEnv,
        state,
        alg::CTMRGAlgorithm;
        allocator = scheduler_allocator(state)
    )
    _check_algorithm_combination(alg, gradmode)

    env_converged, info = leading_boundary(envinit, state, alg; allocator)
    env = _fp_environment(env_converged, alg.projector_alg)
    alg_fixed = _fp_algorithm(alg)
    prepare_frames = gradmode.solver_alg isa KrylovKit.KrylovAlgorithm ? _augmented_frames : _standalone_frames
    env_conv, sweep_back, frame, alignment = _fp_sweep(config, state, env, alg_fixed, allocator; prepare_frames)

    # Only the gauge search needs unit edges. In the aligned sweep the norm cancels
    # between the tensor and its reference overlap, so use the raw output for both.
    gauge_env = typeof(env_conv)(env_conv.corners, normalize.(env_conv.edges))
    signs = compute_relative_phases(gauge_env, env, _scrambling_env_gauge(alg), allocator)
    align_back, project_source = alignment(env_conv, env, signs, allocator)
    function ∂f(y, which)
        isnothing(frame) && return sweep_back(align_back(y), which)
        return sweep_back(align_back(y[1]), which, y[2])
    end

    function leading_boundary_fixed_pullback((Δenv′, Δinfo))
        Δenv = unthunk(Δenv′)
        Δenv isa AbstractZero && return NoTangent(), ZeroTangent(), Δenv, NoTangent()
        # evaluate the fixed-point gradient
        b = project_source(Δenv)
        source = isnothing(frame) ? b : (b, frame)
        ∂E∂env = _fp_gradient(source, ∂f, gradmode.solver_alg)
        return NoTangent(), ZeroTangent(), ∂E∂env, NoTangent()
    end

    return (env, info), leading_boundary_fixed_pullback
end

@doc raw"""
    fixedpoint_gradient(x̆, ∂f, y₀, alg)

Given the iteration function ``f(p, x)``, with ``p`` as parameters and ``x \equiv x(p)`` as the solution of the fixed-point equation ``x = f(p, x)``, evaluates the VJP action ``x̆ ∂ₚx``, where ``x̆`` is a covector.

In the context of cost function ``E(p, x(p))`` optimization, let ``x̆ = ∂ₓE``, ``p̆ = ∂ₚE``.
The gradient of the cost function is given by

```math
dE/dp = x̆ ∂ₚx + p̆.
```

Implicit differentiation of the fixed-point equation gives

```math
x̆ ∂ₚx = y ∂ₚf, \quad y = x̆ (1 - ∂ₓf)⁻¹ = ∑ₙ x̆ (∂ₓf)ⁿ.
```

- The second and third components of the pullback `∂f(y)` are the VJP actions ``y ∂ₚf`` and ``y ∂ₓf``, respectively. The first component is ignored.
- `alg` is the algorithm to solve ``y`` from the equation ``y (1 - ∂ₓf) = x̆``, with initial guess `y₀` (unused by `GeomSum` algorithm).
- The contribution ``p̆ = ∂ₚE`` in ``dE/dp`` should be added separately.

For tensor-network contraction, ``p`` are the variational parameters, ``x`` is the contraction environment, and ``f`` is one iteration of the contraction algorithm.
"""
fixedpoint_gradient

function fixedpoint_gradient(∂E∂x, ∂f, _, alg::GeomSum)
    _, dx, g = ∂f(∂E∂x) # i = 0 term: ∂E∂x ∂f∂p
    ϵ = 2 * alg.tol
    for i in 1:(alg.maxiter)
        _, Σᵢ, g = ∂f(g)
        dx += Σᵢ
        ϵnew = norm(Σᵢ)  # TODO: normalize this error?
        Δϵ = ϵ - ϵnew
        alg.verbosity > 1 &&
            @printf("Gradient iter: %3d   ‖Σᵢ‖: %.2e   Δ‖Σᵢ‖: %.2e\n", i, ϵnew, Δϵ)
        ϵ = ϵnew

        ϵ < alg.tol && break
        if alg.verbosity > 0 && i == alg.maxiter
            @warn "gradient fixed-point iteration reached maximal number of iterations at ‖Σᵢ‖ = $ϵ"
        end
    end
    return dx
end

function fixedpoint_gradient(∂E∂x, ∂f, y₀, alg::ManualIter)
    y = deepcopy(y₀)  # Do not mutate y₀
    _, dx, dy = ∂f(y)
    ϵ = 1.0
    for i in 1:(alg.maxiter)
        y′ = VI.add(∂E∂x, dy)
        _, dxnew, dy = ∂f(y′)
        ϵnew = norm(dxnew - dx)
        Δϵ = ϵ - ϵnew
        alg.verbosity > 1 && @printf(
            "Gradient iter: %3d   ‖Cᵢ₊₁-Cᵢ‖/N: %.2e   Δ‖Cᵢ₊₁-Cᵢ‖/N: %.2e\n", i, ϵnew, Δϵ
        )
        dx = dxnew
        ϵ = ϵnew

        ϵ < alg.tol && break
        if alg.verbosity > 0 && i == alg.maxiter
            @warn "gradient fixed-point iteration reached maximal number of iterations at ‖Cᵢ₊₁-Cᵢ‖ = $ϵ"
        end
    end
    return dx
end

function fixedpoint_gradient(∂E∂x, ∂f, y₀, alg::KrylovKit.KrylovAlgorithm)
    y = _solve_fixedpoint(x -> ∂f(x)[3], ∂E∂x, y₀, alg)
    return ∂f(y)[2]
end

"""Solve the adjoint fixed-point equation directly or through its augmented eigenvalue problem."""
function _solve_fixedpoint(f, b, y₀, alg::KrylovKit.LinearSolver)
    y, info = reallinsolve(f, b, y₀, alg, 1, -1)
    if alg.verbosity > 0 && info.converged != 1
        @warn("gradient fixed-point iteration reached maximal number of iterations:", info)
    end
    return y
end

function _solve_fixedpoint(f, b, y₀, alg::KrylovKit.KrylovAlgorithm)
    function augmented_map(Y)
        local y, s = Y
        return (VI.add!!(f(y), b, s), s)
    end
    Y₀ = (y₀, one(scalartype(y₀)))
    _, Ys, info = realeigsolve(augmented_map, Y₀, 1, :LM, alg)
    if alg.verbosity > 0 && info.converged < 1
        @warn("gradient fixed-point iteration reached maximal number of iterations:", info)
    end
    y, s = first(Ys)
    if norm(s) < 1.0e-2 * alg.tol
        @warn "Fixed-point gradient computation using Arnoldi failed:\n\tauxiliary component should be finite but was $(s)\n\tpossibly the Jacobian does not have a unique eigenvalue 1"
        @info "Falling back to linear solver for fixed-point gradient computation."
        backup_ls_alg = GMRES(; tol = alg.tol, maxiter = alg.maxiter, verbosity = alg.verbosity)
        return _solve_fixedpoint(f, b, y₀, backup_ls_alg)
    else
        y = VI.scale!!(y, inv(s))
    end
    return y
end

#
# Implicit gradient computation
#


"""
$(TYPEDEF)

Gradient algorithm for computing the gradient of an optimization procedure by
differentiating an implicit algebraic characterization of the solution.

## Fields

$(TYPEDFIELDS)

## Constructors

    ImplicitGradient(; kwargs...)

Construct an implicit gradient algorithm struct based on keyword arguments.
The supported keywords are:

* `tol::Real=$(Defaults.gradient_tol)`
* `maxiter::Int=$(Defaults.gradient_maxiter)`
* `verbosity::Int=$(Defaults.gradient_verbosity)`
* `solver_alg::Union{Algorithm,NamedTuple}=(; alg::Symbol=:$(Defaults.gradient_implicit_solver_alg))`: solver algorithm for the `ImplicitGradient` gradient algorithm.
    - `:GMRES` : GMRES iterative linear solver, see [`KrylovKit.GMRES`](@extref) for details
    - `:BiCGStab` : BiCGStab iterative linear solver, see [`KrylovKit.BiCGStab`](@extref) for details

See also [`implicit_gradient`](@ref) for details on the underlying procedure.
"""
struct ImplicitGradient{A} <: GradientAlgorithm{A}
    solver_alg::A
end
ImplicitGradient(; kwargs...) = GradientAlgorithm(; alg = :ImplicitGradient, kwargs...)
GRADIENT_ALGORITHM_SYMBOLS[:ImplicitGradient] = ImplicitGradient

const IMPLICIT_SOLVER_SYMBOLS = IdDict{Symbol, Type{<:Any}}(
    :GMRES => GMRES, :BiCGStab => BiCGStab,
)

_default_solver_alg(::Type{<:ImplicitGradient}) = Defaults.gradient_implicit_solver_alg
_select_solver_alg_symbol(::Type{<:ImplicitGradient}, solver_alg) =
    IMPLICIT_SOLVER_SYMBOLS[solver_alg]

function _gauge_fix_c4v_projector(::C4vCTMRG{<:C4vEighProjector}, signs, info)
    return info.V * signs[1]'
end
function _gauge_fix_c4v_projector(::C4vCTMRG{<:C4vQRProjector}, signs, info)
    return info.Q * signs[1]'
end

function _check_algorithm_combination(::SequentialCTMRG, ::ImplicitGradient)
    msg = "The `:ImplicitGradient` algorithm is not yet compatible with the `SequentialCTMRG` algorithm; select \
          SimultaneousCTMRG instead to use :ImplicitGradient"
    throw(ArgumentError(msg))
end

function _check_algorithm_combination(::SimultaneousCTMRG{<:FullInfiniteProjector}, ::ImplicitGradient)
    msg = "The `:ImplicitGradient` algorithm is not yet compatible with the `FullInfiniteProjector` scheme, \
          since the corresponding charageristic equations have not yet been implemented; select \
          SimultaneousCTMRG with HalfInfiniteProjector instead to use :ImplicitGradient"
    throw(ArgumentError(msg))
end


@doc raw"""
    implicit_gradient(x̆, ∂ₓF, ∂ₚF, y₀, alg)

Evaluates the VJP action ``x̆ ∂ₚx`` for an intermediate variable ``x \equiv x(p)``
which satisfies the characteristic equation ``F(p, x) = 0``, given the VJP actions ``∂ₓF``
and ``∂ₚF`` of the function ``F`` encoding the characteristic equation.

More specifically, given a cost function ``E(p, x(p))`` defined in terms of a set of
variational parameters ``p`` and a set of intermediate variables ``x`` that depend on ``p``,
``x \equiv x(p)``, the gradient of the cost function is given by

```math
dE/dp = ∂ₓE ∂ₚx + ∂ₚE.
```

Given the characteristic equation ``F(p, x) = 0``, the VJP action of the Jacobian ``∂ₚx``` on
the adjoint ``x̆ = ∂ₓE`` in the first term of this expression can be evaluated through
implicit differentiation of the characteristic equation as
```math
x̆ ∂ₚx = x̆ (∂ₓF)⁻¹ (-∂ₚF).
```

This can be used to differentiate contraction routines, where ``p`` are the variational
parameters of a tensor network, ``x̆ = ∂ₓE`` is the partial
derivative of the cost function with respect to the contraction environment ``x``, and ``F``
is an algebraic function characterizing the convergence of the algorithm.
"""
implicit_gradient

function implicit_gradient(∂E∂x, ∂F∂x, ∂F∂p, y₀, alg::KrylovKit.LinearSolver)
    y, info = reallinsolve(∂F∂x, ∂E∂x, y₀, alg)
    if alg.verbosity > 0 && info.converged != 1
        @warn("Implicit gradient linear solve reached maximal number of iterations:", info)
    end

    return (-1) * ∂F∂p(y)
end

"""
    characteristic_residual_norms(projector_alg, F, x)

The norms of the characteristic equations `F` at their root, with the preconditioner of the
projector equations undone so that all are of the order of the convergence error.
"""
function characteristic_residual_norms(::Union{HalfInfiniteProjector, FullInfiniteProjector}, F, s)
    F1, F2, F3, F4, F5 = F
    return norm(F1), norm(F2), norm(map(*, F3, s)), norm(F4), norm(map(*, s, F5))
end
function characteristic_residual_norms(::C4vEighProjector, F, C)
    F1, F2, F3 = F
    return norm(F1), norm(F2), norm(F3 * real(DiagonalTensorMap(C)))
end
function characteristic_residual_norms(::C4vQRProjector, F, C)
    F1, F2, F3 = F
    return norm(F1), norm(F2), norm(F3 * C)
end

## C4vCTMRG gradient through implicit differentiation

"""
    _c4v_characteristic_root(state, env, alg::C4vCTMRG, allocator)
        -> (; env_fixed, info, C, E, U, UL)

The root of the C4v characteristic equations at the converged environment `env`: the gauge-fixed
environment `env_fixed`, its corner `C` and edge `E`, and the gauge-fixed projector `U` with its
null space `UL`.
"""
function _c4v_characteristic_root(state, env, alg::C4vCTMRG, allocator)
    # prepare iterating function corresponding to a single gauge-fixed CTMRG iteration
    alg_fixed = _set_fixed_truncation(alg) # fix spaces during differentiation
    alg_gauge = _scrambling_env_gauge(alg) # select appropriate gauge-fixing algorithm
    env_conv, info = ctmrg_iteration(InfiniteSquareNetwork(state), env, alg_fixed, allocator)
    signs, corner_phases, edge_phases = compute_gauge_fix_gauge(env_conv, env, alg_gauge, allocator)
    env_fixed = fix_phases(env_conv, signs, corner_phases, edge_phases, allocator)

    # NOTE: explicitly keeping corner non-diagonal and (possibly) complex, for use in the backwards pass
    C, E = env_fixed.corners[NORTHWEST, 1, 1], env_fixed.edges[NORTH, 1, 1]

    # gauge-fix projector accordingly
    U = _gauge_fix_c4v_projector(alg, signs, info)

    # get the projector nullspace
    UL = left_null(U)

    return (; env_fixed, info, C, E, U, UL)
end

function _rrule(
        gradmode::ImplicitGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        envinit::C4vCTMRGEnv,
        state,
        alg::C4vCTMRG;
        allocator = scheduler_allocator(state)
    )
    _check_algorithm_combination(alg, gradmode)

    env, = leading_boundary(envinit, state, alg; allocator)

    (; env_fixed, info, C, E, U, UL) = _c4v_characteristic_root(state, env, alg, allocator)

    # hand-written pullbacks of the characteristic equations at their root
    F, vjp_env, vjp_state = c4v_characteristic_pullbacks(
        InfiniteSquareNetwork(state), C, E, U, UL, allocator; projector_alg = alg.projector_alg
    )

    # check if characteristic equations are actually satisfied
    F_nrms = characteristic_residual_norms(alg.projector_alg, F, C)
    any(F_nrms .> 1.0e2 * alg.tol) &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    function leading_boundary_implicit_pullback((_Δenv, _Δinfo))
        Δenv, Δinfo = unthunk(_Δenv), unthunk(_Δinfo)

        # accumulate adjoints from all corners & edges through the C4vCTMRGEnv constructor
        ΔC, ΔE = _c4v_env_pullback(Δenv, C, E)

        # apply Hermitian projectors to edge and corner cotangents
        ΔE = _project_hermitian(ΔE)
        ΔC = project_hermitian(ΔC)

        # extract cotangent of the isometry variable and verify that it is trivial
        ΔU = isa(Δinfo.U, AbstractZero) ? zerovector(U) : unthunk(Δinfo.U)
        Δu = UL' * ΔU
        norm(Δu) < 1.0e4 * alg.tol || @warn "Nonzero Δu cotangent: norm(Δu)=$(norm(Δu))"

        # collect cotangents of characteristic equation
        Δy = (ΔC, ΔE, Δu)

        # evaluate the implicit gradient
        Δstate = implicit_gradient(Δy, vjp_env, vjp_state, Δy, gradmode.solver_alg)

        return NoTangent(), ZeroTangent(), Δstate, NoTangent()
    end

    # HACK: return gauge-fixed environment with potentially non-diagonal and complex corners
    # this ensures that backpropagation through any subsequent observable evaluations will
    # give non-diagonal and complex corner adjoints, which is required for root
    # differentiation to work here
    # NOTE: this very bad practice, since the return type here is manifestly different from
    # what you would get from a regular forward run without differentiation
    return (env_fixed, info), leading_boundary_implicit_pullback
end


## CTMRG gradient through implicit differentiation

"""Remove the inverse-root weights from normalized corners and edges."""
remove_inverse_roots(C::CornerTensors, E::EdgeTensors, S::CornerTensors) =
    _absorb_roots(C, E, sdiag_pow.(S, 0.5))

"""Restore the corner and edge weights from the characteristic-equation variables."""
absorb_inverse_roots(C::CornerTensors, E::EdgeTensors, S::CornerTensors) =
    _absorb_roots(C, E, map(s -> inv_squareroot(s; tol = 0), S))

"""Absorb the root on each end of every corner and edge and normalize the results."""
function _absorb_roots(C, E, roots)
    coordinates = eachcoordinate(C)
    nrows, ncols = size(C)[2:3]
    C′ = map(coordinates) do co
        co′ = _prev_coordinate(co, nrows, ncols)
        return roots[co′...] * C[co...] * roots[co...]
    end
    E′ = map(coordinates) do co
        co′ = _edge_sinv_indices(co, nrows, ncols)
        return absorb_left_right(E[co...], roots[co′...], roots[co...])
    end
    return normalize.(C′), normalize.(E′)
end

"""
    absorb_inverse_roots_pullback(ΔC′, ΔE′, C, E, S, allocator) -> (ΔC, ΔE, ΔS)

Pullback of `absorb_inverse_roots` at `(C, E, S)`: maps the cotangents `(ΔC′, ΔE′)` of the
normalized corners and edges to those of `(C, E, S)`. Entries the cost function did not touch
count as zero.
"""
function absorb_inverse_roots_pullback(ΔC′, ΔE′, C, E, S, allocator)
    isqS = map(s -> inv_squareroot(s; tol = 0), S)
    ΔisqS = map(zerovector, isqS)
    nrows, ncols = size(C)[2:3]

    ΔC = map(eachcoordinate(C)) do co
        Δy = _entry_tangent(ΔC′, co...)
        isnothing(Δy) && return zerovector(C[co...])
        # C′ = normalize(L * C * R)
        co′ = _prev_coordinate(co, nrows, ncols)
        L = isqS[co′...]
        R = isqS[co...]
        Cc = C[co...]
        _, normalize_back = rrule(normalize, L * Cc * R)
        _, Δx = normalize_back(Δy)
        add!(ΔisqS[co′...], Δx * (Cc * R)')
        add!(ΔisqS[co...], (L * Cc)' * Δx)
        return L' * Δx * R'
    end
    ΔE = map(eachcoordinate(E)) do co
        Δy = _entry_tangent(ΔE′, co...)
        isnothing(Δy) && return zerovector(E[co...])
        # E′ = normalize(absorb_right(absorb_left(E, L), R)),
        # absorb_right(M, R) = M * twistdual(R, 1)
        co′ = _edge_sinv_indices(co, nrows, ncols)
        L = isqS[co′...]
        R = isqS[co...]
        M = absorb_left(E[co...], L)
        _, normalize_back = rrule(normalize, absorb_right(M, R))
        _, Δx = normalize_back(Δy)
        add!(ΔisqS[co...], twistdual(M' * Δx, 1))
        return _absorb_left_pullback!(ΔisqS[co′...], Δx * twistdual(R, 1)', E[co...], L, allocator)
    end
    ΔS = map(S, isqS, ΔisqS) do s, q, Δq
        return ProjectTo(s)(_elementwise_mult(Δq, _root_kernel(inv_squareroot, q, s)))
    end
    return ΔC, ΔE, ΔS
end

# unit cell indices for absorbing square roots of S or S⁻¹ into corners and edges
function _edge_sinv_indices(coordinate, nrows, ncols)
    dir, r, c = coordinate
    r, c = if dir == NORTH
        r, _prev(c, ncols)
    elseif dir == EAST
        _prev(r, nrows), c
    elseif dir == SOUTH
        r, _next(c, ncols)
    elseif dir == WEST
        _next(r, nrows), c
    end
    return (dir, r, c)
end

"""
    _halfinfinite_characteristic_root(state, env, alg::SimultaneousCTMRG, allocator)
        -> (; info, C̃, Ẽ, s, U, V, is)

The root of the half-infinite characteristic equations at the converged environment `env`: the
corners `C̃` and edges `Ẽ` with the inverse roots of the singular values removed, the singular
values `s` and their inverses `is`, and the gauge-fixed isometries `U` and `V`.
"""
function _halfinfinite_characteristic_root(state, env, alg::SimultaneousCTMRG, allocator)
    # gauge-fix SVD isometries
    alg_fixed = _set_fixed_truncation(alg) # fix spaces during differentiation
    env_conv, info = ctmrg_iteration(InfiniteSquareNetwork(state), env, alg_fixed, allocator)
    signs, = compute_gauge_fix_gauge(env_conv, env, ScramblingEnvGauge(), allocator)
    S = normalize.(info.S)
    U, V = fix_relative_phases(info.U, info.V, signs, allocator)

    # pretend the singular values matrices are just arbitrary complex tensors
    s = map(S) do s
        dst = similar(s, scalartype(state), space(s)) # TensorMap
        return copy!(dst, s)
    end

    # remove the inverse square roots here to obtain modified corners and edges
    C̃, Ẽ = remove_inverse_roots(env.corners, env.edges, S)
    # which is fine as long as we pretend we did the absorption as the last step in the
    # forward pass, and then explicitly backpropagate through that in the pullback here
    is = sdiag_pow.(s, -1) # also treat them as general complex tensors

    return (; info, C̃, Ẽ, s, U, V, is)
end

# characteristic equation for asymmetric simultaneous CTMRG with generic unit cells and sparse SVD,
# i.e. where computation of the pullback requires solving a Sylvester equation for dU and dV
function PEPSKit._rrule(
        gradmode::ImplicitGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        envinit::AbstractCTMRGEnv,
        state,
        alg::SimultaneousCTMRG{<:HalfInfiniteProjector};
        allocator = scheduler_allocator(state)
    )
    env, = leading_boundary(envinit, state, alg; allocator)

    (; info, C̃, Ẽ, s, U, V, is) = _halfinfinite_characteristic_root(state, env, alg, allocator)

    # variables of the characteristic equations, living in the full projector spaces and
    # constrained to the orthogonal complements of the isometries inside the characteristic
    # equations
    u = zerovector.(U)
    v = zerovector.(V)

    # hand-written pullbacks of the characteristic equations at their root
    F, vjp_env, vjp_state = halfinfinite_characteristic_pullbacks(
        InfiniteSquareNetwork(state), C̃, Ẽ, s, U, V, is, allocator
    )

    # check if characteristic equations are actually satisfied
    F_nrms = characteristic_residual_norms(alg.projector_alg, F, s)
    any(F_nrms .> 1.0e2 * alg.tol) &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    function leading_boundary_characteristic_pullback((_Δenv, _Δinfo))
        # unpack incoming cotangents
        Δenv = unthunk(_Δenv)

        # apply pullback of the dummy inverse root absorption to get adjoints of modified
        # corners and edges and singular values
        ΔC̃, ΔẼ, Δs = absorb_inverse_roots_pullback(Δenv.corners, Δenv.edges, C̃, Ẽ, s, allocator)

        # U and V should have zero cotangents
        Δu = zerovector.(u)
        Δv = zerovector.(v)

        # collect cotangents of characteristic equation
        Δy = (ΔC̃, ΔẼ, Δu, Δs, Δv)

        # evaluate the implicit gradient
        Δstate = implicit_gradient(Δy, vjp_env, vjp_state, Δy, gradmode.solver_alg)

        return NoTangent(), ZeroTangent(), Δstate, NoTangent()
    end

    return (env, info), leading_boundary_characteristic_pullback
end
