"""
$(TYPEDEF)

Abstract super type for all CTMRG projector algorithms.
"""
abstract type ProjectorAlgorithm end

const PROJECTOR_SYMBOLS = IdDict{Symbol, Type{<:ProjectorAlgorithm}}()

"""
    ProjectorAlgorithm(; kwargs...)

Keyword argument parser returning the appropriate `ProjectorAlgorithm` algorithm struct.
"""
function ProjectorAlgorithm(;
        alg = Defaults.projector_alg,
        decomposition_alg = (;),
        trunc = (;),
        verbosity = Defaults.projector_verbosity,
    )
    # replace symbol with projector alg type
    haskey(PROJECTOR_SYMBOLS, alg) ||
        throw(ArgumentError("unknown projector algorithm: $alg"))
    alg_type = PROJECTOR_SYMBOLS[alg]

    # parse SVD forward & rrule algorithm

    decomposition_algorithm = if alg in [:HalfInfiniteProjector, :FullInfiniteProjector]
        _alg_or_nt(SVDAdjoint, decomposition_alg)
    elseif alg in [:C4vEighProjector]
        _alg_or_nt(EighAdjoint, decomposition_alg)
    elseif alg in [:C4vQRProjector]
        _alg_or_nt(OrthAdjoint, decomposition_alg)
    end # TODO: how do we solve this in a proper way?

    # parse truncation scheme
    truncation_strategy = if trunc isa TruncationStrategy
        trunc
    elseif trunc isa NamedTuple
        _TruncationStrategy(; trunc...)
    else
        throw(ArgumentError("unknown trunc $trunc"))
    end

    # QR-CTMRG implicitly preserves the environment bond space
    if alg === :C4vQRProjector
        truncation_strategy isa FixedSpaceTruncation ||
            throw(ArgumentError("C4vQRProjector only supports FixedSpaceTruncation."))
        return alg_type(decomposition_algorithm)
    elseif truncation_strategy isa SiteDependentTruncation
        (size(truncation_strategy, 1) == 4 && alg !== :C4vEighProjector) || throw(
            ArgumentError("CTMRG supports site-dependent truncation only on environment bonds (4 × rows × cols) with simultaneous or sequential updates.")
        )
    end
    return alg_type(decomposition_algorithm, truncation_strategy, verbosity)
end

"""
    decomposition_algorithm(alg::ProjectorAlgorithm)

Return the tensor decomposition algorithm of the `alg` projector algorithm.
"""
decomposition_algorithm(alg::ProjectorAlgorithm) = alg.decomposition_alg

"""Apply the resolved truncation to the forward decomposition, preserving its reverse rule."""
function decomposition_algorithm(alg::ProjectorAlgorithm, trunc::TruncationStrategy)
    trunc isa FixedSpaceTruncation &&
        throw(ArgumentError("Resolve FixedSpaceTruncation with `fix_spaces` before iterating."))
    decomp = decomposition_algorithm(alg)
    return @set decomp.fwd_alg = TruncatedAlgorithm(decomp.fwd_alg, trunc)
end

"""Use the first corner's direction and the clockwise neighbor's site to select the bond truncation."""
function decomposition_algorithm(alg::ProjectorAlgorithm, co::NTuple{3, Int}, co′::NTuple{3, Int})
    return decomposition_algorithm(alg, truncation_strategy(alg.trunc, co[1], co′[2], co′[3]))
end

"""Resolve fixed spaces once before iterating, leaving explicit truncations unchanged."""
fix_spaces(alg::CTMRGAlgorithm, env) =
    _resolve_block_tol(@set alg.projector_alg = fix_spaces(alg.projector_alg, env))
function fix_spaces(alg::ProjectorAlgorithm, env)
    alg.trunc isa FixedSpaceTruncation || return alg
    return _set_truncation(alg, _fixedspace_truncation(env))
end

"""Match each independent environment bond to its current nondual space."""
_fixedspace_truncation(env::CTMRGEnv) =
    SiteDependentTruncation(map(e -> _nondual_truncspace(space(e, 1)), env.edges))
_fixedspace_truncation(env::C4vCTMRGEnv) = _nondual_truncspace(space(edge(env, WEST, 1, 1), 1))

"""Select the nondual orientation required by the truncation algorithm."""
_nondual_truncspace(V) = truncspace(isdual(V) ? flip(V) : V)
@non_differentiable fix_spaces(args...)

"""Replace the projector truncation while preserving its decomposition and verbosity."""
_set_truncation(alg::ProjectorAlgorithm, trunc::TruncationStrategy) = @set alg.trunc = trunc

"""Warn about degenerate projector spectra during differentiation when verbosity permits."""
function _check_degeneracy(spectrum, alg::ProjectorAlgorithm, label::AbstractString)
    Zygote.isderiving() && ignore_derivatives() do
        if alg.verbosity > 0 && is_degenerate_spectrum(spectrum)
            vals = TensorKit.SectorDict(c => diag(b) for (c, b) in blocks(spectrum))
            @warn("degenerate $label detected: ", vals)
        end
    end
    return nothing
end

"""Map a CTMRG contraction into a concretely typed array with the active scheduler."""
function _ctmrg_map(f::F, coordinates) where {F}
    dest = similar(coordinates, Base.promote_op(f, eltype(coordinates)))
    return dtmap!!(f, dest, coordinates)::typeof(dest)
end

"""Compute projectors at the requested coordinates using the supplied enlarged corners."""
function _projectors(getcorner::F, coordinates, dims, alg::ProjectorAlgorithm, allocator) where {F}
    results = _ctmrg_map(coordinates) do co
        return _projector_at(getcorner, co, dims, alg, allocator)
    end
    return _split_proj_and_info(results)
end

"""Compute the projectors and SVD diagnostics for the bond between enlarged corner `co` and its clockwise neighbor."""
function _projector_at(getcorner::F, co::NTuple{3, Int}, dims, alg::ProjectorAlgorithm, allocator) where {F}
    co′ = _next_coordinate(co, dims...)
    svd_alg = decomposition_algorithm(alg, co, co′)

    left, right = _projector_factors(getcorner, co, co′, dims, alg)
    environment = half_infinite_environment(left, right)
    U, S, V, truncation_error = svd_trunc!(normalize(environment), svd_alg)
    truncation_error = truncation_error / norm(S)
    _check_degeneracy(S, alg, "singular values")

    projectors = contract_projectors(U, S, V, left, right, allocator)
    return projectors, (; U, S, V, truncation_error)
end

# Work-around to stop Zygote from choking on first execution (sometimes)
"""Separate the mapped projector pairs and decomposition diagnostics into arrays."""
function _split_proj_and_info(proj_and_info)
    P_left = map(x -> x[1][1], proj_and_info)
    P_right = map(x -> x[1][2], proj_and_info)
    projectors = (P_left, P_right)
    contraction_metrics = (; truncation_error = maximum(x -> x[2].truncation_error, proj_and_info))
    U = map(x -> x[2].U, proj_and_info)
    S = map(x -> x[2].S, proj_and_info)
    V = map(x -> x[2].V, proj_and_info)
    return projectors, (; contraction_metrics, U, S, V)
end
