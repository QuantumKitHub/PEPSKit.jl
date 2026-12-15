"""
    struct SequentialCTMRG <: CTMRGAlgorithm

CTMRG algorithm where the expansions and renormalization is performed sequentially
column-wise. This is implemented as a growing and projecting step to the left, followed by
a clockwise rotation (performed four times).

## Fields

$(TYPEDFIELDS)

## Constructors

    SequentialCTMRG(; kwargs...)

Construct a sequential CTMRG algorithm struct based on keyword arguments.
For a full description, see [`leading_boundary`](@ref). The supported keywords are:

* `tol::Real=$(Defaults.ctmrg_tol)`
* `maxiter::Int=$(Defaults.ctmrg_maxiter)`
* `miniter::Int=$(Defaults.ctmrg_miniter)`
* `verbosity::Int=$(Defaults.ctmrg_verbosity)`
* `trunc::Union{TruncationStrategy,NamedTuple}=(; alg::Symbol=:$(Defaults.trunc))`
* `decomposition_alg::Union{<:SVDAdjoint,NamedTuple}`
* `projector_alg::Symbol=:$(Defaults.projector_alg)`
"""
struct SequentialCTMRG{P <: ProjectorAlgorithm} <: CTMRGAlgorithm
    tol::Float64
    maxiter::Int
    miniter::Int
    verbosity::Int
    projector_alg::P
end
function SequentialCTMRG(; kwargs...)
    return CTMRGAlgorithm(; alg = :SequentialCTMRG, kwargs...)
end

CTMRG_SYMBOLS[:SequentialCTMRG] = SequentialCTMRG

"""
    ctmrg_leftmove(col::Int, network, env::CTMRGEnv, alg::SequentialCTMRG)

Perform sequential CTMRG left move on the `col`-th column.
"""
function ctmrg_leftmove(col::Int, network, env::CTMRGEnv, alg::SequentialCTMRG, allocator)
    #=
        ----> left move
        C1 ← T1 ←   r-1
        ↓    ‖
        T4 = M ==   r
        ↓    ‖
        C4 → T3 →   r+1
        c-1  c 
    =#
    projectors, info = sequential_projectors(col, network, env, alg.projector_alg, allocator)
    env = renormalize_sequentially(col, projectors, network, env, allocator)
    return env, info
end

function ctmrg_iteration(network, env::CTMRGEnv, alg::SequentialCTMRG, allocator)
    truncation_error = zero(real(scalartype(network)))
    for _ in 1:4 # rotate
        for col in 1:size(network, 2) # left move column-wise
            env, info = ctmrg_leftmove(col, network, env, alg, allocator)
            truncation_error = max(truncation_error, ignore_derivatives(info.contraction_metrics.truncation_error))
        end
        network = rotate_north(network, EAST)
        env = rotate_north(env, EAST)
        alg = @set alg.projector_alg = _rotl90_truncation(alg.projector_alg)
    end
    return env, (; contraction_metrics = (; truncation_error))
end

"""Rotate site-dependent truncations along with the environment."""
function _rotl90_truncation(alg::ProjectorAlgorithm)
    alg.trunc isa SiteDependentTruncation || return alg
    return _set_truncation(alg, rotl90(alg.trunc))
end
@non_differentiable _rotl90_truncation(args...)

"""Compute west projectors for one column, enlarging corners on demand."""
function sequential_projectors(col::Int, network, env::CTMRGEnv, alg::ProjectorAlgorithm, allocator)
    coordinates = [(WEST, row, col) for row in axes(env, 2)]
    return _projectors(coordinates, size(env)[2:3], alg, allocator) do co
        return TensorMap(EnlargedCorner(network, env, co), allocator)
    end
end

"""
    renormalize_sequentially(col::Int, projectors, network, env, allocator)

Renormalize one column of the CTMRG environment.
"""
function renormalize_sequentially(col::Int, projectors, network, env, allocator)
    corners = Zygote.Buffer(env.corners)
    edges = Zygote.Buffer(env.edges)

    for (dir, r, c) in eachcoordinate(network, 1:4)
        (c == col && dir in [SOUTHWEST, NORTHWEST]) && continue
        corners[dir, r, c] = corner(env, dir, r, c)
    end
    for (dir, r, c) in eachcoordinate(network, 1:4)
        (c == col && dir == WEST) && continue
        edges[dir, r, c] = edge(env, dir, r, c)
    end

    # Apply projectors to renormalize corners and edge
    for row in axes(env.corners, 2)
        C_southwest = renormalize_southwest_corner((row, col), env, projectors, allocator)
        corners[SOUTHWEST, row, col] = normalize(C_southwest)

        C_northwest = renormalize_northwest_corner((row, col), env, projectors, allocator)
        corners[NORTHWEST, row, col] = normalize(C_northwest)

        E_west = renormalize_west_edge((row, col), env, projectors, network, allocator)
        edges[WEST, row, col] = normalize(E_west)
    end

    return CTMRGEnv(copy(corners), copy(edges))
end
