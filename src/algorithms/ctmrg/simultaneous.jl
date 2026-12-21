"""
$(TYPEDEF)

CTMRG algorithm where all sides are grown and renormalized at the same time. In particular,
the projectors are applied to the corners from two sides simultaneously.

## Fields

$(TYPEDFIELDS)

## Constructors

    SimultaneousCTMRG(; kwargs...)

Construct a simultaneous CTMRG algorithm struct based on keyword arguments.
For a full description, see [`leading_boundary`](@ref). The supported keywords are:

* `tol::Real=$(Defaults.ctmrg_tol)`
* `maxiter::Int=$(Defaults.ctmrg_maxiter)`
* `miniter::Int=$(Defaults.ctmrg_miniter)`
* `verbosity::Int=$(Defaults.ctmrg_verbosity)`
* `trunc::Union{TruncationStrategy,NamedTuple}=(; alg::Symbol=:$(Defaults.trunc))`
* `decomposition_alg::Union{<:SVDAdjoint,NamedTuple}`
* `projector_alg::Symbol=:$(Defaults.projector_alg)`
"""
struct SimultaneousCTMRG{P <: ProjectorAlgorithm} <: CTMRGAlgorithm
    tol::Float64
    maxiter::Int
    miniter::Int
    verbosity::Int
    projector_alg::P
end
function SimultaneousCTMRG(; kwargs...)
    return CTMRGAlgorithm(; alg = :SimultaneousCTMRG, kwargs...)
end

CTMRG_SYMBOLS[:SimultaneousCTMRG] = SimultaneousCTMRG

function ctmrg_iteration(network, env::CTMRGEnv, alg::SimultaneousCTMRG, allocator)
    coordinates = eachcoordinate(network, 1:4)
    T_corners = Base.promote_op(
        (n, e, idx, a) -> TensorMap(EnlargedCorner(n, e, idx), a),
        typeof(network), typeof(env), eltype(coordinates), typeof(allocator)
    )
    enlarged_corners′ = similar(coordinates, T_corners)
    enlarged_corners::typeof(enlarged_corners′) =
        dtmap!!(enlarged_corners′, eachcoordinate(network, 1:4)) do idx
        return TensorMap(EnlargedCorner(network, env, idx), allocator)
    end  # expand environment
    projectors, info = simultaneous_projectors(enlarged_corners, env, alg.projector_alg, allocator)  # compute projectors on all coordinates
    env′ = renormalize_simultaneously(enlarged_corners, projectors, network, env, allocator)  # renormalize enlarged corners
    info = (;
        contraction_metrics = (; info.truncation_error),
        info.U, info.S, info.V,
    )
    return env′, info
end

"""Compute projectors for every bond using the precomputed enlarged corners."""
function simultaneous_projectors(
        enlarged_corners::Array{E, 3}, env::CTMRGEnv, alg::ProjectorAlgorithm, allocator
    ) where {E}
    return _projectors(eachcoordinate(env, 1:4), size(env)[2:3], alg, allocator) do co
        return enlarged_corners[co...]
    end
end

"""
$(SIGNATURES)

Renormalize all enlarged corners and edges simultaneously.
"""
function renormalize_simultaneously(enlarged_corners, projectors, network, env, allocator)
    P_left, P_right = projectors
    coordinates = eachcoordinate(env, 1:4)
    T_CE = Tuple{cornertype(env), edgetype(env)}
    corners_edges′ = similar(coordinates, T_CE)
    corners_edges::typeof(corners_edges′) =
        dtmap!!(corners_edges′, coordinates) do (dir, r, c)
        if dir == NORTH
            corner = renormalize_northwest_corner(
                (r, c), enlarged_corners, P_left, P_right, allocator
            )
            edge = renormalize_north_edge((r, c), env, P_left, P_right, network, allocator)
        elseif dir == EAST
            corner = renormalize_northeast_corner(
                (r, c), enlarged_corners, P_left, P_right, allocator
            )
            edge = renormalize_east_edge((r, c), env, P_left, P_right, network, allocator)
        elseif dir == SOUTH
            corner = renormalize_southeast_corner(
                (r, c), enlarged_corners, P_left, P_right, allocator
            )
            edge = renormalize_south_edge((r, c), env, P_left, P_right, network, allocator)
        elseif dir == WEST
            corner = renormalize_southwest_corner(
                (r, c), enlarged_corners, P_left, P_right, allocator
            )
            edge = renormalize_west_edge((r, c), env, P_left, P_right, network, allocator)
        end
        return normalize(corner), normalize(edge)
    end

    return CTMRGEnv(map(first, corners_edges), map(last, corners_edges))
end
