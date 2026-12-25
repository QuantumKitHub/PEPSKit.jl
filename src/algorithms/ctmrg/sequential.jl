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
            previous_error = truncation_error
            truncation_error = ignore_derivatives() do
                return max(previous_error, info.truncation_error)
            end
        end
        network = rotate_north(network, EAST)
        env = rotate_north(env, EAST)
        alg = @set alg.projector_alg = _rotl90_truncation(alg.projector_alg)
    end
    return env, (; contraction_metrics = (; truncation_error))
end

# site-dependent truncations rotate along with the environment
function _rotl90_truncation(alg::ProjectorAlgorithm)
    alg.trunc isa SiteDependentTruncation || return alg
    return _set_truncation(alg, rotl90(alg.trunc))
end
@non_differentiable _rotl90_truncation(args...)

"""
    sequential_projectors(col::Int, network, env::CTMRGEnv, alg::ProjectorAlgorithm, allocator)
    sequential_projectors(coordinate::NTuple{3,Int}, network::InfiniteSquareNetwork, env::CTMRGEnv, alg::ProjectorAlgorithm, allocator)

Compute CTMRG projectors in the `:SequentialCTMRG` scheme either for an entire column `col` or
for a specific `coordinate` (where `dir=WEST` is already implied in the `:SequentialCTMRG` scheme).
"""
function sequential_projectors(col::Int, network, env::CTMRGEnv, alg::ProjectorAlgorithm, allocator)
    coordinates = eachcoordinate(env)[:, col]
    T_dst = Base.promote_op(
        sequential_projectors, NTuple{3, Int}, typeof(network), typeof(env), typeof(alg), typeof(allocator)
    )
    proj_and_info = similar(coordinates, T_dst)
    proj_and_info′::typeof(proj_and_info) = dtmap!!(proj_and_info, coordinates) do (r, c)
        proj, info = sequential_projectors((WEST, r, c), network, env, alg, allocator)
        return proj, info
    end
    return _split_proj_and_info(proj_and_info′)
end
function sequential_projectors(
        coordinate::NTuple{3, Int}, network, env::CTMRGEnv, alg::HalfInfiniteProjector, allocator
    )
    _, r, c = coordinate
    r′ = r - 1
    trunc = truncation_strategy(alg, (WEST, r′, c))
    alg´ = _set_decomposition_truncation(alg, trunc)
    Q1 = TensorMap(EnlargedCorner(network, env, (SOUTHWEST, r, c)), allocator)
    Q2 = TensorMap(EnlargedCorner(network, env, (NORTHWEST, r′, c)), allocator)
    return compute_projector((Q1, Q2), alg´, allocator)
end
function sequential_projectors(
        coordinate::NTuple{3, Int}, network, env::CTMRGEnv, alg::FullInfiniteProjector, allocator
    )
    rowsize, colsize = size(env)[2:3]
    coordinate_nw = _next_coordinate(coordinate, rowsize, colsize)
    coordinate_ne = _next_coordinate(coordinate_nw, rowsize, colsize)
    coordinate_se = _next_coordinate(coordinate_ne, rowsize, colsize)
    trunc = truncation_strategy(alg, (WEST, coordinate_nw[2:3]...))
    alg´ = _set_decomposition_truncation(alg, trunc)
    ec = (
        TensorMap(EnlargedCorner(network, env, coordinate_se), allocator),
        TensorMap(EnlargedCorner(network, env, coordinate), allocator),
        TensorMap(EnlargedCorner(network, env, coordinate_nw), allocator),
        TensorMap(EnlargedCorner(network, env, coordinate_ne), allocator),
    )
    return compute_projector(ec, alg´, allocator)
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
