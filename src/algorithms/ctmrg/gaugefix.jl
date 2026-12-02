# TODO: add eigensolver algorithm, verbosity to gauge algorithm structs
"""
$(TYPEDEF)

CTMRG environment gauge fixing algorithm implementing the "general" technique from
https://arxiv.org/abs/2311.11894. This works by constructing a transfer matrix consisting
of an edge tensor and a random MPS, thus scrambling potential degeneracies, and then
performing a QR decomposition to extract the gauge signs. This is adapted accordingly for
asymmetric CTMRG algorithms using multi-site unit cell transfer matrices.
"""
struct ScramblingEnvGauge end

"""
$(SIGNATURES)

Fix the gauge of `envfinal` based on the previous environment `envprev`.
This assumes that the `envfinal` is the result of one CTMRG iteration on `envprev`.
Given that the CTMRG run is converged, the returned environment will be
element-wise converged to `envprev`.
"""
function gauge_fix(
        envfinal::AbstractCTMRGEnv{C, T}, envprev::AbstractCTMRGEnv{C, T}, alg::ScramblingEnvGauge, allocator
    ) where {C, T}
    signs, corner_phases, edge_phases = compute_gauge_fix_gauge(envfinal, envprev, alg, allocator)
    return fix_phases(envfinal, signs, corner_phases, edge_phases, allocator)
end

function compute_gauge_fix_gauge(
        envfinal::CTMRGEnv{C, T}, envprev::CTMRGEnv{C, T}, alg::ScramblingEnvGauge, allocator
    ) where {C, T}
    # Check if spaces in envprev and envfinal are the same
    same_spaces = map(eachcoordinate(envfinal, 1:4)) do (dir, r, c)
        space(envfinal.edges[dir, r, c]) == space(envprev.edges[dir, r, c]) &&
            space(envfinal.corners[dir, r, c]) == space(envprev.corners[dir, r, c])
    end
    all(same_spaces) || throw(ArgumentError("Spaces of envfinal and envprev are not the same"))

    # find relative phases
    signs = compute_relative_phases(envfinal, envprev, alg, allocator)

    # find additional global phases
    corner_phases, edge_phases = compute_global_phases(
        fix_relative_phases(envfinal, signs, allocator), envprev
    )

    return signs, corner_phases, edge_phases
end

function compute_gauge_fix_gauge(
        envfinal::C4vCTMRGEnv{C, T}, envprev::C4vCTMRGEnv{C, T}, alg::ScramblingEnvGauge, allocator
    ) where {C, T}
    # Check if spaces in envprev and envfinal are the same
    same_spaces = map(eachcoordinate(envfinal, 1:4)) do (dir, r, c)
        space(envfinal.edges[dir, r, c]) == space(envprev.edges[dir, r, c]) &&
            space(envfinal.corners[1, r, c]) == space(envprev.corners[1, r, c])
    end
    all(same_spaces) || throw(ArgumentError("Spaces of envfinal and envprev are not the same"))

    # find relative phases
    signs = compute_relative_phases(envfinal, envprev, alg, allocator)

    # find additional global phases
    corner_phases, edge_phases = compute_global_phases(
        fix_relative_phases(envfinal, signs, allocator), envprev
    )

    return signs, corner_phases, edge_phases
end

function fix_phases(env::AbstractCTMRGEnv, signs, corner_phases, edge_phases, allocator)
    env_fixed_relative = fix_relative_phases(env, signs, allocator)
    env_fixed_global = fix_global_phases(env_fixed_relative, corner_phases, edge_phases)
    return env_fixed_global
end

# The edges in each row (north and south) or column (east and west) of the unit cell form a
# single transfer matrix, and the gauge transformation at each of its edges follows from the
# fixed point of that transfer matrix starting at that edge. These fixed points don't need
# separate eigensolves: if ρ is the right fixed point of T₁T₂⋯Tₙ, then Tₙρ is that of
# TₙT₁⋯Tₙ₋₁. So each row or column needs a single eigensolve per environment.
function compute_relative_phases(
        envfinal::AbstractCTMRGEnv{C, T}, envprev::AbstractCTMRGEnv{C, T}, ::ScramblingEnvGauge, allocator
    ) where {C, T}
    rows, cols = size(envfinal.edges)[2:3]
    lines = map(1:4) do dir
        nlines = dir in (NORTH, SOUTH) ? rows : cols
        return map(i -> _relative_phases_line(envfinal, envprev, dir, i, allocator), 1:nlines)
    end
    signs = map(eachcoordinate(envfinal, 1:4)) do (dir, r, c)
        return dir in (NORTH, SOUTH) ? lines[dir][r][c] : lines[dir][c][r]
    end
    return signs
end

# gauge transformations relating the edges of `envprev` and `envfinal` along row `i` (north
# and south) or column `i` (east and west), indexed by column or row
function _relative_phases_line(
        envfinal::AbstractCTMRGEnv{C, T}, envprev::AbstractCTMRGEnv, dir, i, allocator
    ) where {C, T}
    # "general" algorithm from https://arxiv.org/abs/2311.11894
    start = dir in (NORTH, SOUTH) ? (dir, i, 1) : (dir, 1, i)
    Tsprev = _edge_line(envprev, start)
    Tsfinal = _edge_line(envfinal, start)

    # Random MPS of same bond dimension
    M = map(Tsfinal) do t
        randn(storagetype(T), codomain(t) ← domain(t))
    end

    # Find right fixed points of mixed transfer matrices, and decompose
    Qsprev = _line_fixedpoint_isometries(Tsprev, M, allocator)
    Qsfinal = _line_fixedpoint_isometries(Tsfinal, M, allocator)
    σs = map((Qprev, Qfinal) -> Qprev * Qfinal', Qsprev, Qsfinal)

    # the k-th edge of the line sits at column or row k for north and east, and at column or
    # row 1, n, n - 1, …, 2 for south and west (which run in reverse)
    n = length(σs)
    positions = dir in (NORTH, EAST) ? collect(1:n) : map(k -> mod1(2 - k, n), 1:n)
    return σs[invperm(positions)]
end

# the edges of `env` along the row or column through `(dir, r, c)`, starting at `(dir, r, c)`
# and pretending they're an InfiniteMPS
function _edge_line(env, (dir, r, c))
    return if dir == NORTH
        circshift(env.edges[dir, r, :], 1 - c)
    elseif dir == EAST
        circshift(env.edges[dir, :, c], 1 - r)
    elseif dir == SOUTH
        circshift(reverse(env.edges[dir, r, :]), c)
    else # dir == WEST
        circshift(reverse(env.edges[dir, :, c]), r)
    end
end

# isometries from the right fixed points of the mixed transfer matrices TₖTₖ₊₁⋯Tₖ₋₁ starting at
# each of the tensors `tops[k]`, from a single eigensolve
function _line_fixedpoint_isometries(tops, bottoms, allocator)
    n = length(tops)
    ρ₁ = right_transfermatrix_fixedpoint(tops, bottoms, Arnoldi(); allocator)
    # ρs[k] = T_k ρs[k + 1], with ρs[n + 1] = ρs[1]
    ρs = Vector{typeof(ρ₁)}(undef, n)
    ρs[1] = ρ₁
    ρ = ρ₁
    for k in n:-1:2
        ρ = normalize(mps_transfer_right(ρ, tops[k], bottoms[k], allocator))
        ρs[k] = ρ
    end
    return map(ρ -> first(left_orth!(copy(ρ); positive = true)), ρs)
end

function compute_relative_phases(envfinal::C4vCTMRGEnv{C, T}, envprev::C4vCTMRGEnv{C, T}, ::ScramblingEnvGauge, allocator) where {C, T}
    # "general" algorithm from https://arxiv.org/abs/2311.11894
    Tprev = envprev.edges[1, 1, 1]
    Tfinal = envfinal.edges[1, 1, 1]

    # Random Hermitian MPS of same bond dimension
    # (make Hermitian such that T-M transfer matrix has real eigenvalues)
    M = _project_hermitian(randn(storagetype(Tfinal), space(Tfinal)))

    # Find right fixed points of mixed transfer matrices
    eigsolve_alg = Lanczos() # real eigenvalues
    ρprev = right_transfermatrix_fixedpoint([Tprev], [M], eigsolve_alg; allocator)
    ρfinal = right_transfermatrix_fixedpoint([Tfinal], [M], eigsolve_alg; allocator)

    # Decompose and multiply
    Qprev, = left_orth!(ρprev; positive = true)
    Qfinal, = left_orth!(ρfinal; positive = true)

    σ = Qprev * Qfinal'

    signs = fill(σ, (4, 1, 1))

    return signs
end

# this is a bit of a hack to get the fixed point of the mixed transfer matrix
# because MPSKit is not compatible with AD
# NOTE: the action of the transfer operator here is NOT the same as that of
# MPSKit.transfer_right; to match the MPSKit implementation, it would require a twist on any
# index where spaces(Abar, 2:end) is dual (which we can just ignore as long as we use a random Abar)
@generated function mps_transfer_right(
        v::AbstractTensorMap{<:Any, S, 1, N₁},
        A::GenericMPSTensor{S, N₂}, Abar::GenericMPSTensor{S, N₂},
        allocator
    ) where {S, N₁, N₂}
    t_out = tensorexpr(:v, -1, -(2:(N₁ + 1)))
    t_top = tensorexpr(:A, (-1, reverse(3:(N₂ + 1))...), 1)
    t_bot = tensorexpr(:Abar, (-(N₁ + 1), reverse(3:(N₂ + 1))...), 2)
    t_in = tensorexpr(:v, 1, (-(2:N₁)..., 2))
    return macroexpand(
        @__MODULE__, :(return @tensor allocator = allocator $t_out := $t_top * conj($t_bot) * $t_in)
    )
end

function initialize_right_fixedpoint(tops, bottoms)
    ρ0 = randn(
        TensorKit.promote_storagetype(tops...), space(tops[end], numind(tops[end]))' ← space(bottoms[end], numind(bottoms[end]))'
    )
    return ρ0
end
function right_transfermatrix_fixedpoint(
        tops, bottoms, alg = Arnoldi(),
        ρ0 = initialize_right_fixedpoint(tops, bottoms);
        allocator = scheduler_allocator(ρ0)
    )
    _, vecs, info = eigsolve(ρ0, 1, :LM, alg) do ρ
        return foldr(zip(tops, bottoms); init = ρ) do (top, bottom), ρ
            return mps_transfer_right(ρ, top, bottom, allocator)
        end
    end
    ignore_derivatives() do
        info.converged > 0 || @warn "eigsolve did not converge"
    end
    return first(vecs)
end

# Explicit fixing of relative phases (doing this compactly in a loop is annoying)
function fix_relative_phases(envfinal::CTMRGEnv, signs, allocator)
    corners_fixed = map(eachcoordinate(envfinal, 1:4)) do (dir, r, c)
        Cf = if dir == NORTHWEST
            fix_gauge_northwest_corner((r, c), envfinal, signs, allocator)
        elseif dir == NORTHEAST
            fix_gauge_northeast_corner((r, c), envfinal, signs, allocator)
        elseif dir == SOUTHEAST
            fix_gauge_southeast_corner((r, c), envfinal, signs, allocator)
        else # dir == SOUTHWEST
            fix_gauge_southwest_corner((r, c), envfinal, signs, allocator)
        end
        return Cf
    end

    edges_fixed = map(eachcoordinate(envfinal, 1:4)) do (dir, r, c)
        Ef = if dir == NORTHWEST
            fix_gauge_north_edge((r, c), envfinal, signs, allocator)
        elseif dir == NORTHEAST
            fix_gauge_east_edge((r, c), envfinal, signs, allocator)
        elseif dir == SOUTHEAST
            fix_gauge_south_edge((r, c), envfinal, signs, allocator)
        else # dir == SOUTHWEST
            fix_gauge_west_edge((r, c), envfinal, signs, allocator)
        end
        return Ef
    end

    return CTMRGEnv(corners_fixed, edges_fixed)
end
function fix_relative_phases(envfinal::C4vCTMRGEnv, signs, allocator)
    # all corners are the same
    corner_fixed = map(eachcoordinate(envfinal, 1:1)) do (dir, r, c)
        fix_gauge_northwest_corner((r, c), envfinal, signs, allocator)
    end
    edges_fixed = map(eachcoordinate(envfinal, 1:4)) do (dir, r, c)
        Ef = if dir == NORTHWEST
            fix_gauge_north_edge((r, c), envfinal, signs, allocator)
        elseif dir == NORTHEAST
            fix_gauge_east_edge((r, c), envfinal, signs, allocator)
        elseif dir == SOUTHEAST
            fix_gauge_south_edge((r, c), envfinal, signs, allocator)
        else # dir == SOUTHWEST
            fix_gauge_west_edge((r, c), envfinal, signs, allocator)
        end
        return Ef
    end
    return C4vCTMRGEnv(corner_fixed, edges_fixed)
end
function fix_relative_phases(
        U::Array{Ut, 3}, V::Array{Vt, 3}, signs, allocator
    ) where {Ut <: AbstractTensorMap, Vt <: AbstractTensorMap}
    U_fixed = map(eachindex(IndexCartesian(), U)) do I
        dir, r, c = Tuple(I)
        Uf = if dir == NORTHWEST
            fix_gauge_north_left_vecs((r, c), U, signs)
        elseif dir == NORTHEAST
            fix_gauge_east_left_vecs((r, c), U, signs)
        elseif dir == SOUTHEAST
            fix_gauge_south_left_vecs((r, c), U, signs)
        else # dir == SOUTHWEST
            fix_gauge_west_left_vecs((r, c), U, signs)
        end
        return Uf
    end

    V_fixed = map(eachindex(IndexCartesian(), V)) do I
        dir, r, c = Tuple(I)
        Vf = if dir == NORTHWEST
            fix_gauge_north_right_vecs((r, c), V, signs)
        elseif dir == NORTHEAST
            fix_gauge_east_right_vecs((r, c), V, signs)
        elseif dir == SOUTHEAST
            fix_gauge_south_right_vecs((r, c), V, signs)
        else # dir == SOUTHWEST
            fix_gauge_west_right_vecs((r, c), V, signs)
        end
        return Vf
    end

    return U_fixed, V_fixed
end

"""
$(SIGNATURES)

Fix global multiplicative phase of the environment tensors. To that end, the dot products
between all corners and all edges are computed to obtain the global phase which is then
divided out.
"""
function fix_global_phases(envfix::AbstractCTMRGEnv, envprev::AbstractCTMRGEnv)
    corner_phases, edge_phases = compute_global_phases(envfix, envprev)
    return fix_global_phases(envfix, corner_phases, edge_phases)
end
function fix_global_phases(env::CTMRGEnv, corner_phases, edge_phases)
    cornersgfix = env.corners .* inv.(corner_phases)
    edgesgfix = env.edges .* inv.(edge_phases)
    return CTMRGEnv(cornersgfix, edgesgfix)
end
function fix_global_phases(env::C4vCTMRGEnv, corner_phases, edge_phases)
    cornersgfix = env.corners .* inv.(corner_phases)
    edgesgfix = env.edges .* inv.(edge_phases)
    return C4vCTMRGEnv(cornersgfix, edgesgfix)
end

function compute_global_phases(envfix::AbstractCTMRGEnv, envprev::AbstractCTMRGEnv)
    corner_phases = dot.(envprev.corners, envfix.corners)
    edge_phases = dot.(envprev.edges, envfix.edges)
    return corner_phases, edge_phases
end

"""
    calc_elementwise_convergence(envfinal, envfix; atol=1e-6)

Check if the element-wise difference of the corner and edge tensors of the final and fixed
CTMRG environments are below `atol` and return the maximal difference.
"""
function calc_elementwise_convergence(
        envfinal::AbstractCTMRGEnv{C}, envfix::AbstractCTMRGEnv{C′}; atol::Real = 1.0e-6
    ) where {C, C′}
    Cfinal = (C <: DiagonalTensorMap) ? convert.(TensorMap, envfinal.corners) : envfinal.corners
    Cfix = (C′ <: DiagonalTensorMap) ? convert.(TensorMap, envfix.corners) : envfix.corners
    ΔC = Cfinal .- Cfix
    ΔCmax = norm(ΔC, Inf)
    ΔCmean = norm(ΔC)
    @debug "maxᵢⱼ|Cⁿ⁺¹ - Cⁿ|ᵢⱼ = $ΔCmax   mean |Cⁿ⁺¹ - Cⁿ|ᵢⱼ = $ΔCmean"

    ΔT = envfinal.edges .- envfix.edges
    ΔTmax = norm(ΔT, Inf)
    ΔTmean = norm(ΔT)
    @debug "maxᵢⱼ|Tⁿ⁺¹ - Tⁿ|ᵢⱼ = $ΔTmax   mean |Tⁿ⁺¹ - Tⁿ|ᵢⱼ = $ΔTmean"

    # Check differences for all tensors in unit cell to debug properly
    for I in eachindex(IndexCartesian(), ΔT)
        dir, r, c = Tuple(I)
        @debug(
            "$((dir, r, c)): all |Cⁿ⁺¹ - Cⁿ|ᵢⱼ < ϵ: ",
            all(x -> abs(x) < atol, convert(Array, ΔC[dir, r, c])),
        )
        @debug(
            "$((dir, r, c)): all |Tⁿ⁺¹ - Tⁿ|ᵢⱼ < ϵ: ",
            all(x -> abs(x) < atol, convert(Array, ΔT[dir, r, c])),
        )
    end

    return max(ΔCmax, ΔTmax)
end

@non_differentiable calc_elementwise_convergence(args...)
