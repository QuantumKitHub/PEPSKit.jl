# TODO: add eigensolver algorithm, verbosity to gauge algorithm structs
"""
$(TYPEDEF)

CTMRG environment gauge fixing algorithm implementing the "general" technique from
https://arxiv.org/abs/2311.11894. This works by constructing a transfer matrix consisting
of an edge tensor and a random MPS, thus scrambling potential degeneracies, and then
performing a QR decomposition to extract the bond gauges. This is adapted accordingly for
asymmetric CTMRG algorithms using multi-site unit cell transfer matrices.
"""
struct ScramblingEnvGauge end

"""Preserve the environment symmetry while allowing the gauged tensor types to change."""
_rebuild_env(::CTMRGEnv, corners, edges) = CTMRGEnv(corners, edges)
_rebuild_env(::C4vCTMRGEnv, corners, edges) = C4vCTMRGEnv(corners, edges)

"""Rescale each corner and edge to have unit overlap with its reference tensor."""
function normalize_overlaps(aligned::AbstractCTMRGEnv, envprev::AbstractCTMRGEnv)
    corners = aligned.corners .* inv.(dot.(envprev.corners, aligned.corners))
    edges = aligned.edges .* inv.(dot.(envprev.edges, aligned.edges))
    return _rebuild_env(aligned, corners, edges)
end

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
    gauges = compute_bond_gauges(envfinal, envprev, alg, allocator)
    return gauge_fix(envfinal, envprev, gauges, allocator)
end

"""Apply the bond gauges and normalize overlaps with the reference environment."""
function gauge_fix(env::AbstractCTMRGEnv, envprev::AbstractCTMRGEnv, gauges::Array, allocator)
    check_input(gauge_fix, env, envprev, gauges)
    aligned = apply_bond_gauges(env, gauges, allocator)
    return normalize_overlaps(aligned, envprev)
end

"""Check array sizes before applying precomputed gauges and broadcasting overlaps."""
function check_input(
        ::typeof(gauge_fix), env::AbstractCTMRGEnv, envprev::AbstractCTMRGEnv, gauges::Array
    )
    size(env) == size(envprev) || throw(ArgumentError("Environment sizes must match"))
    size(gauges) == size(env.edges) ||
        throw(ArgumentError("The bond gauges must have the same size as the environment edges"))
    return nothing
end

"""Check that both environments have matching tensor spaces before solving for the bond gauges."""
function check_input(
        ::typeof(gauge_fix), envfinal::AbstractCTMRGEnv, envprev::AbstractCTMRGEnv, ::ScramblingEnvGauge
    )
    for (final, prev) in ((envfinal.corners, envprev.corners), (envfinal.edges, envprev.edges))
        size(final) == size(prev) && all(i -> space(final[i]) == space(prev[i]), eachindex(final)) ||
            throw(ArgumentError("Spaces of envfinal and envprev are not the same"))
    end
    return nothing
end

# The edges in each row (north and south) or column (east and west) of the unit cell form a
# single transfer matrix, and the gauge transformation at each of its edges follows from the
# fixed point of that transfer matrix starting at that edge. These fixed points don't need
# separate eigensolves: if ρ is the right fixed point of T₁T₂⋯Tₙ, then Tₙρ is that of
# TₙT₁⋯Tₙ₋₁. So each row or column needs a single eigensolve per environment.
"""Compute the bond gauges that align two environments."""
function compute_bond_gauges(envfinal::E, envprev::E, alg::ScramblingEnvGauge, allocator) where {E <: AbstractCTMRGEnv}
    check_input(gauge_fix, envfinal, envprev, alg)
    rows, cols = size(envfinal.edges)[2:3]
    # Infer the gauge type from the first row, since even real edges can give complex gauges.
    firstrow = _bond_gauges_line(envfinal, envprev, NORTH, 1, allocator)
    gauges = similar(envfinal.edges, eltype(firstrow))
    gauges[NORTH, 1, :] = firstrow
    for dir in 1:4
        horizontal = dir in (NORTH, SOUTH)
        nlines = horizontal ? rows : cols
        firstline = dir == NORTH ? 2 : 1
        for i in firstline:nlines
            line = _bond_gauges_line(envfinal, envprev, dir, i, allocator)
            if horizontal
                gauges[dir, i, :] = line
            else
                gauges[dir, :, i] = line
            end
        end
    end
    return gauges
end

# gauge transformations relating the edges of `envprev` and `envfinal` along row `i` (north
# and south) or column `i` (east and west), indexed by column or row
function _bond_gauges_line(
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
        ρ = normalize!(mps_transfer_right(ρ, tops[k], bottoms[k], allocator))
        ρs[k] = ρ
    end
    return map(ρ -> first(left_orth!(ρ; positive = true)), ρs)
end

function compute_bond_gauges(envfinal::E, envprev::E, alg::ScramblingEnvGauge, allocator) where {E <: C4vCTMRGEnv}
    check_input(gauge_fix, envfinal, envprev, alg)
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

    return fill(σ, (4, 1, 1))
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
    top, bottom = last(tops), last(bottoms)
    return randn(storagetype(top), domain(top) ← domain(bottom))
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

"""Find the gauge on the incoming bond, at the next clockwise site in the current direction."""
function _incoming_gauge(gauges, I::CartesianIndex{3})
    _, r, c = _next_coordinate(Tuple(I), size(gauges, 2), size(gauges, 3))
    return gauges[I[1], r, c]
end

"""Apply the bond gauges to each stored corner and edge, including the single C₄ᵥ corner."""
function apply_bond_gauges(env::AbstractCTMRGEnv, gauges, allocator)
    corners, edges = env.corners, env.edges
    aligned_corners = map(CartesianIndices(corners)) do I
        d, r, c = Tuple(I)
        σ_out = gauges[_prev(d, 4), r, c]
        return fix_gauge_corner(corners[I], σ_out, _incoming_gauge(gauges, I), allocator)
    end
    aligned_edges = map(CartesianIndices(edges)) do I
        return fix_gauge_edge(edges[I], gauges[I], _incoming_gauge(gauges, I), allocator)
    end
    return _rebuild_env(env, aligned_corners, aligned_edges)
end

"""Apply opposite gauges to the left and right singular vectors on each projector bond."""
function apply_bond_gauges(
        U::Array{Ut, 3}, V::Array{Vt, 3}, gauges, allocator
    ) where {Ut <: AbstractTensorMap, Vt <: AbstractTensorMap}
    U_fixed = map(CartesianIndices(U)) do I
        return U[I] * _incoming_gauge(gauges, I)'
    end
    V_fixed = map(CartesianIndices(V)) do I
        return _incoming_gauge(gauges, I) * V[I]
    end
    return U_fixed, V_fixed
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
