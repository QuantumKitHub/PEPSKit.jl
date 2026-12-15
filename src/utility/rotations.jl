const NORTH = 1
const EAST = 2
const SOUTH = 3
const WEST = 4

const NORTHWEST = 1
const NORTHEAST = 2
const SOUTHEAST = 3
const SOUTHWEST = 4

"""
$(SIGNATURES)

Rotate the `dir` direction of `t` to face north by successive applications of `rotl90`.
"""
rotate_north(t, dir) = mod1(dir, 4) == NORTH ? t : rotate_north(rotl90(t), dir - 1)

"""
Rotate the unit cell and direction labels of `a[direction, row, column]` together on a square lattice.
The unit cell may be rectangular, and the four lattice directions are numbered clockwise in 90° increments.
Use `shift = -1` for a counterclockwise quarter turn, `1` for a clockwise quarter turn, and `±2` for a half turn.
Each output direction `d` reads from input direction `mod1(d - shift, size(a, 1))`.
For example, after a counterclockwise turn the new north slice is `rotl90(a[EAST, :, :])`.
A single stored direction, as for C4v corners, stays in the same slot.
The entries themselves are unchanged.
"""
function _rotate_square_directions(a::AbstractArray{T, 3}, shift::Int) where {T}
    n, rows, cols = size(a)
    if shift == -1
        return T[a[_next(d, n), j, cols + 1 - i] for d in 1:n, i in 1:cols, j in 1:rows]
    elseif shift == 1
        return T[a[_prev(d, n), rows + 1 - j, i] for d in 1:n, i in 1:cols, j in 1:rows]
    else # Both ±2 are half turns.
        return T[a[mod1(d + 2, n), rows + 1 - i, cols + 1 - j] for d in 1:n, i in 1:rows, j in 1:cols]
    end
end

# The adjoint of a permutation is its inverse.
function ChainRulesCore.rrule(::typeof(_rotate_square_directions), a::AbstractArray{T, 3}, shift::Int) where {T}
    function rotate_pullback(Δ)
        dy = unthunk(Δ)
        da = dy isa AbstractZero ? dy : _rotate_square_directions(dy, -shift)
        return NoTangent(), da, NoTangent()
    end
    return _rotate_square_directions(a, shift), rotate_pullback
end
