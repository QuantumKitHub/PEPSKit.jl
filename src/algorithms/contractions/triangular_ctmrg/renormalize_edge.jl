# Directions refer to the local frame after rotl60; t/b denote ket/bra layers.
#
# Drawings: shown in the local frame obtained with `rotl60(·, dir - 1)`, in which the corner
# `C_d` sits at the NW of the central site. Tensor names are the variable names in the code:
# `C_d`, `C_dp1`, `Ea_dm1`, ... stand for C[dir], C[dir + 1], Ea[dir - 1], ... ("p" = plus,
# "m" = minus), each taken at its `_coordinates` around the central site.
#
#   Virtual legs of a site tensor O (labelled by their angle in degrees):
#
#        D120   D60
#           \   /
#    D180 -- O -- D0
#           /   \
#        D240   D300
#
#   Corners C[k] and edges Ea[k], Eb[k] have legs [χ_in D; χ_out], ordered clockwise
#   around the boundary:  ... -> C[k] -> Eb[k] -> Ea[k] -> C[k+1] -> ...
#   A label without a tensor at its end (e.g. `χW`, `D240`) is an open leg of the result.
#
#   For `PEPSSandwichTriangular` every virtual leg D is a ket/bra pair (Dt, Db), and every
#   site O is the double layer  ket(O)  ─ d ─  conj(bra(O))  traced over the physical leg d.

# Semi-renormalized edge `mat[χW D240; χE D300]` (normalized): the edges Ea_d, Eb_d
# absorb site (r, c), and the projectors Pa, Pb compress the χ ⊗ D legs left and right:
#
#                 Ea_d ----- χN ----- Eb_d
#                 /   \               /   \
#             χNW      D120       D60       χNE
#           /               \   /               \
#        Pa ----- D180 ------ O ------ D0 ------ Pb
#         |                 /   \                 |
#         |              /         \              |
#         |           /               \           |
#        χW       D240                D300       χE
#
#   O  = rotl60(network[r, c], dir - 1)
#   Pa = Pas[dir, <W neighbour of (r, c)>]   Pa[χW; χNW D180]
#   Pb = Pbs[dir, r, c]                       Pb[χNE D0; χE]
#
#   (For `PEPSSandwichTriangular`, shown here, D stands for (Dt, Db):
#    `mat[χW Dt240 Db240; χE Dt300 Db300]`.)
function semi_renormalize_edge(network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, Pas, Pbs, dir, r, c, allocator) where {P <: PEPSSandwichTriangular}
    cell = _cell(network)
    O = network[_cellsite(network, r, c)...]
    ket_O = rotl60(ket(O), mod(dir - 1, 6))
    bra_O = rotl60(bra(O), mod(dir - 1, 6))
    Ea_d = env.Ea[_coordinates(dir, 0, r, c, cell)...]
    Eb_d = env.Eb[_coordinates(dir, 1, r, c, cell)...]
    Pa = Pas[_coordinates(dir, 5, r, c, cell)...]
    Pb = Pbs[dir, r, c]
    @tensor opt = true allocator = allocator mat[χW Dt240 Db240; χE Dt300 Db300] :=
        Pa[χW; χNW Dt180 Db180] * Pb[χNE Dt0 Db0; χE] *
        Ea_d[χNW Dt120 Db120; χN] * Eb_d[χN Dt60 Db60; χNE] *
        ket_O[d; Dt120 Dt60 Dt0 Dt300 Dt240 Dt180] *
        conj(bra_O[d; Db120 Db60 Db0 Db300 Db240 Db180])
    return mat / norm(mat)
end

# Same network as the `semi_renormalize_edge` method for `PEPSSandwichTriangular` (drawing
# above), with single-layer legs D: `mat[χW D240; χE D300]`.
function semi_renormalize_edge(network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, Pas, Pbs, dir, r, c, allocator) where {P <: PFTensorTriangular}
    cell = _cell(network)
    O = rotl60(network[_cellsite(network, r, c)...], mod(dir - 1, 6))
    Ea_d = env.Ea[_coordinates(dir, 0, r, c, cell)...]
    Eb_d = env.Eb[_coordinates(dir, 1, r, c, cell)...]
    Pa = Pas[_coordinates(dir, 5, r, c, cell)...]
    Pb = Pbs[dir, r, c]
    @tensor opt = true allocator = allocator mat[χW D240; χE D300] :=
        Pa[χW; χNW D180] * Pb[χNE D0; χE] *
        Ea_d[χNW D120; χN] * Eb_d[χN D60; χNE] *
        O[D180 D240 D300; D120 D60 D0]
    return mat / norm(mat)
end
