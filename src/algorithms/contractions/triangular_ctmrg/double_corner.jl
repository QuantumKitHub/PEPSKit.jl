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

# Double-corner matrix `mat[χW D240; χE D300]` of site (r, c) in direction `dir`:
#
#                          C_d ----- χN ----- C_dp1
#                         /   \               /   \
#                     χNW      D120       D60       χNE
#                   /               \   /               \
#              Ea_dm1 --- D180 ------ O ------ D0 ---- Eb_dp1
#              /                   /    \                   \
#            /                   /         \                   \
#        χW                 D240           D300                 χE
#
#   O = rotl60(network[r, c], dir - 1)
function build_double_corner_matrix_triangular(network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, dir::Int, r::Int, c::Int, allocator) where {P <: PFTensorTriangular}
    cell = _cell(network)
    O = rotl60(network[_cellsite(network, r, c)...], mod(dir - 1, 6))
    C_d = env.C[_coordinates(dir, 0, r, c, cell)...]
    C_dp1 = env.C[_coordinates(dir + 1, 0, r, c, cell)...]
    Ea_dm1 = env.Ea[_coordinates(dir - 1, 0, r, c, cell)...]
    Eb_dp1 = env.Eb[_coordinates(dir + 1, 1, r, c, cell)...]
    @tensor opt = true allocator = allocator mat[χW D240; χE D300] :=
        C_d[χNW D120; χN] * C_dp1[χN D60; χNE] * Ea_dm1[χW D180; χNW] * Eb_dp1[χNE D0; χE] *
        O[D180 D240 D300; D120 D60 D0]
    return mat
end

# Same network as the `build_double_corner_matrix_triangular` method for `PFTensorTriangular` (drawing above),
# with every virtual leg D replaced by the pair (Dt, Db) and every site by ket ─ d ─ conj(bra).
# Result: `mat[χW Dt240 Db240; χE Dt300 Db300]`.
function build_double_corner_matrix_triangular(network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, dir::Int, r::Int, c::Int, allocator) where {P <: PEPSSandwichTriangular}
    cell = _cell(network)
    O = network[_cellsite(network, r, c)...]
    ket_O = rotl60(ket(O), mod(dir - 1, 6))
    bra_O = rotl60(bra(O), mod(dir - 1, 6))
    C_d = env.C[_coordinates(dir, 0, r, c, cell)...]
    C_dp1 = env.C[_coordinates(dir + 1, 0, r, c, cell)...]
    Ea_dm1 = env.Ea[_coordinates(dir - 1, 0, r, c, cell)...]
    Eb_dp1 = env.Eb[_coordinates(dir + 1, 1, r, c, cell)...]
    @tensor opt = true allocator = allocator mat[χW Dt240 Db240; χE Dt300 Db300] :=
        C_d[χNW Dt120 Db120; χN] * C_dp1[χN Dt60 Db60; χNE] *
        Ea_dm1[χW Dt180 Db180; χNW] * Eb_dp1[χNE Dt0 Db0; χE] *
        ket_O[d; Dt120 Dt60 Dt0 Dt300 Dt240 Dt180] *
        conj(bra_O[d; Db120 Db60 Db0 Db300 Db240 Db180])
    return mat
end
