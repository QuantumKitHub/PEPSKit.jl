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

# Half-infinite environments ρL and ρR below the edge at site (r, c) in direction `dir`.
# O_L is the neighbour of (r, c) in direction dir + 4 (SW in the local frame), O_R the
# neighbour in direction dir + 3 (SE). All corners/edges are taken around O_L resp. O_R.
#
#   ρL[χSE D0; χN D60]
#
#                  C_d ------- χN          D60
#                 /   \                 /
#             χNW      D120          /
#           /               \     /
#       C_dm1 --- D180 ----- O_L --------------- D0
#           \               /   \
#             χSW      D240      D300
#                 \   /               \
#                 C_dm2 ---- χS ---- Ea_dp3 ---------- χSE
#
#   ρR[χN D120; χSW D180]
#
#                   D120         χN ------- C_dp1
#                         \                 /   \
#                            \          D60       χNE
#                               \     /               \
#             D180 --------------- O_R ----- D0 ----- C_dp2
#                                 /   \               /
#                            D240      D300       χSE
#                           /               \   /
#        χSW --------- Eb_dp3 ---- χS ----- C_dp3
#
#   O_L, O_R = rotl60(network[·], dir - 1) at those two sites (ket_L/bra_L and ket_R/bra_R
#   in the `PEPSSandwichTriangular` method)
#
#   In `renormalize_edges` they enclose the semi-renormalized edge `mat` of (r, c):
#   ρL * mat * ρR, where ρL's (χN, D60) meet mat's (χW, D240) and mat's (χE, D300)
#   meet ρR's (χN, D120). ρL's χSE and ρR's χSW sit at the same boundary site (below
#   O_L and O_R); ρL's D0 and ρR's D180 are the two ends of the O_L-O_R bond.
#
#   (For `PEPSSandwichTriangular`, shown here, D stands for (Dt, Db).)
function build_halfinfinite_environments(network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, dir, r, c, allocator) where {P <: PEPSSandwichTriangular}
    cell = _cell(network)
    rL, cL = _coordinates(dir + 4, 0, r, c, cell)[2:3]
    rR, cR = _coordinates(dir + 3, 0, r, c, cell)[2:3]
    O_L = network[_cellsite(network, rL, cL)...]
    ket_L = rotl60(ket(O_L), mod(dir - 1, 6))
    bra_L = rotl60(bra(O_L), mod(dir - 1, 6))
    O_R = network[_cellsite(network, rR, cR)...]
    ket_R = rotl60(ket(O_R), mod(dir - 1, 6))
    bra_R = rotl60(bra(O_R), mod(dir - 1, 6))
    C_d = env.C[_coordinates(dir, 0, rL, cL, cell)...]
    C_dm1 = env.C[_coordinates(dir - 1, 0, rL, cL, cell)...]
    C_dm2 = env.C[_coordinates(dir - 2, 0, rL, cL, cell)...]
    Ea_dp3 = env.Ea[_coordinates(dir + 3, 0, rL, cL, cell)...]
    C_dp1 = env.C[_coordinates(dir + 1, 0, rR, cR, cell)...]
    C_dp2 = env.C[_coordinates(dir + 2, 0, rR, cR, cell)...]
    C_dp3 = env.C[_coordinates(dir + 3, 0, rR, cR, cell)...]
    Eb_dp3 = env.Eb[_coordinates(dir + 3, 1, rR, cR, cell)...]
    @tensor opt = true allocator = allocator ρL[χSE Dt0 Db0; χN Dt60 Db60] :=
        C_d[χNW Dt120 Db120; χN] * C_dm1[χSW Dt180 Db180; χNW] * C_dm2[χS Dt240 Db240; χSW] *
        Ea_dp3[χSE Dt300 Db300; χS] *
        ket_L[d; Dt120 Dt60 Dt0 Dt300 Dt240 Dt180] *
        conj(bra_L[d; Db120 Db60 Db0 Db300 Db240 Db180])
    @tensor opt = true allocator = allocator ρR[χN Dt120 Db120; χSW Dt180 Db180] :=
        C_dp1[χN Dt60 Db60; χNE] * C_dp2[χNE Dt0 Db0; χSE] * C_dp3[χSE Dt300 Db300; χS] *
        Eb_dp3[χS Dt240 Db240; χSW] *
        ket_R[d; Dt120 Dt60 Dt0 Dt300 Dt240 Dt180] *
        conj(bra_R[d; Db120 Db60 Db0 Db300 Db240 Db180])
    return ρL, ρR
end

# Same networks as the `build_halfinfinite_environments` method for
# `PEPSSandwichTriangular` (drawings above), with single-layer legs D:
# `ρL[χSE D0; χN D60]` and `ρR[χN D120; χSW D180]`.
function build_halfinfinite_environments(network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, dir, r, c, allocator) where {P <: PFTensorTriangular}
    cell = _cell(network)
    rL, cL = _coordinates(dir + 4, 0, r, c, cell)[2:3]
    rR, cR = _coordinates(dir + 3, 0, r, c, cell)[2:3]
    O_L = rotl60(network[_cellsite(network, rL, cL)...], mod(dir - 1, 6))
    O_R = rotl60(network[_cellsite(network, rR, cR)...], mod(dir - 1, 6))
    C_d = env.C[_coordinates(dir, 0, rL, cL, cell)...]
    C_dm1 = env.C[_coordinates(dir - 1, 0, rL, cL, cell)...]
    C_dm2 = env.C[_coordinates(dir - 2, 0, rL, cL, cell)...]
    Ea_dp3 = env.Ea[_coordinates(dir + 3, 0, rL, cL, cell)...]
    C_dp1 = env.C[_coordinates(dir + 1, 0, rR, cR, cell)...]
    C_dp2 = env.C[_coordinates(dir + 2, 0, rR, cR, cell)...]
    C_dp3 = env.C[_coordinates(dir + 3, 0, rR, cR, cell)...]
    Eb_dp3 = env.Eb[_coordinates(dir + 3, 1, rR, cR, cell)...]
    @tensor opt = true allocator = allocator ρL[χSE D0; χN D60] :=
        C_d[χNW D120; χN] * C_dm1[χSW D180; χNW] * C_dm2[χS D240; χSW] *
        Ea_dp3[χSE D300; χS] *
        O_L[D180 D240 D300; D120 D60 D0]
    @tensor opt = true allocator = allocator ρR[χN D120; χSW D180] :=
        C_dp1[χN D60; χNE] * C_dp2[χNE D0; χSE] * C_dp3[χSE D300; χS] *
        Eb_dp3[χS D240; χSW] *
        O_R[D180 D240 D300; D120 D60 D0]
    return ρL, ρR
end
