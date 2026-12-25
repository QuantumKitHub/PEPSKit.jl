# Drawings: the network is drawn on the triangular lattice in the global frame. The
# neighbours of site (r, c) are
#
#          (r-1, c)    (r-1, c+1)
#              NW        NE
#   (r, c-1) W --  (r, c)  -- E (r, c+1)
#              SW        SE
#         (r+1, c-1)    (r+1, c)
#
# and every environment tensor is taken at the lattice site at which it is drawn.
# Ea[k]/Eb[k] pairs at one boundary site are drawn slightly apart.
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

# Single site (r, c) surrounded by its six corners (no edge tensors), with `op` inserted:
#
#                C1 ---- χN ---- C2
#               /   \           /   \
#            χNW    D120     D60     χNE
#           /           \   /           \
#        C6 --- D180 ---- O ---- D0 ---- C3
#           \           /   \           /
#            χSW    D240    D300     χSE
#               \   /           \   /
#                C5 ---- χS ---- C4
#
#   O = network[r, c]
#
#   The physical legs of the site are not traced but contracted with `op`:
#
#          ket(O)
#            | dt
#          [op]          op[db; dt]
#            | db
#       conj(bra(O))
function _contract_corners((r, c)::Tuple{Int, Int}, network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, op::AbstractTensorMap{E, S, 1, 1}, allocator) where {P <: PEPSSandwichTriangular, E, S}
    O = network[_cellsite(network, r, c)...]
    C1 = env.C[1, _cellsite(network, r - 1, c)...]
    C2 = env.C[2, _cellsite(network, r - 1, c + 1)...]
    C3 = env.C[3, _cellsite(network, r, c + 1)...]
    C4 = env.C[4, _cellsite(network, r + 1, c)...]
    C5 = env.C[5, _cellsite(network, r + 1, c - 1)...]
    C6 = env.C[6, _cellsite(network, r, c - 1)...]
    return @tensor opt = true allocator = allocator C1[χNW Dt120 Db120; χN] * C2[χN Dt60 Db60; χNE] * C3[χNE Dt0 Db0; χSE] *
        C4[χSE Dt300 Db300; χS] * C5[χS Dt240 Db240; χSW] * C6[χSW Dt180 Db180; χNW] *
        ket(O)[dt; Dt120 Dt60 Dt0 Dt300 Dt240 Dt180] * conj(bra(O)[db; Db120 Db60 Db0 Db300 Db240 Db180]) * op[db; dt]
end

# Horizontal pair O_L = (r, c), O_R = (r, c + 1), closed by the environment, with `op` inserted:
#
#                        C1 -------- χaN ------- Eb1 --- χCN --- Ea1 ------- χbN ------- C2
#                     /       \                 /                   \                 /       \
#                χNW            DL120       DL60                    DR120       DR60             χNE
#             /                       \     /                           \     /                       \
#        C6 ----------- DL180 ---------- O_L ----------- DL0 ----------- O_R ----------- DR0 ----------- C3
#             \                       /     \                           /     \                       /
#                χSW            DL240       DL300                   DR240       DR300            χSE
#                     \       /                 \                   /                 \       /
#                        C5 -------- χbS ------- Ea4 --- χCS --- Eb4 ------- χaS ------- C4
#
#   O_L = network[r, c],  O_R = network[r, c + 1]
#
#   The physical legs of both sites are contracted with the two-site operator `op`:
#
#              ket(O_L)            ket(O_R)
#                 | dtL               | dtR
#                [=========op=========]     op[dbL dbR; dtL dtR]
#                 | dbL               | dbR
#           conj(bra(O_L))      conj(bra(O_R))
function _contract_edges_0((r, c)::Tuple{Int, Int}, network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, op::AbstractTensorMap{E, S, 2, 2}, allocator) where {P <: PEPSSandwichTriangular, E, S}
    O_L = network[_cellsite(network, r, c)...]
    O_R = network[_cellsite(network, r, c + 1)...]
    C1 = env.C[1, _cellsite(network, r - 1, c)...]
    Eb1 = env.Eb[1, _cellsite(network, r - 1, c + 1)...]
    Ea1 = env.Ea[1, _cellsite(network, r - 1, c + 1)...]
    C2 = env.C[2, _cellsite(network, r - 1, c + 2)...]
    C3 = env.C[3, _cellsite(network, r, c + 2)...]
    C4 = env.C[4, _cellsite(network, r + 1, c + 1)...]
    Eb4 = env.Eb[4, _cellsite(network, r + 1, c)...]
    Ea4 = env.Ea[4, _cellsite(network, r + 1, c)...]
    C5 = env.C[5, _cellsite(network, r + 1, c - 1)...]
    C6 = env.C[6, _cellsite(network, r, c - 1)...]
    return @tensor opt = true allocator = allocator ket(O_L)[dtL; DLt120 DLt60 DLt0 DLt300 DLt240 DLt180] * ket(O_R)[dtR; DRt120 DRt60 DRt0 DRt300 DRt240 DLt0] *
        conj(bra(O_L)[dbL; DLb120 DLb60 DLb0 DLb300 DLb240 DLb180]) * conj(bra(O_R)[dbR; DRb120 DRb60 DRb0 DRb300 DRb240 DLb0]) *
        C1[χNW DLt120 DLb120; χaN] * C2[χbN DRt60 DRb60; χNE] * C3[χNE DRt0 DRb0; χSE] *
        C4[χSE DRt300 DRb300; χaS] * C5[χbS DLt240 DLb240; χSW] * C6[χSW DLt180 DLb180; χNW] *
        Eb1[χaN DLt60 DLb60; χCN] * Ea1[χCN DRt120 DRb120; χbN] *
        Eb4[χaS DRt240 DRb240; χCS] * Ea4[χCS DLt300 DLb300; χbS] *
        op[dbL dbR; dtL dtR]
end

# Anti-diagonal pair O_TR = (r, c), O_BL = (r + 1, c - 1), closed by the environment, with `op` inserted:
#
#                                        C1 ------------ χN ------------ C2
#                                       /   \                           /   \
#                                     /       \                       /       \
#                                   /           \                   /           \
#                               χbNW           DTR120           DTR60            χNE
#                               /                   \           /                   \
#                             /                       \       /                       \
#                           /                           \   /                           \
#                        Ea6 --------- DTR180 --------- O_TR ---------- DTR0 ----------- C3
#                       /                               /       \                       /
#                   χCNW                              /            DTR300           χaSE
#                   /                               /                       \       /
#                Eb6                            DBL60                            Eb3
#               /       \                       /                               /
#           χaNW           DBL120             /                             χCSE
#           /                       \       /                               /
#        C6 ---------- DBL180 --------- O_BL ---------- DBL0 ----------- Ea3
#           \                           /   \                           /
#             \                       /       \                       /
#               \                   /           \                   /
#                χSW           DBL240          DBL300           χbSE
#                   \           /                   \           /
#                     \       /                       \       /
#                       \   /                           \   /
#                        C5 ------------ χS ------------ C4
#
#   O_TR = network[r, c],  O_BL = network[r + 1, c - 1]
#
#   The physical legs of both sites are contracted with the two-site operator `op`:
#
#              ket(O_TR)           ket(O_BL)
#                 | dtTR              | dtBL
#                [=========op=========]     op[dbTR dbBL; dtTR dtBL]
#                 | dbTR              | dbBL
#           conj(bra(O_TR))     conj(bra(O_BL))
function _contract_edges_60((r, c)::Tuple{Int, Int}, network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, op::AbstractTensorMap{E, S, 2, 2}, allocator) where {P <: PEPSSandwichTriangular, E, S}
    O_TR = network[_cellsite(network, r, c)...]
    O_BL = network[_cellsite(network, r + 1, c - 1)...]
    C1 = env.C[1, _cellsite(network, r - 1, c)...]
    C2 = env.C[2, _cellsite(network, r - 1, c + 1)...]
    C3 = env.C[3, _cellsite(network, r, c + 1)...]
    Eb3 = env.Eb[3, _cellsite(network, r + 1, c)...]
    Ea3 = env.Ea[3, _cellsite(network, r + 1, c)...]
    C4 = env.C[4, _cellsite(network, r + 2, c - 1)...]
    C5 = env.C[5, _cellsite(network, r + 2, c - 2)...]
    C6 = env.C[6, _cellsite(network, r + 1, c - 2)...]
    Eb6 = env.Eb[6, _cellsite(network, r, c - 1)...]
    Ea6 = env.Ea[6, _cellsite(network, r, c - 1)...]
    return @tensor opt = true allocator = allocator ket(O_TR)[dtTR; DTRt120 DTRt60 DTRt0 DTRt300 DBLt60 DTRt180] * ket(O_BL)[dtBL; DBLt120 DBLt60 DBLt0 DBLt300 DBLt240 DBLt180] *
        conj(bra(O_TR)[dbTR; DTRb120 DTRb60 DTRb0 DTRb300 DBLb60 DTRb180]) * conj(bra(O_BL)[dbBL; DBLb120 DBLb60 DBLb0 DBLb300 DBLb240 DBLb180]) *
        C1[χbNW DTRt120 DTRb120; χN] * C2[χN DTRt60 DTRb60; χNE] * C3[χNE DTRt0 DTRb0; χaSE] *
        C4[χbSE DBLt300 DBLb300; χS] * C5[χS DBLt240 DBLb240; χSW] * C6[χSW DBLt180 DBLb180; χaNW] *
        Eb3[χaSE DTRt300 DTRb300; χCSE] * Ea3[χCSE DBLt0 DBLb0; χbSE] *
        Eb6[χaNW DBLt120 DBLb120; χCNW] * Ea6[χCNW DTRt180 DTRb180; χbNW] *
        op[dbTR dbBL; dtTR dtBL]
end

# Diagonal pair O_TL = (r, c), O_BR = (r + 1, c), closed by the environment, with `op` inserted:
#
#                        C1 ------------ χN ------------ C2
#                       /   \                           /   \
#                     /       \                       /       \
#                   /           \                   /           \
#                χNW           DTL120           DTL60           χaNE
#               /                   \           /                   \
#             /                       \       /                       \
#           /                           \   /                           \
#        C6 ---------- DTL180 --------- O_TL ---------- DTL0 ----------- Eb2
#           \                       /       \                               \
#           χbSW           DTL240             \                             χCNE
#               \       /                       \                               \
#                Ea5                           DTL300                            Ea2
#                   \                               \                       /       \
#                   χCSW                              \             DBR60           χbNE
#                       \                               \       /                       \
#                        Eb5 --------- DBR180 --------- O_BR ---------- DBR0 ----------- C3
#                           \                           /   \                           /
#                             \                       /       \                       /
#                               \                   /           \                   /
#                               χaSW           DBR240          DBR300            χSE
#                                   \           /                   \           /
#                                     \       /                       \       /
#                                       \   /                           \   /
#                                        C5 ------------ χS ------------ C4
#
#   O_TL = network[r, c],  O_BR = network[r + 1, c]
#
#   The physical legs of both sites are contracted with the two-site operator `op`:
#
#              ket(O_TL)           ket(O_BR)
#                 | dtTL              | dtBR
#                [=========op=========]     op[dbTL dbBR; dtTL dtBR]
#                 | dbTL              | dbBR
#           conj(bra(O_TL))     conj(bra(O_BR))
function _contract_edges_120((r, c)::Tuple{Int, Int}, network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, op::AbstractTensorMap{E, S, 2, 2}, allocator) where {P <: PEPSSandwichTriangular, E, S}
    O_TL = network[_cellsite(network, r, c)...]
    O_BR = network[_cellsite(network, r + 1, c)...]
    C1 = env.C[1, _cellsite(network, r - 1, c)...]
    C2 = env.C[2, _cellsite(network, r - 1, c + 1)...]
    Eb2 = env.Eb[2, _cellsite(network, r, c + 1)...]
    Ea2 = env.Ea[2, _cellsite(network, r, c + 1)...]
    C3 = env.C[3, _cellsite(network, r + 1, c + 1)...]
    C4 = env.C[4, _cellsite(network, r + 2, c)...]
    C5 = env.C[5, _cellsite(network, r + 2, c - 1)...]
    Eb5 = env.Eb[5, _cellsite(network, r + 1, c - 1)...]
    Ea5 = env.Ea[5, _cellsite(network, r + 1, c - 1)...]
    C6 = env.C[6, _cellsite(network, r, c - 1)...]
    return @tensor opt = true allocator = allocator ket(O_TL)[dtTL; DTLt120 DTLt60 DTLt0 DTLt300 DTLt240 DTLt180] * ket(O_BR)[dtBR; DTLt300 DBRt60 DBRt0 DBRt300 DBRt240 DBRt180] *
        conj(bra(O_TL)[dbTL; DTLb120 DTLb60 DTLb0 DTLb300 DTLb240 DTLb180]) * conj(bra(O_BR)[dbBR; DTLb300 DBRb60 DBRb0 DBRb300 DBRb240 DBRb180]) *
        C1[χNW DTLt120 DTLb120; χN] * C2[χN DTLt60 DTLb60; χaNE] * C3[χbNE DBRt0 DBRb0; χSE] *
        C4[χSE DBRt300 DBRb300; χS] * C5[χS DBRt240 DBRb240; χaSW] * C6[χbSW DTLt180 DTLb180; χNW] *
        Eb2[χaNE DTLt0 DTLb0; χCNE] * Ea2[χCNE DBRt60 DBRb60; χbNE] *
        Eb5[χaSW DBRt180 DBRb180; χCSW] * Ea5[χCSW DTLt240 DTLb240; χbSW] *
        op[dbTL dbBR; dtTL dtBR]
end
