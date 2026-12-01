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

# Horizontal pair O_L = (r, c), O_R = (r, c + 1), closed by the environment:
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
function _contract_edges_0((r, c)::Tuple{Int, Int}, network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, allocator) where {P <: PFTensorTriangular}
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
    return @tensor opt = true allocator = allocator O_L[DL180 DL240 DL300; DL120 DL60 DL0] * O_R[DL0 DR240 DR300; DR120 DR60 DR0] *
        C1[χNW DL120; χaN] * C2[χbN DR60; χNE] * C3[χNE DR0; χSE] *
        C4[χSE DR300; χaS] * C5[χbS DL240; χSW] * C6[χSW DL180; χNW] *
        Eb1[χaN DL60; χCN] * Ea1[χCN DR120; χbN] *
        Eb4[χaS DR240; χCS] * Ea4[χCS DL300; χbS]
end

# Anti-diagonal pair O_TR = (r, c), O_BL = (r + 1, c - 1), closed by the environment:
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
function _contract_edges_60((r, c)::Tuple{Int, Int}, network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, allocator) where {P <: PFTensorTriangular}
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
    return @tensor opt = true allocator = allocator O_TR[DTR180 DBL60 DTR300; DTR120 DTR60 DTR0] * O_BL[DBL180 DBL240 DBL300; DBL120 DBL60 DBL0] *
        C1[χbNW DTR120; χN] * C2[χN DTR60; χNE] * C3[χNE DTR0; χaSE] *
        C4[χbSE DBL300; χS] * C5[χS DBL240; χSW] * C6[χSW DBL180; χaNW] *
        Eb3[χaSE DTR300; χCSE] * Ea3[χCSE DBL0; χbSE] *
        Eb6[χaNW DBL120; χCNW] * Ea6[χCNW DTR180; χbNW]
end

# Diagonal pair O_TL = (r, c), O_BR = (r + 1, c), closed by the environment:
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
function _contract_edges_120((r, c)::Tuple{Int, Int}, network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, allocator) where {P <: PFTensorTriangular}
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
    return @tensor opt = true O_TL[DTL180 DTL240 DTL300; DTL120 DTL60 DTL0] * O_BR[DBR180 DBR240 DBR300; DTL300 DBR60 DBR0] *
        C1[χNW DTL120; χN] * C2[χN DTL60; χaNE] * C3[χbNE DBR0; χSE] *
        C4[χSE DBR300; χS] * C5[χS DBR240; χaSW] * C6[χbSW DTL180; χNW] *
        Eb2[χaNE DTL0; χCNE] * Ea2[χCNE DBR60; χbNE] *
        Eb5[χaSW DBR180; χCSW] * Ea5[χCSW DTL240; χbSW]
end

# Seven-site patch: O = (r, c) and its six neighbours O_NW, O_NE, O_E, O_SE, O_SW, O_W,
# closed by six corners and six Ea/Eb edge pairs:
#
#                                        C1 -------- χbN ------- Eb1 --- χCN --- Ea1 ------- χaN ------- C2
#                                       /   \                    /                 \                    /   \
#                                     /       \                 /                   \                 /       \
#                                   /           \              /                     \              /           \
#                               χaNW           DNW120       DNW60                  DNE120       DNE60           χbNE
#                               /                   \        /                         \        /                   \
#                             /                       \     /                           \     /                       \
#                           /                           \  /                             \  /                           \
#                        Ea6 --------- DNW180 --------- O_NW ---------- DNW0 ---------- O_NE ---------- DNE0 ----------- Eb2
#                       /                               /   \                           /   \                               \
#                   χCNW                              /       \                       /       \                             χCNE
#                   /                               /           \                   /           \                               \
#                Eb6                            DW60           DNW300          DNE240          DNE300                            Ea2
#               /       \                       /                   \           /                   \                       /       \
#           χbNW            DW120             /                       \       /                       \             DE60            χaNE
#           /                       \       /                           \   /                           \       /                       \
#        C6 ----------- DW180 ---------- O_W ----------- DW0 ------------ O ----------- DE180 ---------- O_E ----------- DE0 ----------- C3
#           \                       /       \                           /   \                           /       \                       /
#           χaSW            DW240             \                       /       \                       /             DE300           χbSE
#               \       /                       \                   /           \                   /                       \       /
#                Ea5                           DSW120           DSW60          DSE120           DE240                            Eb3
#                   \                               \           /                   \           /                               /
#                   χCSW                              \       /                       \       /                             χCSE
#                       \                               \   /                           \   /                               /
#                        Eb5 --------- DSW180 --------- O_SW --------- DSE180 --------- O_SE ---------- DSE0 ----------- Ea3
#                           \                           /  \                             /  \                           /
#                             \                       /     \                           /     \                       /
#                               \                   /        \                         /        \                   /
#                               χbSW           DSW240      DSW300                  DSE240      DSE300           χaSE
#                                   \           /              \                     /              \           /
#                                     \       /                 \                   /                 \       /
#                                       \   /                    \                 /                    \   /
#                                        C5 -------- χaS ------- Ea4 --- χCS --- Eb4 ------- χbS ------- C4
#
#   O = network[r, c], O_NW = network[r - 1, c], O_NE = network[r - 1, c + 1], O_E = network[r, c + 1],
#   O_SE = network[r + 1, c], O_SW = network[r + 1, c - 1], O_W = network[r, c - 1]
function _contract_site_large((r, c)::Tuple{Int, Int}, network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, allocator) where {P <: PFTensorTriangular}
    O = network[_cellsite(network, r, c)...]
    O_NW = network[_cellsite(network, r - 1, c)...]
    O_NE = network[_cellsite(network, r - 1, c + 1)...]
    O_E = network[_cellsite(network, r, c + 1)...]
    O_SE = network[_cellsite(network, r + 1, c)...]
    O_SW = network[_cellsite(network, r + 1, c - 1)...]
    O_W = network[_cellsite(network, r, c - 1)...]
    C1 = env.C[1, _cellsite(network, r - 2, c)...]
    Eb1 = env.Eb[1, _cellsite(network, r - 2, c + 1)...]
    Ea1 = env.Ea[1, _cellsite(network, r - 2, c + 1)...]
    C2 = env.C[2, _cellsite(network, r - 2, c + 2)...]
    Eb2 = env.Eb[2, _cellsite(network, r - 1, c + 2)...]
    Ea2 = env.Ea[2, _cellsite(network, r - 1, c + 2)...]
    C3 = env.C[3, _cellsite(network, r, c + 2)...]
    Eb3 = env.Eb[3, _cellsite(network, r + 1, c + 1)...]
    Ea3 = env.Ea[3, _cellsite(network, r + 1, c + 1)...]
    C4 = env.C[4, _cellsite(network, r + 2, c)...]
    Eb4 = env.Eb[4, _cellsite(network, r + 2, c - 1)...]
    Ea4 = env.Ea[4, _cellsite(network, r + 2, c - 1)...]
    C5 = env.C[5, _cellsite(network, r + 2, c - 2)...]
    Eb5 = env.Eb[5, _cellsite(network, r + 1, c - 2)...]
    Ea5 = env.Ea[5, _cellsite(network, r + 1, c - 2)...]
    C6 = env.C[6, _cellsite(network, r, c - 2)...]
    Eb6 = env.Eb[6, _cellsite(network, r - 1, c - 1)...]
    Ea6 = env.Ea[6, _cellsite(network, r - 1, c - 1)...]
    return @tensor opt = true allocator = allocator O_NW[DNW180 DW60 DNW300; DNW120 DNW60 DNW0] * O_NE[DNW0 DNE240 DNE300; DNE120 DNE60 DNE0] *
        O_E[DE180 DE240 DE300; DNE300 DE60 DE0] * O_SE[DSE180 DSE240 DSE300; DSE120 DE240 DSE0] * O_SW[DSW180 DSW240 DSW300; DSW120 DSW60 DSE180] *
        O_W[DW180 DW240 DSW120; DW120 DW60 DW0] * O[DW0 DSW60 DSE120; DNW300 DNE240 DE180] *
        C1[χaNW DNW120; χbN] * Eb1[χbN DNW60; χCN] * Ea1[χCN DNE120; χaN] *
        C2[χaN DNE60; χbNE] * Eb2[χbNE DNE0; χCNE] * Ea2[χCNE DE60; χaNE] *
        C3[χaNE DE0; χbSE] * Eb3[χbSE DE300; χCSE] * Ea3[χCSE DSE0; χaSE] *
        C4[χaSE DSE300; χbS] * Eb4[χbS DSE240; χCS] * Ea4[χCS DSW300; χaS] *
        C5[χaS DSW240; χbSW] * Eb5[χbSW DSW180; χCSW] * Ea5[χCSW DW240; χaSW] *
        C6[χaSW DW180; χbNW] * Eb6[χbNW DW120; χCNW] * Ea6[χCNW DNW180; χaNW]
end

# Single site (r, c) surrounded by its six corners (no edge tensors):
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
function _contract_corners((r, c)::Tuple{Int, Int}, network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, allocator) where {P <: PFTensorTriangular}
    O = network[_cellsite(network, r, c)...]
    C1 = env.C[1, _cellsite(network, r - 1, c)...]
    C2 = env.C[2, _cellsite(network, r - 1, c + 1)...]
    C3 = env.C[3, _cellsite(network, r, c + 1)...]
    C4 = env.C[4, _cellsite(network, r + 1, c)...]
    C5 = env.C[5, _cellsite(network, r + 1, c - 1)...]
    C6 = env.C[6, _cellsite(network, r, c - 1)...]
    return @tensor opt = true allocator = allocator C1[χNW D120; χN] * C2[χN D60; χNE] * C3[χNE D0; χSE] *
        C4[χSE D300; χS] * C5[χS D240; χSW] * C6[χSW D180; χNW] *
        O[D180 D240 D300; D120 D60 D0]
end

# Same network as the `_contract_edges_0` method for `PFTensorTriangular` (drawing above),
# with every virtual leg D replaced by the pair (Dt, Db) and every site by ket ─ d ─ conj(bra).
function _contract_edges_0((r, c)::Tuple{Int, Int}, network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, allocator) where {P <: PEPSSandwichTriangular}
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
    return @tensor opt = true allocator = allocator ket(O_L)[dL; DLt120 DLt60 DLt0 DLt300 DLt240 DLt180] * ket(O_R)[dR; DRt120 DRt60 DRt0 DRt300 DRt240 DLt0] *
        conj(bra(O_L)[dL; DLb120 DLb60 DLb0 DLb300 DLb240 DLb180]) * conj(bra(O_R)[dR; DRb120 DRb60 DRb0 DRb300 DRb240 DLb0]) *
        C1[χNW DLt120 DLb120; χaN] * C2[χbN DRt60 DRb60; χNE] * C3[χNE DRt0 DRb0; χSE] *
        C4[χSE DRt300 DRb300; χaS] * C5[χbS DLt240 DLb240; χSW] * C6[χSW DLt180 DLb180; χNW] *
        Eb1[χaN DLt60 DLb60; χCN] * Ea1[χCN DRt120 DRb120; χbN] *
        Eb4[χaS DRt240 DRb240; χCS] * Ea4[χCS DLt300 DLb300; χbS]
end

# Same network as the `_contract_edges_60` method for `PFTensorTriangular` (drawing above),
# with every virtual leg D replaced by the pair (Dt, Db) and every site by ket ─ d ─ conj(bra).
function _contract_edges_60((r, c)::Tuple{Int, Int}, network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, allocator) where {P <: PEPSSandwichTriangular}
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
    return @tensor opt = true allocator = allocator ket(O_TR)[dTR; DTRt120 DTRt60 DTRt0 DTRt300 DBLt60 DTRt180] * ket(O_BL)[dBL; DBLt120 DBLt60 DBLt0 DBLt300 DBLt240 DBLt180] *
        conj(bra(O_TR)[dTR; DTRb120 DTRb60 DTRb0 DTRb300 DBLb60 DTRb180]) * conj(bra(O_BL)[dBL; DBLb120 DBLb60 DBLb0 DBLb300 DBLb240 DBLb180]) *
        C1[χbNW DTRt120 DTRb120; χN] * C2[χN DTRt60 DTRb60; χNE] * C3[χNE DTRt0 DTRb0; χaSE] *
        C4[χbSE DBLt300 DBLb300; χS] * C5[χS DBLt240 DBLb240; χSW] * C6[χSW DBLt180 DBLb180; χaNW] *
        Eb3[χaSE DTRt300 DTRb300; χCSE] * Ea3[χCSE DBLt0 DBLb0; χbSE] *
        Eb6[χaNW DBLt120 DBLb120; χCNW] * Ea6[χCNW DTRt180 DTRb180; χbNW]
end

# Same network as the `_contract_edges_120` method for `PFTensorTriangular` (drawing above),
# with every virtual leg D replaced by the pair (Dt, Db) and every site by ket ─ d ─ conj(bra).
function _contract_edges_120((r, c)::Tuple{Int, Int}, network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, allocator) where {P <: PEPSSandwichTriangular}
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
    return @tensor opt = true allocator = allocator ket(O_TL)[dTL; DTLt120 DTLt60 DTLt0 DTLt300 DTLt240 DTLt180] * ket(O_BR)[dBR; DTLt300 DBRt60 DBRt0 DBRt300 DBRt240 DBRt180] *
        conj(bra(O_TL)[dTL; DTLb120 DTLb60 DTLb0 DTLb300 DTLb240 DTLb180]) * conj(bra(O_BR)[dBR; DTLb300 DBRb60 DBRb0 DBRb300 DBRb240 DBRb180]) *
        C1[χNW DTLt120 DTLb120; χN] * C2[χN DTLt60 DTLb60; χaNE] * C3[χbNE DBRt0 DBRb0; χSE] *
        C4[χSE DBRt300 DBRb300; χS] * C5[χS DBRt240 DBRb240; χaSW] * C6[χbSW DTLt180 DTLb180; χNW] *
        Eb2[χaNE DTLt0 DTLb0; χCNE] * Ea2[χCNE DBRt60 DBRb60; χbNE] *
        Eb5[χaSW DBRt180 DBRb180; χCSW] * Ea5[χCSW DTLt240 DTLb240; χbSW]
end

# Same network as the `_contract_site_large` method for `PFTensorTriangular` (drawing above),
# with every virtual leg D replaced by the pair (Dt, Db) and every site by ket ─ d ─ conj(bra).
function _contract_site_large((r, c)::Tuple{Int, Int}, network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, allocator) where {P <: PEPSSandwichTriangular}
    O = network[_cellsite(network, r, c)...]
    O_NW = network[_cellsite(network, r - 1, c)...]
    O_NE = network[_cellsite(network, r - 1, c + 1)...]
    O_E = network[_cellsite(network, r, c + 1)...]
    O_SE = network[_cellsite(network, r + 1, c)...]
    O_SW = network[_cellsite(network, r + 1, c - 1)...]
    O_W = network[_cellsite(network, r, c - 1)...]
    C1 = env.C[1, _cellsite(network, r - 2, c)...]
    Eb1 = env.Eb[1, _cellsite(network, r - 2, c + 1)...]
    Ea1 = env.Ea[1, _cellsite(network, r - 2, c + 1)...]
    C2 = env.C[2, _cellsite(network, r - 2, c + 2)...]
    Eb2 = env.Eb[2, _cellsite(network, r - 1, c + 2)...]
    Ea2 = env.Ea[2, _cellsite(network, r - 1, c + 2)...]
    C3 = env.C[3, _cellsite(network, r, c + 2)...]
    Eb3 = env.Eb[3, _cellsite(network, r + 1, c + 1)...]
    Ea3 = env.Ea[3, _cellsite(network, r + 1, c + 1)...]
    C4 = env.C[4, _cellsite(network, r + 2, c)...]
    Eb4 = env.Eb[4, _cellsite(network, r + 2, c - 1)...]
    Ea4 = env.Ea[4, _cellsite(network, r + 2, c - 1)...]
    C5 = env.C[5, _cellsite(network, r + 2, c - 2)...]
    Eb5 = env.Eb[5, _cellsite(network, r + 1, c - 2)...]
    Ea5 = env.Ea[5, _cellsite(network, r + 1, c - 2)...]
    C6 = env.C[6, _cellsite(network, r, c - 2)...]
    Eb6 = env.Eb[6, _cellsite(network, r - 1, c - 1)...]
    Ea6 = env.Ea[6, _cellsite(network, r - 1, c - 1)...]
    return @tensor opt = true allocator = allocator ket(O_NW)[dNW; DNWt120 DNWt60 DNWt0 DNWt300 DWt60 DNWt180] * ket(O_NE)[dNE; DNEt120 DNEt60 DNEt0 DNEt300 DNEt240 DNWt0] *
        ket(O_E)[dE; DNEt300 DEt60 DEt0 DEt300 DEt240 DEt180] * ket(O_SE)[dSE; DSEt120 DEt240 DSEt0 DSEt300 DSEt240 DSEt180] * ket(O_SW)[dSW; DSWt120 DSWt60 DSEt180 DSWt300 DSWt240 DSWt180] *
        ket(O_W)[dW; DWt120 DWt60 DWt0 DSWt120 DWt240 DWt180] * ket(O)[dCenter; DNWt300 DNEt240 DEt180 DSEt120 DSWt60 DWt0] *
        conj(bra(O_NW)[dNW; DNWb120 DNWb60 DNWb0 DNWb300 DWb60 DNWb180]) * conj(bra(O_NE)[dNE; DNEb120 DNEb60 DNEb0 DNEb300 DNEb240 DNWb0]) *
        conj(bra(O_E)[dE; DNEb300 DEb60 DEb0 DEb300 DEb240 DEb180]) * conj(bra(O_SE)[dSE; DSEb120 DEb240 DSEb0 DSEb300 DSEb240 DSEb180]) * conj(bra(O_SW)[dSW; DSWb120 DSWb60 DSEb180 DSWb300 DSWb240 DSWb180]) *
        conj(bra(O_W)[dW; DWb120 DWb60 DWb0 DSWb120 DWb240 DWb180]) * conj(bra(O)[dCenter; DNWb300 DNEb240 DEb180 DSEb120 DSWb60 DWb0]) *
        C1[χaNW DNWt120 DNWb120; χbN] * Eb1[χbN DNWt60 DNWb60; χCN] * Ea1[χCN DNEt120 DNEb120; χaN] *
        C2[χaN DNEt60 DNEb60; χbNE] * Eb2[χbNE DNEt0 DNEb0; χCNE] * Ea2[χCNE DEt60 DEb60; χaNE] *
        C3[χaNE DEt0 DEb0; χbSE] * Eb3[χbSE DEt300 DEb300; χCSE] * Ea3[χCSE DSEt0 DSEb0; χaSE] *
        C4[χaSE DSEt300 DSEb300; χbS] * Eb4[χbS DSEt240 DSEb240; χCS] * Ea4[χCS DSWt300 DSWb300; χaS] *
        C5[χaS DSWt240 DSWb240; χbSW] * Eb5[χbSW DSWt180 DSWb180; χCSW] * Ea5[χCSW DWt240 DWb240; χaSW] *
        C6[χaSW DWt180 DWb180; χbNW] * Eb6[χbNW DWt120 DWb120; χCNW] * Ea6[χCNW DNWt180 DNWb180; χaNW]
end

# Same network as the `_contract_corners` method for `PFTensorTriangular` (drawing above),
# with every virtual leg D replaced by the pair (Dt, Db) and every site by ket ─ d ─ conj(bra).
function _contract_corners((r, c)::Tuple{Int, Int}, network::InfiniteTriangularNetwork{P}, env::CTMRGEnvTriangular, allocator) where {P <: PEPSSandwichTriangular}
    O = network[_cellsite(network, r, c)...]
    C1 = env.C[1, _cellsite(network, r - 1, c)...]
    C2 = env.C[2, _cellsite(network, r - 1, c + 1)...]
    C3 = env.C[3, _cellsite(network, r, c + 1)...]
    C4 = env.C[4, _cellsite(network, r + 1, c)...]
    C5 = env.C[5, _cellsite(network, r + 1, c - 1)...]
    C6 = env.C[6, _cellsite(network, r, c - 1)...]
    return @tensor opt = true allocator = allocator C1[χNW Dt120 Db120; χN] * C2[χN Dt60 Db60; χNE] * C3[χNE Dt0 Db0; χSE] *
        C4[χSE Dt300 Db300; χS] * C5[χS Dt240 Db240; χSW] * C6[χSW Dt180 Db180; χNW] *
        ket(O)[d; Dt120 Dt60 Dt0 Dt300 Dt240 Dt180] * conj(bra(O)[d; Db120 Db60 Db0 Db300 Db240 Db180])
end
