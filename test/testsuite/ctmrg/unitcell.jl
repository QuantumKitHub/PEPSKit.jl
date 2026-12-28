using Test
using TestExtras: @testinferred
using Random
using LinearAlgebra: dot
using PEPSKit, Adapt
using PEPSKit: ctmrg_iteration, compute_bond_gauges, ScramblingEnvGauge, default_allocator, SerialScheduler, fix_spaces
using PEPSKit: apply_bond_gauges
using TensorKit

# settings
stype = ComplexF64
ctm_algs = [
    SequentialCTMRG(; projector_alg = :HalfInfiniteProjector),
    SequentialCTMRG(; projector_alg = :FullInfiniteProjector),
    SimultaneousCTMRG(; projector_alg = :HalfInfiniteProjector),
    SimultaneousCTMRG(; projector_alg = :FullInfiniteProjector),
]
# minimal subset which still covers both CTMRG and both projector algs
ctm_algs_minimal = ctm_algs[[1, 4]]

function test_unitcell(
        AT, ctm_alg, unitcell,
        Pspaces, Nspaces, Espaces, chis_north, chis_east, chis_south, chis_west,
    )
    peps = adapt(AT, InfinitePEPS(randn, stype, Pspaces, Nspaces, Espaces))
    env = CTMRGEnv(randn, stype, peps, chis_north, chis_east, chis_south, chis_west)

    allocator = default_allocator(peps, SerialScheduler())
    # apply one CTMRG iteration with fixeds
    alg = fix_spaces(ctm_alg, env)
    env′, info = ctmrg_iteration(InfiniteSquareNetwork(peps), env, alg, allocator)
    env″, info = ctmrg_iteration(InfiniteSquareNetwork(peps), env′, alg, allocator) # another iteration to fix spaces

    # compute random expecation value to test matching bonds
    random_op = LocalOperator(
        Pspaces,
        [
            (c,) => adapt(
                AT, randn(
                    scalartype(peps),
                    Pspaces[c], Pspaces[c],
                )
            ) for c in CartesianIndices(unitcell)
        ]...,
    )
    @test expectation_value(peps, random_op, env) isa Number
    @test expectation_value(peps, random_op, env′) isa Number

    gauges = @testinferred compute_bond_gauges(env″, env′, ScramblingEnvGauge(), allocator)
    fixed = @testinferred gauge_fix(env″, env′, gauges, allocator)
    @test all(dot.(env′.corners, fixed.corners) .≈ 1)
    @test all(dot.(env′.edges, fixed.edges) .≈ 1)
    @test space.(fixed.corners) == space.(env′.corners)
    @test space.(fixed.edges) == space.(env′.edges)

    doubled_env = CTMRGEnv(repeat(env′.corners, 1, 1, 2), repeat(env′.edges, 1, 1, 2))
    @test_throws ArgumentError gauge_fix(env″, doubled_env, gauges, allocator)
    @test_throws ArgumentError gauge_fix(env″, env′, gauges[:, :, 1:1], allocator)

    if alg isa SimultaneousCTMRG
        U, V = @testinferred apply_bond_gauges(info.U, info.V, gauges, allocator)
        @test space.(U) == space.(info.U)
        @test space.(V) == space.(info.V)
    end
    return nothing
end

function ctmrg_unitcell_random_cartesian_spaces(AT; minimal::Bool = false)
    Random.seed!(91283219347)
    return @testset "Random Cartesian spaces with $ctm_alg ($AT)" for ctm_alg in
        (minimal ? ctm_algs_minimal : ctm_algs)
        unitcell = (3, 4)

        Pspaces = ComplexSpace.(rand(2:3, unitcell...))
        Nspaces = ComplexSpace.(rand(2:4, unitcell...))
        Espaces = ComplexSpace.(rand(2:4, unitcell...))
        chis_north = ComplexSpace.(rand(5:10, unitcell...))
        chis_east = ComplexSpace.(rand(5:10, unitcell...))
        chis_south = ComplexSpace.(rand(5:10, unitcell...))
        chis_west = ComplexSpace.(rand(5:10, unitcell...))

        test_unitcell(
            AT, ctm_alg, unitcell,
            Pspaces, Nspaces, Espaces, chis_north, chis_east, chis_south, chis_west,
        )
    end
end

function ctmrg_unitcell_specific_u1_spaces(AT; minimal::Bool = false)
    Random.seed!(91283219347)
    return @testset "Specific U1 spaces with $ctm_alg ($AT)" for ctm_alg in
        (minimal ? ctm_algs_minimal : ctm_algs)
        unitcell = (2, 2)

        PA = U1Space(-1 => 1, 0 => 1)
        PB = U1Space(0 => 1, 1 => 1)
        Vpeps = U1Space(-1 => 2, 0 => 1, 1 => 2)
        Venv = U1Space(-2 => 2, -1 => 3, 0 => 4, 1 => 3, 2 => 2)

        Pspaces = [PA PB; PB PA]
        Nspaces = [Vpeps Vpeps'; Vpeps' Vpeps]
        chis = [Venv Venv; Venv Venv]

        test_unitcell(AT, ctm_alg, unitcell, Pspaces, Nspaces, Nspaces, chis, chis, chis, chis)

        # 4x4 unit cell with all 32 inequivalent bonds
        #
        #    10     4     7    32
        #     |     |     |     |
        #  3--A--1--B--5--C--8--D--3
        #     |     |     |     |
        #     2     6     9    11
        #     |     |     |     |
        # 14--E-12--F-15--G-17--H-14
        #     |     |     |     |
        #    13    16    18    19
        #     |     |     |     |
        # 22--I-20--J-23--K-25--L-22
        #     |     |     |     |
        #    21    24    26    27
        #     |     |     |     |
        # 29--M-28--N-30--O-31--P-29
        #     |     |     |     |
        #    10     4     7    32

        phys_space = Vect[U1Irrep](1 => 1, -1 => 1)
        corner_space = Vect[U1Irrep](0 => 1, 1 => 1, -1 => 1)
        vspaces = map(i -> Vect[U1Irrep](0 => 1 + i % 4, 1 => i ÷ 4 % 4, -2 => i ÷ 16), 1:32)
        @test length(Set(vspaces)) == 32

        Espaces = [
            vspaces[1] vspaces[5] vspaces[8] vspaces[3]
            vspaces[12] vspaces[15] vspaces[17] vspaces[14]
            vspaces[20] vspaces[23] vspaces[25] vspaces[22]
            vspaces[28] vspaces[30] vspaces[31] vspaces[29]
        ]

        Nspaces = [
            vspaces[10] vspaces[4] vspaces[7] vspaces[32]
            vspaces[2] vspaces[6] vspaces[9] vspaces[11]
            vspaces[13] vspaces[16] vspaces[18] vspaces[19]
            vspaces[21] vspaces[24] vspaces[26] vspaces[27]
        ]
        Pspaces = fill(phys_space, (4, 4))
        chis = fill(corner_space, (4, 4))

        test_unitcell(AT, ctm_alg, unitcell, Pspaces, Nspaces, Nspaces, chis, chis, chis, chis)
    end
end
