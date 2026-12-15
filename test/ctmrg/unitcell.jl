using Test
using TensorKit: ℂ
using Zygote: pullback
using PEPSKit, CUDA, AMDGPU

@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

is_buildkite = get(ENV, "BUILDKITE", "false") == "true"

if !is_buildkite
    @testset "CTMRG unit-cell rotations" begin
        V = ℂ^2
        env = CTMRGEnv(V, V, V; unitcell = (2, 3))
        left = @inferred rotl90(env)
        @test left.corners[end, :, :] == rotl90(env.corners[1, :, :])
        @test left.edges[end, :, :] == rotl90(env.edges[1, :, :])

        for e in (env, C4vCTMRGEnv(V, V)), rot in (rotl90, rotr90, rot180)
            rotated, back = pullback(rot, e)
            @test only(@inferred back(rotated)) ≈ e
        end
    end

    TestSuite.ctmrg_unitcell_random_cartesian_spaces(Vector)
    TestSuite.ctmrg_unitcell_specific_u1_spaces(Vector)
end

if CUDA.functional()
    TestSuite.ctmrg_unitcell_random_cartesian_spaces(CuArray; minimal = true)
    TestSuite.ctmrg_unitcell_specific_u1_spaces(CuArray; minimal = true)
end

if AMDGPU.functional()
    TestSuite.ctmrg_unitcell_random_cartesian_spaces(ROCArray; minimal = true)
    TestSuite.ctmrg_unitcell_specific_u1_spaces(ROCArray; minimal = true)
end
