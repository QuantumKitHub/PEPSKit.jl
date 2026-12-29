using PEPSKit, CUDA, AMDGPU

@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

is_buildkite = get(ENV, "BUILDKITE", "false") == "true"

# Enzyme throws a `MixedReturnException` on Julia < 1.12 for custom rules returning
# mixed-activity values, such as the `(env, info)` of `leading_boundary`;
# see https://github.com/EnzymeAD/Enzyme.jl/pull/3895
if VERSION >= v"1.12"
    if !is_buildkite
        TestSuite.enzyme_ctmrg_pepo_runthroughs(Vector)
        TestSuite.enzyme_ctmrg_pepo_fixed_point(Vector)
    end

    if CUDA.functional()
        TestSuite.enzyme_ctmrg_pepo_runthroughs(CuArray)
        TestSuite.enzyme_ctmrg_pepo_fixed_point(CuArray)
    end

    if AMDGPU.functional()
        TestSuite.enzyme_ctmrg_pepo_runthroughs(ROCArray)
        TestSuite.enzyme_ctmrg_pepo_fixed_point(ROCArray)
    end
end
