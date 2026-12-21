using PEPSKit, CUDA, AMDGPU

@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

is_buildkite = get(ENV, "BUILDKITE", "false") == "true"

# Enzyme throws a `MixedReturnException` on Julia < 1.12 for custom rules returning
# mixed-activity values, such as the `(env, info)` of `leading_boundary`;
# see https://github.com/EnzymeAD/Enzyme.jl/pull/3895
if VERSION >= v"1.12"
    if !is_buildkite
        TestSuite.enzyme_gradients_asymmetric(Vector)
        TestSuite.enzyme_gradients_asymmetric_276(Vector)
    end

    if CUDA.functional()
        TestSuite.enzyme_gradients_asymmetric(CuArray)
        TestSuite.enzyme_gradients_asymmetric_276(CuArray)
    end

    if AMDGPU.functional()
        TestSuite.enzyme_gradients_asymmetric(ROCArray)
        TestSuite.enzyme_gradients_asymmetric_276(ROCArray)
    end
end
