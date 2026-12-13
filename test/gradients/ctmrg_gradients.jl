using PEPSKit, CUDA, AMDGPU

@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

"""Run the asymmetric solver comparisons and the independent accuracy regression."""
function test_asymmetric_gradients(AT; minimal = false)
    TestSuite.gradients_asymmetric(AT; minimal)
    return TestSuite.gradients_asymmetric_276(AT)
end

get(ENV, "BUILDKITE", "false") == "true" || test_asymmetric_gradients(Vector)
CUDA.functional() && test_asymmetric_gradients(CuArray; minimal = true)
AMDGPU.functional() && test_asymmetric_gradients(ROCArray; minimal = true)
