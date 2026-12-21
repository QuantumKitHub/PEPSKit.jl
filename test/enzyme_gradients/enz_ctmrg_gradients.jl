using PEPSKit, CUDA, AMDGPU

@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

is_buildkite = get(ENV, "BUILDKITE", "false") == "true"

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
