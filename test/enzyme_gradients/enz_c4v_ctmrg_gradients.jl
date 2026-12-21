using PEPSKit, CUDA, AMDGPU

@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

is_buildkite = get(ENV, "BUILDKITE", "false") == "true"

if !is_buildkite
    TestSuite.enzyme_gradients_c4v(Vector)
end

if CUDA.functional()
    TestSuite.enzyme_gradients_c4v(CuArray)
end

if AMDGPU.functional()
    TestSuite.enzyme_gradients_c4v(ROCArray)
end
