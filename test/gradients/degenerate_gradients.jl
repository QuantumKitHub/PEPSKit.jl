using PEPSKit, CUDA, AMDGPU

@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

get(ENV, "BUILDKITE", "false") == "true" || TestSuite.degenerate_gradients(Vector)
CUDA.functional() && TestSuite.degenerate_gradients(CuArray)
AMDGPU.functional() && TestSuite.degenerate_gradients(ROCArray)
