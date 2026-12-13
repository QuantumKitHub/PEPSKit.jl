using PEPSKit, CUDA, AMDGPU

@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

get(ENV, "BUILDKITE", "false") == "true" || TestSuite.gradients_c4v(Vector)
CUDA.functional() && TestSuite.gradients_c4v(CuArray; minimal = true)
AMDGPU.functional() && TestSuite.gradients_c4v(ROCArray; minimal = true)
