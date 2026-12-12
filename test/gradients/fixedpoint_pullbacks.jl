using PEPSKit, CUDA, AMDGPU

@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

get(ENV, "BUILDKITE", "false") == "true" || TestSuite.fixedpoint_pullbacks(Vector)
CUDA.functional() && TestSuite.fixedpoint_pullbacks(CuArray)
AMDGPU.functional() && TestSuite.fixedpoint_pullbacks(ROCArray)
