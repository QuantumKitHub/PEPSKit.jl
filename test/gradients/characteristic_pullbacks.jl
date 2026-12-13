using PEPSKit, CUDA, AMDGPU

@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

get(ENV, "BUILDKITE", "false") == "true" || TestSuite.characteristic_pullbacks(Vector)
CUDA.functional() && TestSuite.characteristic_pullbacks(CuArray)
AMDGPU.functional() && TestSuite.characteristic_pullbacks(ROCArray)
