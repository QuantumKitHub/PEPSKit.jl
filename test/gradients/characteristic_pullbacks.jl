using PEPSKit, CUDA, AMDGPU

@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

is_buildkite = get(ENV, "BUILDKITE", "false") == "true"

if !is_buildkite
    TestSuite.characteristic_pullbacks(Vector)
end

if CUDA.functional()
    TestSuite.characteristic_pullbacks(CuArray)
end

if AMDGPU.functional()
    TestSuite.characteristic_pullbacks(ROCArray)
end
