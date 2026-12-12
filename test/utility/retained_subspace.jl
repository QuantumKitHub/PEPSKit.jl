using PEPSKit, CUDA, AMDGPU

@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

get(ENV, "BUILDKITE", "false") == "true" || TestSuite.utility_retained_subspace(Vector)
# CUSOLVER does not provide QRIteration for eigh.
CUDA.functional() && TestSuite.utility_retained_subspace(CuArray; eigh_alg = :DivideAndConquer)
AMDGPU.functional() && TestSuite.utility_retained_subspace(ROCArray)
