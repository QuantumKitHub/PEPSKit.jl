using PEPSKit, CUDA, AMDGPU

@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

get(ENV, "BUILDKITE", "false") == "true" || TestSuite.ctmrg_block_krylov(Vector)
CUDA.functional() && TestSuite.ctmrg_block_krylov(CuArray)
AMDGPU.functional() && TestSuite.ctmrg_block_krylov(ROCArray)
