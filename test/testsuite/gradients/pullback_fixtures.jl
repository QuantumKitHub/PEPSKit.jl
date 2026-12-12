using Test, Random, LinearAlgebra
using Adapt, TensorKit, PEPSKit

const pullback_tol = 1.0e-10
const ctmrg_tol = 1.0e-10

"""Draw a cotangent with matching tensor spaces and storage."""
randlike(x::AbstractTensorMap) = randn(storagetype(x), space(x))
randlike(x::AbstractArray) = map(randlike, x)

"""Compare cotangents relative to the AD result, checking tuple components separately."""
gradient_error(g, ref) = norm(g - ref) / norm(ref)
gradient_error(g::NTuple{N, Any}, ref::NTuple{N, Any}) where {N} = maximum(map(gradient_error, g, ref))

"""Supply independently seeded states and initial boundaries for the FP and IG pullbacks."""
function pullback_fixtures(check, AT; projectors = (:C4vEighProjector,))
    seed = 20261126
    fermion = Vect[FermionParity](0 => 1, 1 => 1)
    @testset "half-infinite, 2x2, $P" for (P, E, χ) in (
            (ℂ^2, ℂ^3, ℂ^8), (fermion, fermion, Vect[FermionParity](0 => 3, 1 => 3)),
        )
        Random.seed!(seed)
        ψ = adapt(AT, InfinitePEPS(P, P, E; unitcell = (2, 2)))
        alg = SimultaneousCTMRG(; projector_alg = :HalfInfiniteProjector, tol = ctmrg_tol, verbosity = 1)
        Random.seed!(seed)
        check(ψ, CTMRGEnv(ψ, χ), alg, true)
    end

    function c4v_case(ψ, χ, projector, can_converge = true)
        symmetrize!(ψ, RotateReflect())
        alg = C4vCTMRG(; projector_alg = projector, tol = ctmrg_tol, maxiter = 400, verbosity = 1)
        Random.seed!(seed)
        return check(ψ, PEPSKit.initialize_random_c4v_env(ψ, χ), alg, can_converge)
    end
    @testset "C4v, $projector" for projector in projectors
        Random.seed!(seed)
        c4v_case(adapt(AT, InfinitePEPS(ℂ^2, ℂ^2)), ℂ^8, projector)
    end
    # The SU(2) fixture exercises the adjoint away from a fixed point.
    @testset "C4v, real $P" for (P, V, χ, can_converge) in (
            (
                U1Space(1 // 2 => 1, -1 // 2 => 1), U1Space(0 => 1, 1 // 2 => 1, -1 // 2 => 1),
                U1Space(0 => 2, 1 // 2 => 2, -1 // 2 => 2, 1 => 1, -1 => 1), true,
            ),
            (SU2Space(1 // 2 => 1), SU2Space(0 => 1, 1 // 2 => 1), SU2Space(0 => 2, 1 // 2 => 1, 1 => 1), false),
        )
        Random.seed!(seed)
        c4v_case(adapt(AT, InfinitePEPS(randn, Float64, P, V)), χ, :C4vEighProjector, can_converge)
    end
    return nothing
end
