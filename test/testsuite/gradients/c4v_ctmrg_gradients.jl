using Test, Random
using Adapt, TensorKit, PEPSKit
using ..GradientUtils: test_gradients, implicit_gmres, solver_cases

function gradients_c4v(AT; minimal::Bool = false)
    H = adapt(AT, heisenberg_XYZ(InfiniteSquare()))
    sizes = minimal ? ((2, 6),) : ((2, 6), (3, 16))
    return @testset "C4v CTMRG gradients ($AT)" verbose = true begin
        @testset "$projector, D = $D, χ = $χ" for projector in (:C4vEighProjector, :C4vQRProjector), (D, χ) in sizes
            # The smaller fixture covers all solvers. Seed 11 avoids a sign-flipping fixed point at D = 3 (#436).
            Random.seed!(D == 2 ? 42039482052 : 11)
            ψ = symmetrize!(adapt(AT, InfinitePEPS(ℂ^2, ℂ^D)), RotateReflect())
            dir = symmetrize!(adapt(AT, InfinitePEPS(ℂ^2, ℂ^D)), RotateReflect())
            initial = PEPSKit.initialize_random_c4v_env(ψ, ℂ^χ)
            cases = if D == 2 && projector === :C4vEighProjector
                ((FixedPointGradient, :GMRES, :TruncPullback), solver_cases...)
            else
                (implicit_gmres,)
            end
            test_gradients(ψ, dir, initial, H, :C4vCTMRG, projector, cases; naive = D == 2)
        end
    end
end
