using Test
using Random
using TensorKit
using PEPSKit
using Adapt

function timeevol_timestep(AT)
    return @testset "SimpleUpdate timestep ($AT)" begin
        Nr, Nc = 2, 2
        H = adapt(AT, real(heisenberg_XYZ(ComplexF64, Trivial, InfiniteSquare(Nr, Nc); Jx = 1, Jy = 1, Jz = 1)))
        Pspace, Vspace = ℂ^2, ℂ^4
        ψ0 = adapt(AT, InfinitePEPS(rand, Float64, Pspace, Vspace; unitcell = (Nr, Nc)))
        env0 = SUWeight(ψ0)
        alg = SimpleUpdate(; trunc = truncerror(; atol = 1.0e-10) & truncrank(4))
        dt, nstep = 1.0e-2, 50
        # manual timestep
        evolver = TimeEvolver(ψ0, H, dt, nstep, alg, env0)
        allocator = evolver.allocator
        ψ1, env1, info1 = deepcopy(ψ0), deepcopy(env0), nothing
        for iter in 0:(nstep - 1)
            ψ1, env1, info1 = timestep(evolver, ψ1, env1)
        end
        # time_evolve
        ψ2, env2, info2 = time_evolve(ψ0, H, dt, nstep, alg, env0)
        # for-loop syntax
        # Restart the exhausted evolver using the public timestep keywords.
        ψ3, env3, info3 = timestep(evolver, ψ0, env0; iter = 0, t = 0.0)
        saved = (ψ3, env3, info3)
        snapshot = deepcopy(saved)
        @test (ψ3, env3, info3.ϵ) == PEPSKit.su_iter(ψ0, evolver.circuit, evolver.alg, env0)
        for state in evolver
            ψ3, env3, info3 = state
        end
        # results should be *exactly* the same
        @test ψ1 == ψ2 == ψ3
        @test env1 == env2 == env3
        @test info1 == info2 == info3
        @test evolver.allocator === allocator
        @test saved == snapshot # later scratch reuse must not overwrite earlier outputs

        # Convergence checks are independent of progress logging.
        early = TimeEvolver(ψ0, H, dt, nstep, alg, env0)
        @test time_evolve(early, H; tol = Inf, check_interval = 0) == saved
        @test early.state.iter == 1
    end
end

"Check that all neighbourhood-update iteration interfaces agree exactly."
function timeevol_timestep_ntu(AT)
    Nr, Nc = 2, 2
    H = adapt(AT, real(heisenberg_XYZ(ComplexF64, Trivial, InfiniteSquare(Nr, Nc); Jx = 1, Jy = 1, Jz = 1)))
    Pspace, Vspace = ℂ^2, ℂ^4
    ψ0 = adapt(AT, InfinitePEPS(rand, Float64, Pspace, Vspace; unitcell = (Nr, Nc)))
    dt, nstep = 0.1, 20
    trunc = truncerror(; atol = 1.0e-10) & truncrank(4)

    @testset "NeighbourUpdate timestep ($AT)" begin
        alg = NeighbourUpdate(; opt_alg = ALSTruncation(; trunc))
        # manual timestep
        evolver = TimeEvolver(ψ0, H, dt, nstep, alg)
        ψ1, info1 = deepcopy(ψ0), nothing
        for iter in 0:(nstep - 1)
            ψ1, info1 = timestep(evolver, ψ1)
        end
        # time_evolve
        evolver = TimeEvolver(ψ0, H, dt, nstep, alg)
        ψ2, info2 = time_evolve(evolver)
        # for-loop syntax
        ## manually reset internal state of evolver
        evolver.state = PEPSKit.NTUState(0, 0.0, ψ0)
        ψ3, info3 = nothing, nothing, nothing
        for state in evolver
            ψ3, info3 = state
        end
        # results should be *exactly* the same
        @test ψ1 == ψ2 == ψ3
        @test info1 == info2 == info3
    end
    return nothing
end
