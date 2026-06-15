using Enzyme, EnzymeTestUtils
using PEPSKit: dtmap

# Can the rrule of dtmap be made inferable? (if check_inferred=true, tests error at the moment)
@testset "Differentiable tmap" begin
    xs = [randn(3) for _ in 1:4, _ in 1:2]
    test_reverse(dtmap, Duplicated, Const(x -> x .^ 3), (xs, Duplicated))
    test_reverse(dtmap, Duplicated, Const(x -> sum(abs2, x)), (xs, Duplicated))
end
