using HybridSmoothers
using Test

@testset "HybridSmoothers" begin
    include("test_preconditioners.jl")
    include("test_chebyshev.jl")
    include("test_amg.jl")
end
