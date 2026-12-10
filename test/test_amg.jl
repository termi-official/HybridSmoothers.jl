using SparseArrays, SparseMatricesCSR, Random
using KernelAbstractions
using LinearAlgebra: I, norm
import AlgebraicMultigrid as AMG

@testset "AlgebraicMultigrid smoother" begin
    n = 300
    B = sprand(MersenneTwister(1), n, n, 0.05)
    A = B + B' + 20I
    b = rand(MersenneTwister(2), n)
    config = L1GSPrecBuilder(KernelAbstractions.CPU(); chunks = 3)
    function smoothed(A, symmetry)
        x = zeros(n)
        AMG.smooth!(x, AMG.setup_smoother(config, A, symmetry), b)
        return x
    end

    x = smoothed(A, AMG.NoSymmetry())
    @test norm(A * x - b) < 0.5norm(b)
    @test smoothed(A, AMG.HermitianSymmetry()) ≈ x
    @test smoothed(SparseMatrixCSR(A), AMG.NoSymmetry()) ≈ x
    @test smoothed(SparseMatrixCSR(A), AMG.HermitianSymmetry()) ≈ x
end
