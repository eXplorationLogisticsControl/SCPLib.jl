"""Run tests"""

using Test

include(joinpath(@__DIR__, "../src/SCPLib.jl"))

# test setting
verbosity = 0
get_plot = false

@testset "Utils" begin
    include("test_utils.jl")
end

@testset "Dynamics" begin
    include("test_dynamics.jl")
end

@testset "SCvxStar" begin
    include("test_scvxstar_subproblem.jl")
    include("test_scvxstar_dynamics_userdefined.jl")
    include("test_scvxstar_custom_linearized_constraints.jl")
    include("test_scvxstar_dynamics_userdefined_oop.jl")
    include("test_scvxstar_dynamics_ad.jl")
    include("test_scvxstar_h_noncvx.jl")
    include("test_scvxstar_inequality_linearization.jl")

    include("test_scvxstar_impulsive_dynamics_only.jl")
    include("test_scvxstar_impulsive_tr_u.jl")
    include("test_scvxstar_impulsive_custom_linearized_constraints.jl")
    include("test_scvxstar_custom_propagate_func.jl")

    include("test_scvxstar_forwardbackward.jl")
    include("test_scvxstar_callback.jl")
    include("test_scvxstar_coverage.jl")
end

@testset "Biased control" begin
    include("test_scvxstar_impulsive_u_bias.jl")
    include("test_scvxstar_continuous_u_bias.jl")
end

@testset "ProxLinear" begin
    include("test_proxlinear_dynamics_only.jl")
    include("test_proxlinear_coverage.jl")
end

@testset "FixedTRW" begin
    include("test_fixedtrw_impulsive_dynamics_only.jl")
    include("test_fixedtrw_coverage.jl")
end

@testset "SCvx" begin
    include("test_scvx_dynamics_ad.jl")
    include("test_scvx_impulsive_tr_u.jl")
    include("test_scvx_coverage.jl")
end

@testset "Impulsive problem" begin
    include("test_impulsive_problem_coverage.jl")
end

@testset "Mixed problem" begin
    include("test_mixed_problem.jl")
end

@testset "Problem sets" begin
    include("test_quadcopter.jl")
end

@testset "Globalization" begin
    include("test_scp_globalization.jl")
end

@testset "Repeated solve" begin
    include("test_repeated_solve.jl")
end

@testset "STM" begin
    include("test_stm_utils.jl")
    include("test_stt.jl")
end

@testset "State-dependent trust region" begin
    include("test_nonlinearity_index.jl")
    include("test_trust_region_state_dependent.jl")
    include("test_scp_state_dependent.jl")
end

@testset "Custom dynamics defects" begin
    include("test_fun_get_trajectory_all_algorithms.jl")
end

@testset "get_trajectory return" begin
    include("test_get_trajectory_return.jl")
end

@testset "Linear dynamics" begin
    include("test_linear_dynamics.jl")
end
