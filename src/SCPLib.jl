module SCPLib

using JuMP
using LinearAlgebra
using DiffResults
using ForwardDiff
using OrdinaryDiffEq
using Printf

abstract type OptimalControlProblem end
abstract type SCPAlgorithm end
abstract type SCPSolution end

abstract type AbstractLinearizationCache end
abstract type TrustRegionAlgorithm <: SCPAlgorithm end

include("utils.jl")
include("dynamics/dynamics.jl")
include("dynamics/stm_utils.jl")
include("dynamics/stt.jl")

include("linearization.jl")
include("continuous_problem.jl")
include("impulsive_problem.jl")
include("mixed_problem.jl")
include("nlconstraints.jl")
include("linear_dynamics.jl")
include("trust_region.jl")

include("algorithms/scvx.jl")
include("algorithms/scvxstar.jl")
include("algorithms/fixedtrw.jl")
include("algorithms/proxlinear.jl")

include("problems/quadcopter.jl")

export dynamics_input, make_u_pool, fill_segment_control!
export get_continuous_augmented_eom
export get_impulsive_augmented_eom
export get_continuous_stt_eom, nonlinearity_index, set_nonlinearity_index!

export ContinuousProblem
export ImpulsiveProblem
export MixedProblem
export get_trajectory, get_trajectory_augmented
export set_linear_dynamics!
export stack_flatten_variables, unpack_flattened_variables

export SCvx, SCvxSolution
export SCvxStar, SCvxStarSolution
export FixedTRWSCP, FixedTRWSCPSolution
export ProxLinear, ProxLinearSolution
export solve_convex_subproblem!, solve!

end # module SCPLib
