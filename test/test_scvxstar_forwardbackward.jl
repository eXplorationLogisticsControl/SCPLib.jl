"""Forward-backward shooting test"""

using Clarabel
using ForwardDiff
using JuMP
using LinearAlgebra
using OrdinaryDiffEq
using Random
using Test

if !@isdefined SCPLib
    include(joinpath(@__DIR__, "../src/SCPLib.jl"))
end
if !@isdefined verbosity
    verbosity = 0
end

seed = 1234
Random.seed!(seed)


function make_forwardbackward_scalar_problem(;
    ng::Int = 0,
    g_noncvx = nothing,
    ∇g_noncvx = nothing,
    fun_get_trajectory = nothing,
)
    nx = 1
    nu = 1
    N = 3
    times = LinRange(0.0, 1.0, N)
    x_ref = [0.0 1.0]
    u_ref = zeros(nu, N - 1)

    function eom!(dx, x, pu, t)
        dx[1] = pu.u[1]
        return
    end

    function eom_aug!(dx_aug, x_aug, pu, t)
        dx_aug[1] = pu.u[1]
        dx_aug[2] = 0.0
        dx_aug[3] = 1.0
        return
    end

    prob = SCPLib.ContinuousProblem(
        Clarabel.Optimizer,
        eom!,
        nothing,
        (x, u) -> sum(u),
        times,
        x_ref,
        u_ref;
        eom_aug! = eom_aug!,
        shooting_method = :forwardbackward,
        ng = ng,
        g_noncvx = g_noncvx,
        ∇g_noncvx = ∇g_noncvx,
        fun_get_trajectory = fun_get_trajectory,
    )
    return prob, x_ref, u_ref
end


function test_forwardbackward_penalty_tuning_uses_forwardbackward_trajectory()
    prob, x_ref, u_ref = make_forwardbackward_scalar_problem()
    algo = SCPLib.SCvxStar(1, 3; shooting_method = :forwardbackward, w0 = nothing)

    SCPLib.tune_initial_penalty_weight!(algo, prob, x_ref, u_ref)

    @test algo.w ≈ 10.0
end


function test_forwardbackward_nonconvex_constraints_use_endpoint_state_shape()
    g_noncvx(cache, x, u) = [x[1, 2] + sum(u) - 1.0]
    prob, x_ref, u_ref = make_forwardbackward_scalar_problem(ng = 1, g_noncvx = g_noncvx)

    _, g_ref, h_ref = SCPLib.set_linearized_constraints!(prob, x_ref, u_ref)

    @test g_ref == [0.0]
    @test h_ref === nothing
    @test size(prob.lincache.∇g) == (1, 4)
    @test prob.lincache.∇g == [0.0 1.0 1.0 1.0]
end


function test_forwardbackward_initial_state_jacobian_sign()
    function eom!(dx, x, pu, t)
        dx[1] = x[1] + pu.u[1]
        return
    end

    times = [0.0, 0.5, 1.0]
    x_ref = reshape([1.0, exp(1.0)], 1, 2)
    u_ref = zeros(1, 2)
    prob = SCPLib.ContinuousProblem(
        Clarabel.Optimizer,
        eom!,
        nothing,
        (x, u) -> sum(u),
        times,
        x_ref,
        u_ref;
        shooting_method = :forwardbackward,
    )

    sols, _ = SCPLib.get_trajectory_augmented_forwardbackward(prob, x_ref, u_ref)
    SCPLib.set_continuous_dynamics_cache!(prob.lincache, x_ref, u_ref, sols)

    @test prob.lincache.∇g_dyn[1, 1] ≈ -exp(0.5) atol = 1e-10
    @test prob.lincache.∇g_dyn[1, 2] ≈ exp(-0.5) atol = 1e-10
end


function test_forwardbackward_nonconvex_gradient_accepts_cache_argument()
    saw_forwardbackward_cache = Ref(false)
    g_noncvx(cache, x, u) = [x[1, 2] + sum(u) - 1.0]
    function ∇g_noncvx(cache, x, u)
        saw_forwardbackward_cache[] = cache isa SCPLib.ForwardBackwardCache
        return [0.0 1.0 1.0 1.0]
    end
    prob, x_ref, u_ref = make_forwardbackward_scalar_problem(
        ng = 1,
        g_noncvx = g_noncvx,
        ∇g_noncvx = ∇g_noncvx,
    )

    _, g_ref, h_ref = SCPLib.set_linearized_constraints!(prob, x_ref, u_ref)

    @test saw_forwardbackward_cache[]
    @test g_ref == [0.0]
    @test h_ref === nothing
    @test prob.lincache.∇g == [0.0 1.0 1.0 1.0]
end


function test_forwardbackward_algorithms_use_configured_trajectory()
    algorithms = [
        ("SCvx", () -> SCPLib.SCvx(1, 3; w = 100.0, Δ0 = 5.0)),
        ("ProxLinear", () -> SCPLib.ProxLinear(100.0, 1.0)),
        ("FixedTRW", () -> SCPLib.FixedTRWSCP(1, 3, 5.0, 100.0)),
    ]

    for (name, make_algo) in algorithms
        @testset "$name" begin
            calls = Ref(0)
            function counted_trajectory(prob, x, u)
                calls[] += 1
                return SCPLib.get_trajectory_forwardbackward(prob, x, u)
            end

            prob, x_ref, u_ref = make_forwardbackward_scalar_problem(
                fun_get_trajectory = counted_trajectory,
            )
            set_silent(prob.model)
            @constraint(prob.model, prob.model[:x][1, 1] == 0.0)
            @constraint(prob.model, prob.model[:x][1, end] == 1.0)
            @constraint(prob.model, [k in 1:prob.N-1], prob.model[:u][1, k] <= 10.0)
            @constraint(prob.model, [k in 1:prob.N-1], prob.model[:u][1, k] >= -10.0)

            solution = SCPLib.solve!(
                make_algo(),
                prob,
                copy(x_ref),
                copy(u_ref);
                maxiter = 1,
                verbosity = 0,
                tol_opt = -1.0,
            )

            @test calls[] > 0
            @test size(solution.x) == size(x_ref)
            @test all(isfinite, solution.x)
            @test all(isfinite, solution.u)
        end
    end
end


# -------------------- setup problem -------------------- #
struct ControlParamsForwardBackward
    μ::Float64
end

function test_scvxstar_forwardbackward(;verbosity::Int = 0)
    # define dynamics constants
    μ = 1.215058560962404e-02
    DU = 389703     # km
    TU = 382981     # sec
    MU = 500.0      # kg
    VU = DU/TU      # km/s
    params = ControlParamsForwardBackward(μ)

    function eom!(drv, rv, pu, t)
        (; params, u) = pu
        x, y, z = rv[1:3]
        vx, vy, vz = rv[4:6]
        r1 = sqrt( (x+params.μ)^2 + y^2 + z^2 );
        r2 = sqrt( (x-1+params.μ)^2 + y^2 + z^2 );
        drv[1:3] = rv[4:6]
        # derivatives of velocities
        drv[4] =  2*vy + x - ((1-params.μ)/r1^3)*(params.μ+x) + (params.μ/r2^3)*(1-params.μ-x);
        drv[5] = -2*vx + y - ((1-params.μ)/r1^3)*y - (params.μ/r2^3)*y;
        drv[6] = -((1-params.μ)/r1^3)*z - (params.μ/r2^3)*z;
        # append controls
        drv[4:6] += u[1:3]
        return
    end

    function eom_aug!(dx_aug, x_aug, pu, t)
        (; params, u) = pu
        # state derivatives
        eom!(view(dx_aug, 1:6), x_aug[1:6], pu, t)
        
        # STM derivatives
        r1vec = [x_aug[1] + params.μ, x_aug[2], x_aug[3]]
        r2vec = [x_aug[1] - 1 + params.μ, x_aug[2], x_aug[3]]
        G1 = (1 - params.μ) / norm(r1vec)^5*(3*r1vec*r1vec' - norm(r1vec)^2*I(3))
        G2 = params.μ / norm(r2vec)^5*(3*r2vec*r2vec' - norm(r2vec)^2*I(3))
        Omega = [0 2 0; -2 0 0; 0 0 0]
        A = [zeros(3,3)                  I(3);
            G1 + G2 + diagm([1,1,0])    Omega]
        B = [zeros(3,4); I(3) zeros(3,1)]

        # derivatives of Phi_A, Phi_B
        dx_aug[7:42] = reshape((A * reshape(x_aug[7:42],6,6)), 36)
        dx_aug[nx*(nx+1)+1:nx*(nx+1)+nx*nu] = reshape((A * reshape(x_aug[nx*(nx+1)+1:nx*(nx+1)+nx*nu], (nx,nu)) + B), nx*nu)
    end

    rv0 = [1.0809931218390707E+00,
        0.0000000000000000E+00,
        -2.0235953267405354E-01,
        1.0157158264396639E-14,
        -1.9895001215078018E-01,
        7.2218178975912707E-15]
    period_0 = 2.3538670417546639E+00

    rvf = [1.1648780946517576,
        0.0,
        -1.1145303634437023E-1,
        0.0,
        -2.0191923237095796E-1,
        0.0]
    period_f = 3.3031221822879884

    # -------------------- create problem -------------------- #
    N = 20
    nx = 6
    nu = 4                              # [ux,uy,uz,Γ]
    tf = 2.6 
    times = LinRange(0.0, tf, N)

    thrust = 0.35    # N
    umax = thrust/MU/1e3 / (VU/TU)

    # initial & final LPO
    sol_lpo0 = solve(
        ODEProblem(eom!, rv0, [0.0, period_0], (; params, u=zeros(4))),
        Tsit5(); reltol = 1e-12, abstol = 1e-12
    )
    sol_lpof = solve(
        ODEProblem(eom!, rvf, [0.0, period_f], (; params, u=zeros(4))),
        Tsit5(); reltol = 1e-12, abstol = 1e-12
    )

    # create reference solution
    x_along_lpo0 = sol_lpo0(LinRange(0.0, period_0, N))
    x_along_lpof = sol_lpof(LinRange(0.0, period_f, N))
    x_ref = [rv0 rvf]

    # control initial guess
    u_ref = zeros(nu, N-1)
    u_ref[1:3,:] = randn(3, N-1) * umax * 0.1
    u_ref[4,:] = norm.(eachcol(u_ref[1:3,:]))

    # instantiate problem object    
    prob = SCPLib.ContinuousProblem(
        Clarabel.Optimizer,
        eom!,
        params,
        (x,u) -> sum(u[4,:]),
        times,
        x_ref,
        u_ref;
        eom_aug! = eom_aug!,
        shooting_method = :forwardbackward,
        ode_method = Vern7(),
    )

    # evaluate nonlinear constraints
    sols_ref, g_dynamics_ref = SCPLib.get_trajectory_augmented_forwardbackward(prob, x_ref, u_ref)

    # ------------------------------------------------------------------------------------------------------------------------ #
    # evaluate nonlinear constraints Jacobian analytically
    Φ_A_list, Φ_B_list = SCPLib.set_continuous_dynamics_cache!(prob.lincache, x_ref, u_ref, sols_ref)

    # ------------------------------------------------------------------------------------------------------------------------ #
    # evaluate nonlinear constraints Jacobian via finite difference
    ∇g_dyn_fd = zeros(nx, 2nx + nu*(N-1))
    for i in 1:6
        x0_ptrb_pls = deepcopy(x_ref)
        x0_ptrb_pls[i,1] += 1e-6

        x0_ptrb_min = deepcopy(x_ref)
        x0_ptrb_min[i,1] -= 1e-6
        _, _g_pls = SCPLib.get_trajectory_augmented_forwardbackward(prob, x0_ptrb_pls, u_ref)
        _, _g_min = SCPLib.get_trajectory_augmented_forwardbackward(prob, x0_ptrb_min, u_ref)

        ∇g_dyn_fd[:,i] = (_g_pls - _g_min) / (2e-6)
    end

    for i in 1:6
        x0_ptrb_pls = deepcopy(x_ref)
        x0_ptrb_pls[i,2] += 1e-6

        x0_ptrb_min = deepcopy(x_ref)
        x0_ptrb_min[i,2] -= 1e-6
        _, _g_pls = SCPLib.get_trajectory_augmented_forwardbackward(prob, x0_ptrb_pls, u_ref)
        _, _g_min = SCPLib.get_trajectory_augmented_forwardbackward(prob, x0_ptrb_min, u_ref)

        ∇g_dyn_fd[:,6+i] = (_g_pls - _g_min) / (2e-6)    # backward segment has plus sign
    end

    for i in 1:nu*(N-1)
        u_ptrb_pls = deepcopy(u_ref)
        u_ptrb_pls[i] += 1e-6

        u_ptrb_min = deepcopy(u_ref)
        u_ptrb_min[i] -= 1e-6
        _, _g_pls = SCPLib.get_trajectory_augmented_forwardbackward(prob, x_ref, u_ptrb_pls)
        _, _g_min = SCPLib.get_trajectory_augmented_forwardbackward(prob, x_ref, u_ptrb_min)

        ∇g_dyn_fd[:,2nx+i] = (_g_pls - _g_min) / (2e-6)    # backward segment has plus sign
    end

    # error in gradients
    err = prob.lincache.∇g_dyn - ∇g_dyn_fd
    @test maximum(abs.(err)) < 1e-6


    # ------------------------------------------------------------------------------------------------------------------------ #
    # append convex constraints to the model
    # append boundary conditions
    @constraint(prob.model, constraint_initial_rv, prob.model[:x][:,1] == rv0)
    @constraint(prob.model, constraint_final_rv,   prob.model[:x][:,end] == rvf)

    # append constraints on control magnitude
    @constraint(prob.model, constraint_associate_control[k in 1:N-1],
        [prob.model[:u][4,k], prob.model[:u][1:3,k]...] in SecondOrderCone())
    @constraint(prob.model, constraint_control_magnitude[k in 1:N-1],
        prob.model[:u][4,k] <= umax)

    set_silent(prob.model)

    # solve
    tol_opt = 1e-6
    tol_feas = 1e-6
    # both state nodes are fixed by the boundary conditions, so a trust-region on u is needed
    algo = SCPLib.SCvxStar(nx, N; w0 = 1e2, shooting_method = :forwardbackward, use_trustregion_control = true)

    # solve problem
    u_ref = zeros(nu, N-1)
    solution = SCPLib.solve!(algo, prob, x_ref, u_ref; tol_opt=tol_opt, tol_feas=tol_feas, maxiter = 100, verbosity=verbosity)

    # evaluate nonlinear constraints
    sols_opt, g_dynamics_opt = SCPLib.get_trajectory_augmented_forwardbackward(prob, solution.x, solution.u)
    @test maximum(abs.(g_dynamics_opt)) <= 1e-6
    @test solution.status == :Optimal
    @test solution.info[:J0][end] ≈ 1.58124979586062 atol=1e-8
end


test_forwardbackward_penalty_tuning_uses_forwardbackward_trajectory()
test_forwardbackward_nonconvex_constraints_use_endpoint_state_shape()
test_forwardbackward_initial_state_jacobian_sign()
test_forwardbackward_nonconvex_gradient_accepts_cache_argument()
test_forwardbackward_algorithms_use_configured_trajectory()
test_scvxstar_forwardbackward(verbosity = verbosity)
