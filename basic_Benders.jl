#=
Basic (multi-cut) Benders decomposition for the 2-stage stochastic problem solved by TulipaEnergyModel (TEM)

    First stage  (Master Problem, MP): investment decisions x (var_assets_investment in TEM)
    Second stage (Subproblems,    SP): hourly operation of the system, one SP per (scenario, day)

    MP:  min   c'x + const + sum_ω p_ω θ_ω
         s.t.  x within the TEM investment bounds
               θ_ω ≥ Q_ω(x̂ᵏ) + g_ω(x̂ᵏ)'(x - x̂ᵏ)      for every SP ω and iteration k   (multi-cut)
               θ_ω ≥ theta_lower_bound

    SP ω: Q_ω(x̂) = min  operational cost of day d of scenario s   with   x fixed to x̂
          g_ω(x̂)  = dual of the "x == x̂" fixing constraint  (subgradient of Q_ω at x̂)

    - SPs are built and solved by TEM (one EnergyProblem per day and scenario).
    - The MP is built in a separate function (`build_master_problem`), so it can be swapped for other problem types.
    - No stabilization (no trust region, level set, in-out, ...). The first point x̂¹ is a dummy initialization.
=#

cd(@__DIR__)
using Pkg: Pkg
Pkg.activate(".")

# Load the required packages
import TulipaEnergyModel as TEM
import TulipaIO as TIO
import TulipaClustering as TC
import DuckDB
import HiGHS
import Gurobi
import CSV
import JuMP
using Revise
using DataFrames

# Settings

input_data_path = "input_data/simplified/"   # the only data set supported by this master problem for now
base_name = "Basic_Benders_MulticutDaily"          # name of the output folder (outputs/<base_name>/<solver>/)

solvers = [:Gurobi] # [:HiGHS, :Gurobi]

include("utils/functions.jl")

hours_per_subproblem = 24 # one subproblem = one day of one scenario
days_to_include = nothing # `nothing` = all days. E.g. 1:5 for a quick debug run (the MP then only sees these days)

max_iterations = 1000 # stop after this number of Benders iterations
relative_gap_tolerance = 1e-4  # stop when (UB - LB) / |UB| <= tolerance
time_limit_seconds = Inf # stop the Benders loop after this wall-clock time (checked once per iteration)
theta_lower_bound = 0.0 # valid lower bound for θ_ω: all operational costs in the data are ≥ 0 and flows are ≥ 0


mutable struct BendersSubproblem # each subproblem has this structure, which is iteratively modified
    # unchanged throughout the process
    info::NamedTuple # id, milestone_year, scenario, day, timesteps, probability (from function get_subproblem_infos)
    model::JuMP.Model # the JuMP model built by TEM for this (scenario, day) and resolved at every iteration
    first_stage_vars::Dict{Tuple{String,Int},JuMP.VariableRef} # (asset, milestone_year) => investment variable in the SP (fixed every iter)
    flow_indices::DataFrame # TEM var_flow table (without solution), to save the flows --> id,from_asset,to_asset,milestone_year,rep_period,capacity_coefficient,conversion_coefficient,storage_coefficient,time_block_start,time_block_end,solution
    flow_vars::Vector{JuMP.VariableRef} # flow variables references, in the order of flow_indices
    build_time::Float64 # time to build this subproblem
    # changed every iteration
    objective_value::Float64 # Q_ω(x̂) of the last solve, used for upper bound and cuts
    gradient::Dict{Tuple{String,Int},Float64} # g_ω(x̂) of the last solve (dual of the fixing constraint)
    last_elapsed_time::Float64 # elapsed time of the last TEM.solve_model call (including solver + passing changes)
    last_solver_time::Float64 # time reported by the solver for the last solve
    total_elapsed_time::Float64 # summed over all the solves
    total_solver_time::Float64
    num_solves::Int # how many times we solved this problem
end

# First-stage objective terms that TEM puts in every model. They are removed from the SP objective,
# because they are accounted for in the master problem.
const FIRST_STAGE_OBJECTIVE_TERMS = [
    :assets_investment_cost,
    :assets_fixed_cost_compact_vintage_method,
    :assets_fixed_cost_aggregated_vintage_method,
    :storage_assets_energy_investment_cost,
    :storage_assets_energy_fixed_cost,
    :flows_investment_cost,
    :flows_fixed_cost,
]

# First-stage variables that TEM can create but that the current master problem does not have.
# If one of them is non-empty for the input data, the master problem must be extended. But right now we do not worry about them.
const UNSUPPORTED_FIRST_STAGE_VARIABLES = [
    :assets_investment_energy,
    :flows_investment,
    :assets_decommission,
    :assets_decommission_energy,
    :flows_decommission,
]

"""
    create_raw_data_file(input_data_path)

Reads the input CSV files ONCE into a temporary DuckDB database file, without any processing.
Every subproblem then copies its tables from this file (`ATTACH`) instead of parsing the CSVs again.
Copying inside DuckDB keeps exactly the column types inferred from the CSVs (also for empty tables).
Returns `(; file, tables)`: the path of the file and the names of its tables.
"""
function create_raw_data_file(input_data_path)
    file = tempname() * ".duckdb"
    connection = DuckDB.DBInterface.connect(DuckDB.DB)  # in-memory
    TIO.read_csv_folder(connection, input_data_path)
    tables = [String(row.table_name) for row in DuckDB.query(connection, "SELECT table_name FROM duckdb_tables()")]
    # Write the tables to the file through ATTACH/DETACH: DETACH releases the file
    # (closing a Julia DuckDB connection does not, and Windows would keep the file locked)
    DuckDB.query(connection, "ATTACH '$(replace(file, "'" => "''"))' AS raw_file")
    for table in tables
        DuckDB.query(connection, "CREATE TABLE raw_file.$table AS FROM main.$table")
    end
    DuckDB.query(connection, "DETACH raw_file")
    return (; file, tables)
end

"""
    create_subproblem(raw_data, info, optimizer, optimizer_parameters)

Builds the TEM model of one day of one scenario:
1. copy the raw input tables (the same as the monolithic problem) from `raw_data` (see `create_raw_data_file`),
   keeping only the profile rows of this scenario and day, renumbered as timesteps 1..24;
2. let TEM build the model (one representative period of 24 h with weight 1, one scenario with probability 1);
3. replace the TEM objective by the second-stage (operational) cost only;
4. keep only the JuMP model (and the variables we need) and close the DuckDB database of the SP.
The investment variables stay in the model: they are fixed to x̂ before each solve.

Why step 4: keeping 1000+ full TEM EnergyProblems alive (DuckDB database + query results) makes
Julia's garbage collector slower and slower, so every new SP takes longer to build
(measured: 1 s -> 7 s per SP after 80 SPs). With only the JuMP model kept, it stays at ~0.9 s.
"""
function create_subproblem(raw_data, info, optimizer, optimizer_parameters)
    local model, first_stage_vars, flow_indices, flow_vars
    build_time = @elapsed begin
        # Each SP needs its own database, because TEM creates its internal tables in it
        connection = DuckDB.DBInterface.connect(DuckDB.DB)
        DuckDB.query(connection, "ATTACH '$(replace(raw_data.file, "'" => "''"))' AS raw (READ_ONLY)")
        for table in raw_data.tables
            if table == "profiles_wide"
                # Only this scenario and day, with the timesteps renumbered from 1
                DuckDB.query(
                    connection,
                    "CREATE TABLE profiles_wide AS
                    SELECT * REPLACE (timestep - $(info.first_timestep - 1) AS timestep)
                    FROM raw.profiles_wide
                    WHERE milestone_year = $(info.milestone_year)
                        AND scenario = $(info.scenario)
                        AND timestep BETWEEN $(info.first_timestep) AND $(info.last_timestep)",
                )
            elseif table == "stochastic_scenario"
                # Not copied: the scenario probability is applied in the master (weight of θ_ω), so inside
                # the SP TEM must see a single scenario with probability 1 (its default when the table is missing)
                continue
            else
                DuckDB.query(connection, "CREATE TABLE $table AS FROM raw.$table")
            end
        end
        DuckDB.query(connection, "DETACH raw")

        # Same pre-processing as the monolithic problem
        TC.transform_wide_to_long!(
            connection,
            "profiles_wide",
            "profiles";
            exclude_columns=["scenario", "milestone_year", "timestep"],
        )
        layout = TC.ProfilesTableLayout(; year=:milestone_year, cols_to_groupby=[:milestone_year, :scenario])
        TC.dummy_cluster!(connection; layout=layout)    # 1 representative period = the whole day, weight 1
        TEM.populate_with_defaults!(connection)
        DuckDB.query(connection, "UPDATE asset SET use_inter_period_constraints = false") # as in the monolithic problem

        # A risk-averse objective (CVaR) couples the scenarios: it cannot be decomposed per day
        lambda = only(DuckDB.query(connection, "SELECT risk_aversion_weight_lambda AS l FROM model_parameters")).l
        @assert lambda == 0 "Risk aversion (lambda > 0) is not supported by this decomposition"

        # Let TEM build the model
        local energy_problem = TEM.EnergyProblem(connection; show_log=false)
        TEM.create_model!(
            energy_problem;
            optimizer=optimizer,
            optimizer_parameters=optimizer_parameters,
            enable_names=false,
            direct_model=false,
            show_log=false,
        )
        model = energy_problem.model

        # Check that the only first-stage variables are the asset investments (the ones in the master)
        for name in UNSUPPORTED_FIRST_STAGE_VARIABLES
            if haskey(energy_problem.variables, name) && !isempty(energy_problem.variables[name].container)
                error("The data creates first-stage variables :$name, which are not in the master problem yet")
            end
        end

        # Second-stage objective = TEM objective minus the first-stage terms
        # (with x fixed these terms are constants, but removing them gives Q_ω(x̂) directly)
        second_stage_objective = JuMP.objective_function(model)
        for name in FIRST_STAGE_OBJECTIVE_TERMS
            if haskey(model, name)
                second_stage_objective -= model[name]
            end
        end
        JuMP.set_objective(model, JuMP.MIN_SENSE, second_stage_objective)

        # Map (asset, milestone_year) => investment variable of this SP
        investment_container = energy_problem.variables[:assets_investment].container
        first_stage_vars = Dict{Tuple{String,Int},JuMP.VariableRef}()
        for row in DuckDB.query(connection, "SELECT id, asset, milestone_year FROM var_assets_investment ORDER BY id")
            first_stage_vars[(String(row.asset), Int(row.milestone_year))] = investment_container[row.id]
        end

        # Flow variables and their indices (from_asset, to_asset, time blocks, ...), to save the flows at the end
        flow_indices = select!(DataFrame(DuckDB.query(connection, "FROM var_flow ORDER BY id")), Not(:solution))
        flow_vars = energy_problem.variables[:flow].container[flow_indices.id]

        # Everything needed is now in `model`: release the TEM tables of this SP
        DuckDB.DBInterface.close!(connection)
    end

    return BendersSubproblem(
        info, model, first_stage_vars, flow_indices, flow_vars, build_time,
        NaN, Dict{Tuple{String,Int},Float64}(), 0.0, 0.0, 0.0, 0.0, 0,
    )
end

"""
    solve_subproblem!(subproblem, x_hat)

Fixes the investments to x̂, solves the SP with TEM and stores Q_ω(x̂) and its subgradient.
"""
function solve_subproblem!(subproblem::BendersSubproblem, x_hat)
    for (key, var) in subproblem.first_stage_vars
        JuMP.fix(var, x_hat[key]; force=true)       # force=true removes the bounds of the investment variable
    end

    model = subproblem.model
    wall_time = @elapsed TEM.solve_model(model)     # TEM's solve function for a JuMP model
    if !JuMP.is_solved_and_feasible(model; dual=true)
        # With the loss-of-load asset (ens) every SP is feasible for any x (complete recourse),
        # so feasibility cuts are not implemented
        error("Subproblem $(subproblem.info) not solved to optimality: $(JuMP.termination_status(model))")
    end

    subproblem.objective_value = JuMP.objective_value(model)
    # Minimization problem: dual of the fixing constraint "x == x̂" = ∂Q_ω/∂x̂ (a subgradient of Q_ω at x̂)
    for (key, var) in subproblem.first_stage_vars
        subproblem.gradient[key] = JuMP.dual(JuMP.FixRef(var))
    end

    subproblem.last_wall_time = wall_time
    subproblem.last_solver_time = JuMP.solve_time(model)
    subproblem.total_wall_time += wall_time
    subproblem.total_solver_time += subproblem.last_solver_time
    subproblem.num_solves += 1
    return subproblem.objective_value
end

# =============================================================================================
# Master problem
# =============================================================================================
# Bounds of the investment variables, same as TEM (`_find_var_lower_bound` / `_find_var_upper_bound`):
# the limits are given in MW and the variables are in units (MW / capacity)
function investment_lower_bound(limit, capacity, integer)
    (capacity == 0 || ismissing(limit)) && return 0.0
    return integer ? ceil(limit / capacity) : limit / capacity
end
function investment_upper_bound(limit, capacity, integer)
    (capacity == 0 || ismissing(limit)) && return Inf
    return integer ? floor(limit / capacity) : limit / capacity
end

"""
    build_master_problem(connection, subproblem_infos; optimizer, optimizer_parameters, theta_lower_bound)

Master problem with only what TEM builds from the tables in input_data/simplified:
- variables  : assets_investment[a, y] for investable, non-consumer assets (TEM `var_assets_investment`),
               with the TEM bounds from investment_min_limit / investment_max_limit;
- objective  : assets_investment_cost
               + assets_fixed_cost_aggregated_vintage_method (it depends on x, so it is first stage)
               + sum_ω p_ω θ_ω (expected operational cost, replaces flows_operational_cost)
- one θ_ω per subproblem (multi-cut), bounded below by `theta_lower_bound`.
Not included (not created by TEM for this data): storage energy investments, flow investments,
decommissioning, investment groups, compact vintage method, multi-year.

Returns a NamedTuple with the JuMP model and the references needed by the Benders loop.
"""
function build_master_problem(
    connection,
    subproblem_infos;
    optimizer,
    optimizer_parameters,
    theta_lower_bound=0.0,
)
    model = JuMP.Model(JuMP.optimizer_with_attributes(optimizer, optimizer_parameters...))

    # --- Model parameters (TEM `get_model_parameters`) -------------------------------------------
    model_parameters = only(DuckDB.query(connection, "SELECT * FROM model_parameters"))
    social_rate = Float64(model_parameters.discount_rate)
    end_of_horizon = Int(only(DuckDB.query(connection, "SELECT MAX(milestone_year) AS y FROM rep_periods_data")).y)
    discount_year = if ismissing(model_parameters.discount_year)
        Int(only(DuckDB.query(connection, "SELECT MIN(milestone_year) AS y FROM rep_periods_data")).y)
    else
        Int(model_parameters.discount_year)
    end

    # --- Investment variables (TEM `var_assets_investment`) --------------------------------------
    investment_data = DataFrame(DuckDB.query(
        connection,
        "SELECT
            asset.asset,
            asset_milestone.milestone_year,
            asset.capacity,
            asset.investment_integer,
            asset.discount_rate,
            asset.economic_lifetime,
            asset.vintage_method,
            asset_commission.investment_cost,
            asset_commission.investment_min_limit,
            asset_commission.investment_max_limit
        FROM asset_milestone
        LEFT JOIN asset ON asset.asset = asset_milestone.asset
        LEFT JOIN asset_commission
            ON asset_commission.asset = asset_milestone.asset
            AND asset_commission.commission_year = asset_milestone.milestone_year
        WHERE asset_milestone.investable = true
            AND asset.type != 'consumer'
        ORDER BY asset.asset, asset_milestone.milestone_year",
    ))
    @assert all(investment_data.vintage_method .== "aggregated") "Only the aggregated vintage method is supported"

    x = Dict{Tuple{String,Int},JuMP.VariableRef}()
    investment_cost = JuMP.AffExpr(0.0)
    for row in eachrow(investment_data)
        key = (String(row.asset), Int(row.milestone_year))
        var = JuMP.@variable(
            model,
            lower_bound = investment_lower_bound(row.investment_min_limit, row.capacity, row.investment_integer),
            integer = row.investment_integer,
            base_name = "assets_investment[$(key[1]),$(key[2])]",
        )
        upper_bound = investment_upper_bound(row.investment_max_limit, row.capacity, row.investment_integer)
        isfinite(upper_bound) && JuMP.set_upper_bound(var, upper_bound)
        x[key] = var

        # Investment cost weight, as in TEM `_investment_discount_sql`:
        # annualized cost over the economic lifetime, minus the salvage value of the years after the end of the horizon
        cost = Float64(row.investment_cost)
        r = Float64(row.discount_rate)
        lifetime = Int(row.economic_lifetime)
        year = key[2]
        investment_year_discount = 1 / (1 + social_rate)^(year - discount_year)
        annualized_cost = r == 0 ? cost / lifetime : r / (1 - 1 / (1 + r)^lifetime) * cost
        salvage_value = if year + lifetime <= end_of_horizon + 1
            0.0
        elseif r == 0
            annualized_cost * (year + lifetime - end_of_horizon - 1)
        else
            -annualized_cost * ((1 / (1 + r))^(year + lifetime - end_of_horizon - 1) - 1) / r
        end
        weight_for_asset_investment_discount = cost == 0 ? 0.0 : investment_year_discount * (1 + r - salvage_value / cost)

        # assets_investment_cost = Σ weight * investment_cost * capacity * x
        JuMP.add_to_expression!(investment_cost, weight_for_asset_investment_discount * cost * row.capacity, var)
    end

    # --- Fixed cost (TEM `assets_fixed_cost_aggregated_vintage_method`) --------------------------
    # weight_for_operation_discounts[a, y] = Σ_{t = y}^{next milestone year - 1} 1 / (1 + social_rate)^(t - discount_year)
    milestone_years = Dict{String,Vector{Int}}()
    for row in DuckDB.query(connection, "SELECT asset, milestone_year FROM asset_milestone ORDER BY asset, milestone_year")
        push!(get!(milestone_years, String(row.asset), Int[]), Int(row.milestone_year))
    end
    function weight_for_operation_discounts(asset, year)
        years = milestone_years[asset]
        position = findfirst(==(year), years)
        next_year = position < length(years) ? years[position+1] : year + 1
        return sum(1 / (1 + social_rate)^(t - discount_year) for t in year:(next_year-1))
    end

    # Available units = initial units + investments still within their technical lifetime
    fixed_cost_data = DataFrame(DuckDB.query(
        connection,
        "SELECT
            asset_both.asset,
            asset_both.milestone_year,
            asset_both.commission_year,
            asset_both.initial_units,
            asset.capacity,
            asset.technical_lifetime,
            asset_commission.fixed_cost
        FROM asset_both
        LEFT JOIN asset ON asset.asset = asset_both.asset
        LEFT JOIN asset_commission
            ON asset_commission.asset = asset_both.asset
            AND asset_commission.commission_year = asset_both.commission_year
        WHERE asset.vintage_method = 'aggregated'
            AND asset.type IN ('producer', 'conversion', 'storage', 'consumer')
        ORDER BY asset_both.asset, asset_both.milestone_year, asset_both.commission_year",
    ))
    fixed_cost = JuMP.AffExpr(0.0)
    for row in eachrow(fixed_cost_data)
        asset = String(row.asset)
        year = Int(row.milestone_year)
        coefficient = weight_for_operation_discounts(asset, year) * row.fixed_cost * row.capacity
        JuMP.add_to_expression!(fixed_cost, coefficient * row.initial_units)        # existing units (constant)
        for ((inv_asset, inv_year), var) in x                                        # invested units still alive
            if inv_asset == asset && inv_year <= year <= inv_year + row.technical_lifetime - 1
                JuMP.add_to_expression!(fixed_cost, coefficient, var)
            end
        end
    end

    # --- Recourse: one θ per subproblem (multi-cut) ----------------------------------------------
    theta = Dict{Int,JuMP.VariableRef}()
    for info in subproblem_infos
        theta[info.id] = JuMP.@variable(
            model,
            lower_bound = theta_lower_bound,
            base_name = "theta[s$(info.scenario),d$(info.day)]",
        )
    end
    # Expected operational cost: each day of scenario s is weighted by the probability of s
    expected_operational_cost = JuMP.AffExpr(0.0)
    for info in subproblem_infos
        JuMP.add_to_expression!(expected_operational_cost, info.probability, theta[info.id])
    end

    first_stage_cost = investment_cost + fixed_cost
    JuMP.@objective(model, Min, first_stage_cost + expected_operational_cost)

    return (;
        model,
        x,
        theta,
        investment_cost,
        fixed_cost,
        first_stage_cost,
        expected_operational_cost,
    )
end

"""
    dummy_initialization(master)

First trial point x̂¹, without solving the master: every investment at its lower bound (= 0 here).
"""
function dummy_initialization(master)
    return Dict(key => (JuMP.has_lower_bound(var) ? JuMP.lower_bound(var) : 0.0) for (key, var) in master.x)
end

"""
    add_optimality_cut!(master, subproblem, x_hat)

θ_ω ≥ Q_ω(x̂) + Σ_a g_ω,a (x_a - x̂_a)
"""
function add_optimality_cut!(master, subproblem::BendersSubproblem, x_hat)
    constant = subproblem.objective_value
    right_hand_side = JuMP.AffExpr(0.0)
    for (key, g) in subproblem.gradient
        constant -= g * x_hat[key]
        JuMP.add_to_expression!(right_hand_side, g, master.x[key])
    end
    JuMP.add_to_expression!(right_hand_side, constant)
    JuMP.@constraint(master.model, master.theta[subproblem.info.id] >= right_hand_side)
    return constant
end

# Value of a master expression (e.g. the first-stage cost) at a point x̂, without solving the master
function evaluate_at(master, expression, x_hat)
    values = Dict(master.x[key] => value for (key, value) in x_hat)
    return JuMP.value(var -> values[var], expression)
end
evaluate_first_stage_cost(master, x_hat) = evaluate_at(master, master.first_stage_cost, x_hat)

x_column_name(key) = "x_$(key[1])_$(key[2])"

# =============================================================================================
# Benders loop
# =============================================================================================
"""
    run_benders!(master, subproblems; max_iterations, relative_gap_tolerance, time_limit_seconds)

Iteration k:
1. solve every SP at x̂ᵏ                       -> Q_ω(x̂ᵏ), g_ω(x̂ᵏ)
2. UBᵏ = first-stage cost(x̂ᵏ) + Σ p_ω Q_ω(x̂ᵏ),  UB = min(UB, UBᵏ)
3. add one cut per SP to the MP (multi-cut)
4. solve the MP                                -> LB = MP objective, x̂ᵏ⁺¹
5. stop if (UB - LB) / |UB| <= tolerance
"""
function run_benders!(master, subproblems; max_iterations, relative_gap_tolerance, time_limit_seconds)
    keys_x = sort(collect(keys(master.x)))
    x_hat = dummy_initialization(master)
    previous_theta = nothing                     # θ values of the previous MP solution (to measure the cut violation)

    lower_bound = -Inf
    upper_bound = Inf
    gap = Inf
    x_best = copy(x_hat)
    best_iteration = 0
    status = "max_iterations"
    iteration = 0

    history = DataFrame()
    cuts = DataFrame()
    time_master = 0.0
    time_subproblems_wall = 0.0
    start_time = time()

    while iteration < max_iterations
        iteration += 1
        iteration_start = time()

        # 1. Subproblems
        time_sp = @elapsed for subproblem in subproblems
            solve_subproblem!(subproblem, x_hat)
        end
        time_subproblems_wall += time_sp
        sp_wall_times = [sp.last_wall_time for sp in subproblems]
        sp_solver_times = [sp.last_solver_time for sp in subproblems]

        # 2. Upper bound
        first_stage_cost = evaluate_first_stage_cost(master, x_hat)
        expected_operational_cost = sum(sp.info.probability * sp.objective_value for sp in subproblems)
        upper_bound_k = first_stage_cost + expected_operational_cost
        if upper_bound_k < upper_bound
            upper_bound = upper_bound_k
            x_best = copy(x_hat)
            best_iteration = iteration
        end

        # 3. Cuts
        for subproblem in subproblems
            constant = add_optimality_cut!(master, subproblem, x_hat)
            theta_previous = isnothing(previous_theta) ? missing : previous_theta[subproblem.info.id]
            cut_row = Dict{String,Any}(
                "iteration" => iteration,
                "subproblem_id" => subproblem.info.id,
                "scenario" => subproblem.info.scenario,
                "day" => subproblem.info.day,
                "Q" => subproblem.objective_value,
                "theta_previous_master" => theta_previous,
                "violation" => ismissing(theta_previous) ? missing : subproblem.objective_value - theta_previous,
                "constant" => constant,
            )
            for key in keys_x
                cut_row["coef_"*x_column_name(key)] = get(subproblem.gradient, key, 0.0)
            end
            push!(cuts, cut_row; cols=:union)
        end

        # 4. Master problem
        time_mp = @elapsed JuMP.optimize!(master.model)
        time_master += time_mp
        if !JuMP.is_solved_and_feasible(master.model)
            error("Master problem not solved to optimality: $(JuMP.termination_status(master.model))")
        end
        lower_bound = JuMP.objective_value(master.model)
        x_next = Dict(key => JuMP.value(var) for (key, var) in master.x)
        previous_theta = Dict(id => JuMP.value(var) for (id, var) in master.theta)

        # 5. Convergence
        gap = (upper_bound - lower_bound) / max(abs(upper_bound), 1e-10)
        elapsed = time() - start_time

        history_row = Dict{String,Any}(
            "iteration" => iteration,
            "lower_bound" => lower_bound,
            "upper_bound_iteration" => upper_bound_k,
            "upper_bound" => upper_bound,
            "relative_gap" => gap,
            "first_stage_cost_iteration" => first_stage_cost,
            "expected_operational_cost_iteration" => expected_operational_cost,
            "master_first_stage_cost" => JuMP.value(master.first_stage_cost),
            "master_expected_operational_cost" => JuMP.value(master.expected_operational_cost),
            "time_master" => time_mp,
            "master_solver_time" => JuMP.solve_time(master.model),
            "time_subproblems_wall" => time_sp,
            "time_subproblems_solver_sum" => sum(sp_solver_times),
            "time_subproblem_mean" => sum(sp_wall_times) / length(sp_wall_times),
            "time_subproblem_max" => maximum(sp_wall_times),
            "time_iteration" => time() - iteration_start,
            "time_cumulative" => elapsed,
            "cuts_added" => length(subproblems),
            "master_num_constraints" => JuMP.num_constraints(master.model; count_variable_in_set_constraints=false),
        )
        for key in keys_x
            history_row[x_column_name(key)] = x_hat[key]         # point at which the SPs were solved
            history_row["next_"*x_column_name(key)] = x_next[key] # master solution
        end
        push!(history, history_row; cols=:union)

        @info "Iteration $iteration: LB = $(round(lower_bound; digits=4)), UB = $(round(upper_bound; digits=4)), " *
              "gap = $(round(100 * gap; digits=4)) %, t_MP = $(round(time_mp; digits=2)) s, t_SPs = $(round(time_sp; digits=2)) s"

        if gap <= relative_gap_tolerance
            status = "converged"
            break
        end
        if elapsed >= time_limit_seconds
            status = "time_limit"
            break
        end
        x_hat = x_next
    end

    # Order the columns: fixed ones first, then x columns
    first_history_columns = ["iteration", "lower_bound", "upper_bound", "upper_bound_iteration", "relative_gap"]
    select!(history, first_history_columns, Not(first_history_columns))
    first_cut_columns = ["iteration", "subproblem_id", "scenario", "day", "Q", "theta_previous_master", "violation", "constant"]
    select!(cuts, first_cut_columns, Not(first_cut_columns))

    return (;
        status,
        n_iterations=iteration,
        lower_bound,
        upper_bound,
        gap,
        x_best,
        best_iteration,
        history,
        cuts,
        time_master,
        time_subproblems_wall,
        time_loop=time() - start_time,
    )
end

# =============================================================================================
# Main
# =============================================================================================
results_df = DataFrame(;
    base_name=String[],
    solver=Symbol[],
    hours_per_subproblem=Int[],
    n_scenarios=Int[],
    n_subproblems=Int[],
    status=String[],
    n_iterations=Int[],
    best_iteration=Int[],
    lower_bound=Float64[],
    upper_bound=Float64[],
    relative_gap=Float64[],
    objective_value=Float64[],             # cost at the best point found (re-evaluated at the end)
    assets_investment_cost=Float64[],
    assets_fixed_cost=Float64[],
    expected_operational_cost=Float64[],
    time_to_read=Float64[],                # base data (for the master)
    time_to_build_subproblems=Float64[],   # read + cluster + TEM build of all SPs
    time_to_build_master=Float64[],
    time_benders_loop=Float64[],
    time_master_total=Float64[],
    time_subproblems_total_wall=Float64[],
    time_subproblems_total_solver=Float64[],
    time_subproblem_mean=Float64[],        # mean wall time of one SP solve
    time_subproblem_max=Float64[],
    time_final_evaluation=Float64[],       # re-solve of the SPs at the best point
    time_to_save=Float64[],
    time_total=Float64[],
    master_num_variables=Int[],
    master_num_constraints=Int[],
    n_cuts_total=Int[],
    subproblem_num_variables=Int[],        # of one SP
    subproblem_num_constraints=Int[],      # of one SP
    subproblems_num_variables_total=Int[],
    subproblems_num_constraints_total=Int[],
    max_iterations=Int[],
    relative_gap_tolerance=Float64[],
    num_loss_of_load_e_demand=Int[],
    loss_of_load_e_demand=Float64[],
)

function main()
    total_start = time()

    @info "Reading the base data for the master problem"
    time_to_read = @elapsed begin
        base_connection = read_base_data(input_data_path)
        raw_data = create_raw_data_file(input_data_path)   # CSVs read once, copied by every SP
    end
    subproblem_infos = get_subproblem_infos(base_connection; hours_per_subproblem, days_to_include)
    n_scenarios = length(unique(info.scenario for info in subproblem_infos))
    @info "$(length(subproblem_infos)) subproblems ($n_scenarios scenarios x days of $hours_per_subproblem h)"

    for solver in solvers
        solver_start = time()
        optimizer, subproblem_parameters, master_parameters = get_benders_solver(solver)

        # --- Subproblems -------------------------------------------------------------------------
        @info "Building the subproblems with TEM ($solver)"
        subproblems = BendersSubproblem[]
        time_to_build_subproblems = @elapsed for (i, info) in enumerate(subproblem_infos)
            push!(subproblems, create_subproblem(raw_data, info, optimizer, subproblem_parameters))
            # Quick (incremental, ~0.02 s) garbage collection of the temporary TEM/DuckDB objects of this build,
            # so they do not pile up between builds (see also step 4 in `create_subproblem`)
            GC.gc(false)
            (i % 100 == 0 || i == length(subproblem_infos)) && @info "  built $i / $(length(subproblem_infos)) subproblems"
        end

        # --- Master ------------------------------------------------------------------------------
        @info "Building the master problem ($solver)"
        time_to_build_master = @elapsed master = build_master_problem(
            base_connection,
            subproblem_infos;
            optimizer=optimizer,
            optimizer_parameters=master_parameters,
            theta_lower_bound=theta_lower_bound,
        )
        # The investment variables of the SPs and of the MP must be the same
        for subproblem in subproblems
            @assert Set(keys(subproblem.first_stage_vars)) == Set(keys(master.x)) "SP $(subproblem.info.id) and MP have different investment variables"
        end
        master_num_variables = JuMP.num_variables(master.model)

        # --- Benders -----------------------------------------------------------------------------
        @info "Running Benders ($solver)"
        result = run_benders!(
            master,
            subproblems;
            max_iterations=max_iterations,
            relative_gap_tolerance=relative_gap_tolerance,
            time_limit_seconds=time_limit_seconds,
        )
        @info "Benders finished: $(result.status) after $(result.n_iterations) iterations, gap = $(round(100 * result.gap; digits=4)) %"

        # --- Final evaluation at the best point (operation of the best investment plan) ------------
        @info "Re-solving the subproblems at the best point (iteration $(result.best_iteration))"
        time_final_evaluation = @elapsed for subproblem in subproblems
            solve_subproblem!(subproblem, result.x_best)
        end
        assets_investment_cost = evaluate_at(master, master.investment_cost, result.x_best)
        assets_fixed_cost = evaluate_at(master, master.fixed_cost, result.x_best)
        expected_operational_cost = sum(sp.info.probability * sp.objective_value for sp in subproblems)
        objective_value = assets_investment_cost + assets_fixed_cost + expected_operational_cost

        # --- Save --------------------------------------------------------------------------------
        output_folder = joinpath(@__DIR__, "outputs", base_name, string(solver))
        mkpath(output_folder)
        @info "Saving the results in $output_folder"
        time_to_save = @elapsed begin
            # Convergence history and all the cuts
            result.history |> CSV.write(joinpath(output_folder, "iterations.csv"))
            result.cuts |> CSV.write(joinpath(output_folder, "cuts.csv"))

            # Investments (same columns as TEM var_assets_investment, plus the invested MW)
            investments = DataFrame(;
                asset=[k[1] for k in sort(collect(keys(result.x_best)))],
                milestone_year=[k[2] for k in sort(collect(keys(result.x_best)))],
                solution=[result.x_best[k] for k in sort(collect(keys(result.x_best)))],
            )
            capacities = DataFrame(DuckDB.query(base_connection, "SELECT asset, capacity FROM asset"))
            investments = leftjoin(investments, capacities; on=:asset)
            investments.invested_capacity = investments.solution .* investments.capacity
            investments |> CSV.write(joinpath(output_folder, "var_assets_investment.csv"))

            # Objective breakdown (same names as TEM obj_breakdown)
            DataFrame(;
                name=["assets_investment_cost", "assets_fixed_cost_aggregated_vintage_method", "flows_operational_cost"],
                value=[assets_investment_cost, assets_fixed_cost, expected_operational_cost],
            ) |> CSV.write(joinpath(output_folder, "obj_breakdown.csv"))

            # Per-subproblem information and flows at the best point
            subproblem_rows = DataFrame()
            flows = DataFrame[]
            for sp in subproblems
                model = sp.model
                push!(subproblem_rows, (;
                    subproblem_id=sp.info.id,
                    milestone_year=sp.info.milestone_year,
                    scenario=sp.info.scenario,
                    day=sp.info.day,
                    probability=sp.info.probability,
                    operational_cost=sp.objective_value,
                    build_time=sp.build_time,
                    num_solves=sp.num_solves,
                    total_wall_time=sp.total_wall_time,
                    total_solver_time=sp.total_solver_time,
                    num_variables=JuMP.num_variables(model),
                    num_constraints=JuMP.num_constraints(model; count_variable_in_set_constraints=false),
                ))
                # Same columns as TEM var_flow (the SP is solved at the best point, see the final evaluation)
                flow = copy(sp.flow_indices)
                flow.solution = JuMP.value.(sp.flow_vars)
                flow.scenario .= sp.info.scenario
                flow.day .= sp.info.day
                flow.timestep = flow.time_block_start .+ (sp.info.first_timestep - 1) # timestep in the full year
                push!(flows, flow)
            end
            subproblem_rows |> CSV.write(joinpath(output_folder, "subproblems.csv"))
            var_flow = reduce(vcat, flows)
            var_flow |> CSV.write(joinpath(output_folder, "var_flow.csv"))
        end

        # Loss of load (as in run_monolithic_problem.jl, summed over all scenarios)
        flow_ens = filter(row -> row.from_asset == "ens" && row.to_asset == "e_demand", var_flow)
        n_lol_ens = count(>(0.0), flow_ens.solution)
        lol_ens = sum(flow_ens.solution)

        sp_num_variables = [JuMP.num_variables(sp.model) for sp in subproblems]
        sp_num_constraints = [JuMP.num_constraints(sp.model; count_variable_in_set_constraints=false) for sp in subproblems]
        sp_wall_times_all = [sp.total_wall_time / sp.num_solves for sp in subproblems]

        push!(results_df, (
            base_name=base_name,
            solver=solver,
            hours_per_subproblem=hours_per_subproblem,
            n_scenarios=n_scenarios,
            n_subproblems=length(subproblems),
            status=result.status,
            n_iterations=result.n_iterations,
            best_iteration=result.best_iteration,
            lower_bound=result.lower_bound,
            upper_bound=result.upper_bound,
            relative_gap=result.gap,
            objective_value=objective_value,
            assets_investment_cost=assets_investment_cost,
            assets_fixed_cost=assets_fixed_cost,
            expected_operational_cost=expected_operational_cost,
            time_to_read=time_to_read,
            time_to_build_subproblems=time_to_build_subproblems,
            time_to_build_master=time_to_build_master,
            time_benders_loop=result.time_loop,
            time_master_total=result.time_master,
            time_subproblems_total_wall=result.time_subproblems_wall,
            time_subproblems_total_solver=sum(result.history.time_subproblems_solver_sum),
            time_subproblem_mean=sum(sp_wall_times_all) / length(sp_wall_times_all),
            time_subproblem_max=maximum(result.history.time_subproblem_max),
            time_final_evaluation=time_final_evaluation,
            time_to_save=time_to_save,
            time_total=time_to_read + (time() - solver_start),
            master_num_variables=master_num_variables,
            master_num_constraints=JuMP.num_constraints(master.model; count_variable_in_set_constraints=false),
            n_cuts_total=nrow(result.cuts),
            subproblem_num_variables=maximum(sp_num_variables),
            subproblem_num_constraints=maximum(sp_num_constraints),
            subproblems_num_variables_total=sum(sp_num_variables),
            subproblems_num_constraints_total=sum(sp_num_constraints),
            max_iterations=max_iterations,
            relative_gap_tolerance=relative_gap_tolerance,
            num_loss_of_load_e_demand=n_lol_ens,
            loss_of_load_e_demand=lol_ens,
        ))
        results_df[end:end, :] |> CSV.write(joinpath(output_folder, "results.csv"); writeheader=true)
    end

    results_df |> CSV.write("outputs/results_benders.csv"; writeheader=true)
    rm(raw_data.file; force=true)                           # remove the temporary raw data file
    @info "Total time: $(round(time() - total_start; digits=2)) s"

    return nothing
end

main()
