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

    In this file, we still create separately all SPs with TEM functions --> in basic_Benders.jl we improve this decreasing the creating time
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

input_data_path = "input_data/simplified/" # the only data set supported by this master problem for now
base_name = "Basic_Benders_simpl_365days_3scen" # name of the output folder (outputs/<base_name>/<solver>/)
# base_name = "Benders_1day_simpl"

solvers = [:Gurobi] # [:HiGHS, :Gurobi]

include("utils/functions.jl")

hours_per_subproblem = 24 # one subproblem = one day of one scenario
days_to_include = nothing # `nothing` = all days. E.g. 1:5 for a quick debug run (the MP then only sees these days)
#days_to_include = 1:3

max_iterations = 1000 # stop after this number of Benders iterations
# max_iterations = 1
# true = after the SPs are solved in each iteration, write the duals of all their constraints (prices, capacity, storage, ...)
# and of the constraints x == x̂ in outputs/<base_name>/<solver>/duals/, one CSV per constraint type.
# keep it false for long runs.
save_duals_every_iteration = true
relative_gap_tolerance = 1e-4  # stop when (UB - LB) / |UB| <= tolerance
time_limit_seconds = Inf # stop the Benders loop after this elapsed time (checked once per iteration)
theta_lower_bound = 0.0 # valid lower bound for θ_ω: all operational costs in the data are ≥ 0 and flows are ≥ 0


mutable struct BendersSubproblem # each subproblem has this structure, which is iteratively modified
    # unchanged throughout the process
    info::NamedTuple # id, milestone_year, scenario, day, timesteps, probability (from function get_subproblem_infos)
    model::JuMP.Model # the JuMP model built by TEM for this (scenario, day) and resolved at every iteration
    first_stage_vars::Dict{Tuple{String,Int},JuMP.VariableRef} # (asset, milestone_year) => investment variable in the SP
    flow_indices::DataFrame # TEM var_flow table (without solution), to save the flows --> id,from_asset,to_asset,milestone_year,rep_period,capacity_coefficient,conversion_coefficient,storage_coefficient,time_block_start,time_block_end,solution
    flow_vars::Vector{JuMP.VariableRef} # flow variables references, in the order of flow_indices
    constraints::Vector{NamedTuple} # constraints of this SP, to save their duals. One entry per TEM constraint (e.g. balance_consumer), each a NamedTuple: # name = constraint name in the model (Symbol), also used as the name of its CSV file
    # indices = copy of the TEM cons_* table (id, asset, rep_period, time_block_start, ...), one row per constraint
    # refs = JuMP references to the constraints, in the same order as the rows of indices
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
    create_subproblem(raw_data, info, optimizer, optimizer_parameters)

Builds the TEM model of one day of one scenario:
1. copy the raw input tables (the same as the monolithic problem) from `raw_data` (see `create_raw_data_file`),
   keeping only the profile rows of this scenario and day, renumbered as timesteps 1..24;
2. let TEM build the model (one representative period of 24 h with weight 1, one scenario with probability 1);
3. replace the TEM objective by the second-stage (operational) cost only;
4. keep only the JuMP model (and the variables we need) and close the DuckDB database of the SP.
The investment variables stay in the model: they are fixed to x̂ before each solve.

"""
function create_subproblem(raw_data, info, optimizer, optimizer_parameters)
    # local model, first_stage_vars, flow_indices, flow_vars
    build_time = @elapsed begin
        # Each SP needs its own database, because TEM creates its tables in it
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

        # same pre-processing as the monolithic problem
        TC.transform_wide_to_long!(
            connection,
            "profiles_wide",
            "profiles";
            exclude_columns=["scenario", "milestone_year", "timestep"],
        )
        layout = TC.ProfilesTableLayout(; year=:milestone_year, cols_to_groupby=[:milestone_year, :scenario])
        TC.dummy_cluster!(connection; layout=layout)# 1 representative period = the whole day, weight 1
        TEM.populate_with_defaults!(connection)
        DuckDB.query(connection, "UPDATE asset SET use_inter_period_constraints = false") # as in the monolithic problem
        
        # let TEM build the model
        energy_problem = TEM.EnergyProblem(connection; show_log=false)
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

        # second-stage objective = TEM objective minus the first-stage terms
        # (with x fixed these terms are constants, but removing them gives Q_ω(x̂) directly)
        second_stage_objective = JuMP.objective_function(model)
        for name in FIRST_STAGE_OBJECTIVE_TERMS
            if haskey(model, name)
                second_stage_objective -= model[name]
            end
        end
        JuMP.set_objective(model, JuMP.MIN_SENSE, second_stage_objective)

        # map (asset, milestone_year) => investment variable of this SP
        investment_container = energy_problem.variables[:assets_investment].container
        first_stage_vars = Dict{Tuple{String,Int},JuMP.VariableRef}()
        for row in DuckDB.query(connection, "SELECT id, asset, milestone_year FROM var_assets_investment ORDER BY id")
            first_stage_vars[(String(row.asset), Int(row.milestone_year))] = investment_container[row.id]
        end

        # flow variables and their indices (from_asset, to_asset, time blocks, ...), to save the flows at the end
        flow_indices = select!(DataFrame(DuckDB.query(connection, "FROM var_flow ORDER BY id")), Not(:solution))
        flow_vars = energy_problem.variables[:flow].container[flow_indices.id]

        # constraints and their indices (asset, rep_period, time blocks, ...), to save the duals
        # done here because the cons_* tables disappear when the connection is closed below (same idea as for the flows)
        # the same structures are used by TEM in save_solution! to compute the duals
        constraints = NamedTuple[] 
        # energy_problem.constraints is a Dict: key => TulipaConstraint. Each TulipaConstraint has the name of its
        # DuckDB table (table_name), its number of rows (so how many constraints of this type exists for this problem, 0 if not present)
        # and the names of the JuMP constraints attached to it (constraint_names)
        for (_, cons) in energy_problem.constraints # the key is not needed (_)
            cons.num_rows == 0 && continue # constraint type not used by this data (e.g. ramping): nothing to save
            # all the columns of the cons_* table, ordered by id
            indices = DataFrame(DuckDB.query(connection, "FROM $(cons.table_name) ORDER BY id"))
            # TEM creates the constraints with [@constraint(...) for row in indices], so the i-th reference is the row
            # with id i (TEM's save_solution! relies on this too). Stop if a TEM update breaks it, so duals are not mixed up
            @assert indices.id == 1:nrow(indices) "Unexpected ids in $(cons.table_name)"
            "solution" in names(indices) && select!(indices, Not(:solution)) # some tables have an empty solution column: drop it
            # TEM stores each constraint vector in the model with its name (attach_constraint! does model[name] = container),
            # so model[name] gives the references
            for name in cons.constraint_names
                push!(constraints, (; name, indices, refs=model[name])) 
            end
        end

        # everything needed is now in `model`: release the TEM tables of this SP
        DuckDB.DBInterface.close!(connection)
    end

    return BendersSubproblem(
        info, model, first_stage_vars, flow_indices, flow_vars, constraints, build_time, # same order as the fields of the struct
        NaN, Dict{Tuple{String,Int},Float64}(), 0.0, 0.0, 0.0, 0.0, 0,
    )
end

"""
    solve_subproblem!(subproblem, x_hat)

Fixes the investments to x̂, solves the SP with TEM and stores Q_ω(x̂) and its subgradient.
"""
function solve_subproblem!(subproblem::BendersSubproblem, x_hat)
    for (key, var) in subproblem.first_stage_vars
        JuMP.fix(var, x_hat[key]; force=true)  # fixing the first stage vars
    end

    model = subproblem.model
    elapsed_time = @elapsed TEM.solve_model(model) 
    if !JuMP.is_solved_and_feasible(model; dual=true)
        # with the loss-of-load asset (ens) every SP is feasible for any x,
        # so feasibility cuts are not implemented
        error("Subproblem $(subproblem.info) not solved to optimality: $(JuMP.termination_status(model))")
    end

    subproblem.objective_value = JuMP.objective_value(model)
    # dual of the fixing constraint "x == x̂" (a subgradient of Q_ω at x̂)
    for (key, var) in subproblem.first_stage_vars
        subproblem.gradient[key] = JuMP.dual(JuMP.FixRef(var))
    end

    subproblem.last_elapsed_time = elapsed_time
    subproblem.last_solver_time = JuMP.solve_time(model)
    subproblem.total_elapsed_time += elapsed_time
    subproblem.total_solver_time += subproblem.last_solver_time
    subproblem.num_solves += 1
    return subproblem.objective_value
end

"""
    collect_subproblem_duals!(dual_tables, subproblem, iteration)

Adds the duals of the last solve of `subproblem` to `dual_tables` (constraint name => list of DataFrames, one for SP at a certain iter):
one table per TEM constraint (same columns as the TEM cons_* table + dual), and `fix_first_stage`
for the duals of the constraints x == x̂ (the subgradient used in the cut).
"""
function collect_subproblem_duals!(dual_tables, subproblem::BendersSubproblem, iteration) # ! = it modifies dual_tables
    info = subproblem.info
    # columns that identify the iteration and the SP, put at the beginning of every table 
    sp_columns = (:iteration => iteration, :subproblem_id => info.id, :scenario => info.scenario, :day => info.day)

    # 1. Duals of the TEM constraints (balance_consumer = prices, capacity limits, storage, ...)
    for c in subproblem.constraints # one constraint type at a time
        table = copy(c.indices) # copy, so the indices stored in the SP (reused at every iteration) are not modified
        # dual of each constraint from the last solve, the same function used by TEM in save_solution!
        table.dual = JuMP.dual.(c.refs) #c.refs is the reference to the specific constraint
        # inside the SP the hours are 1..24: convert them to the hour of the year, as in var_flow.csv
        # (only for tables with time blocks; inter-period tables would use period_block_start instead)
        if hasproperty(table, :time_block_start)
            table.timestep = table.time_block_start .+ (info.first_timestep - 1)
        end
        insertcols!(table, 1, sp_columns...) # put the SP columns first (pos 1) 
        # get! returns the list of tables of this constraint type, creating an empty one the first time;
        # push! adds the table of this SP to it
        push!(get!(dual_tables, c.name, DataFrame[]), table)
    end

    # 2. Duals of the constraints x == x̂ (subgradient of Q_ω at x̂, the cut coefficients also saved in cuts.csv).
    # They were computed in solve_subproblem! (JuMP.dual(JuMP.FixRef(var))) and stored in subproblem.gradient
    keys_x = sort(collect(keys(subproblem.gradient))) # keys (asset, milestone_year), sorted to always have the same order
    fixing = DataFrame(;
        asset=first.(keys_x), # first element of each key
        milestone_year=last.(keys_x), # second element of each key
        dual=[subproblem.gradient[k] for k in keys_x],
    )
    insertcols!(fixing, 1, sp_columns...)
    push!(get!(dual_tables, :fix_first_stage, DataFrame[]), fixing) # saved as duals/fix_first_stage.csv
    return nothing
end

"""
    write_duals(duals_folder, dual_tables)

Appends the duals of one iteration (all SPs) to duals/<constraint name>.csv, one file per constraint type.
Each file is opened once per iteration, not once per SP.
"""
function write_duals(duals_folder, dual_tables)
    for (name, tables) in dual_tables # name = constraint name, tables = one DataFrame per SP
        file = joinpath(duals_folder, "$name.csv")
        # reduce(vcat, tables) stacks the tables of all SPs into one.
        # append=isfile(file): the first time the file is created with the header, then the rows are added without header
        CSV.write(file, reduce(vcat, tables); append=isfile(file))
    end
    return nothing
end

"""
    subproblem_loss_of_load(subproblem)

Loss of load of the last solve of `subproblem` (flow ens -> e_demand, as in main): the total,
the number of hours with loss of load and those hours (hour of the year, as in var_flow.csv).
"""
function subproblem_loss_of_load(subproblem::BendersSubproblem)
    flows = subproblem.flow_indices
    is_lol = (flows.from_asset .== "ens") .& (flows.to_asset .== "e_demand") # true for the rows of the loss-of-load flow
    values = JuMP.value.(subproblem.flow_vars[is_lol]) # flow_vars is in the same order as the rows of flow_indices
    hours = flows.time_block_start[is_lol] .+ (subproblem.info.first_timestep - 1) # hour of the day -> hour of the year
    lol_hours = hours[values .> 1e-8] # hours with loss of load: same threshold as num_loss_of_load_e_demand in results.csv
    return (; total=sum(values; init=0.0), num_timesteps=length(lol_hours), timesteps=lol_hours)
end


# Master problem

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
    model = JuMP.Model(JuMP.optimizer_with_attributes(optimizer, optimizer_parameters...)) # create empty model

    # First stage, built with the TEM functions (so variables and costs are the same as in TEM)
    # Functions starting with `_` are internal to TEM: check them again if the TEM version changes
    n_not_aggregated = only(DuckDB.query(connection, "SELECT COUNT(*) AS n FROM asset WHERE vintage_method != 'aggregated'")).n
    @assert n_not_aggregated == 0 "Only the aggregated vintage method is supported"

    # Investment variables, with the TEM bounds and integrality: 
    # these are called in structures.jl when creating the model in TEM
    TEM.create_internal_tables!(connection)
    variables = TEM.compute_variables_indices(connection) # creates the tables var_assets_investment, ...
    # in structures.jl then they create the constraints, we would need it if we had investment groups or min/max availability units, but we do not for now so we do not need to call it
    # in the same way we do not need to call prepare_profiles_strucure as we do not have profiles in the Master

    # these are called in create-model.jl together with a lot of other functions to create variables, but we do not need them yet here
    TEM.add_investment_variables!(model, variables)
    TEM.add_decommission_variables!(model, variables) # none for this data, but needed by the next function

    # available units = initial units + investments still within their technical lifetime
    expressions = Dict{Symbol,TEM.TulipaExpression}() # Dict where TEM stores formulas built from variables 
    TEM.create_multi_year_expressions!(connection, model, variables, expressions) # fills the expressions Dict with the available units
    # we do not call add_expressions_to_constraints!, add_storage_expressions! because again it's for operational vars and storage

    # discount factors, annuities and salvage values (TEM table t_objective_assets)
    TEM.prepare_objective_tables!(connection, TEM.get_model_parameters(connection))

    # the two cost terms. TEM also writes their names in the table obj_breakdown, so it must exist. now we take them from add_objective! in objectives/create.jl where there are all the other costs also that are not needed here
    DuckDB.query(connection, "CREATE OR REPLACE TABLE obj_breakdown (name VARCHAR, value FLOAT8)")
    tem_objective = JuMP.AffExpr(0.0)   # TEM adds each term here too, but we use the two named expressions below
    TEM._add_assets_investment_cost!(connection, model, variables, tem_objective)
    TEM._add_assets_fixed_cost_aggregated_vintage_method!(connection, model, expressions, tem_objective) # we are not considering also compact
    investment_cost = model[:assets_investment_cost]
    fixed_cost = model[:assets_fixed_cost_aggregated_vintage_method]

    # (asset, milestone_year) => investment variable
    x = Dict{Tuple{String,Int},JuMP.VariableRef}(
        (String(row.asset), Int(row.milestone_year)) => variables[:assets_investment].container[row.id]
        for row in DuckDB.query(connection, "SELECT id, asset, milestone_year FROM var_assets_investment")
    )

    # one θ per subproblem (multi-cut)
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


function dummy_initialization(master) # every investment at its lower bound (= 0 here)
    return Dict(key => (JuMP.has_lower_bound(var) ? JuMP.lower_bound(var) : 0.0) for (key, var) in master.x)
end


function add_optimality_cut!(master, subproblem::BendersSubproblem, x_hat) # θ_ω ≥ Q_ω(x̂) + Σ_a g_ω,a (x_a - x̂_a)
    constant = subproblem.objective_value
    right_hand_side = JuMP.AffExpr(0.0)
    for (key, g) in subproblem.gradient
        constant -= g * x_hat[key] # g_ω,a (- x̂_a)
        JuMP.add_to_expression!(right_hand_side, g, master.x[key]) # g_ω,a x_a
    end
    JuMP.add_to_expression!(right_hand_side, constant)
    JuMP.@constraint(master.model, master.theta[subproblem.info.id] >= right_hand_side)
    return constant
end

# value of a master expression (e.g. the first-stage cost) at a point x̂, without solving the master
function evaluate_at(master, expression, x_hat)
    values = Dict(master.x[key] => value for (key, value) in x_hat)
    return JuMP.value(var -> values[var], expression)
end
evaluate_first_stage_cost(master, x_hat) = evaluate_at(master, master.first_stage_cost, x_hat)

x_column_name(key) = "x_$(key[1])_$(key[2])" # it generates a string representing the name of a variable


# Benders loop

"""
    run_benders!(master, subproblems; max_iterations, relative_gap_tolerance, time_limit_seconds, duals_folder=nothing)

Iteration k:
1. solve every SP at x̂ᵏ -> Q_ω(x̂ᵏ), g_ω(x̂ᵏ)
   (1b. if `duals_folder` is not `nothing`, write the duals of all the SPs there)
2. UBᵏ = first-stage cost(x̂ᵏ) + Σ p_ω Q_ω(x̂ᵏ), UB = min(UB, UBᵏ)
3. add one cut per SP to the MP (multi-cut)
4. solve the MP -> LB = MP objective, x̂ᵏ⁺¹, it always increases
5. stop if (UB - LB) / |UB| <= tolerance
"""
function run_benders!(master, subproblems; max_iterations, relative_gap_tolerance, time_limit_seconds, duals_folder=nothing)
    keys_x = keys(master.x)
    x_hat = dummy_initialization(master)
    previous_theta = nothing # θ values of the previous MP solution (to measure the cut violation)

    lower_bound = -Inf
    upper_bound = Inf
    gap = Inf
    x_best = copy(x_hat)
    best_iteration = 0
    status = "max_iterations" # if the loop ends without changing it, that was the reason
    iteration = 0

    history = DataFrame() # to save results
    cuts = DataFrame()
    time_master = 0.0
    time_subproblems_elapsed = 0.0
    start_time = time()

    while iteration < max_iterations
        iteration += 1
        iteration_start = time()

        # 1. Subproblems
        time_sp = @elapsed for subproblem in subproblems
            solve_subproblem!(subproblem, x_hat)
        end
        time_subproblems_elapsed += time_sp
        sp_elapsed_times = [sp.last_elapsed_time for sp in subproblems]
        sp_solver_times = [sp.last_solver_time for sp in subproblems]

        # 1a. Loss of load of every SP at x̂ 
        sp_lol = [subproblem_loss_of_load(sp) for sp in subproblems] # one NamedTuple (total, num_timesteps, timesteps) per SP
        # weighted as the operational cost: each day of scenario s by the probability of s
        expected_lol = sum(sp.info.probability * lol.total for (sp, lol) in zip(subproblems, sp_lol))

        # 1b. Duals of the SPs at x̂. Must be done here: the next solve of the SPs overwrites them in the JuMP models
        time_duals = 0.0 # stays 0 if the duals are not saved, so the history column always exists
        if !isnothing(duals_folder) # only if save_duals_every_iteration = true
            time_duals = @elapsed begin
                # constraint name => one DataFrame per SP
                dual_tables = Dict{Symbol,Vector{DataFrame}}()
                for subproblem in subproblems
                    collect_subproblem_duals!(dual_tables, subproblem, iteration)
                end
                # loss of load: one row per SP, written by write_duals as duals/loss_of_load.csv
                # (iteration is a single value: DataFrame repeats it on every row)
                dual_tables[:loss_of_load] = [DataFrame(;
                    iteration=iteration,
                    subproblem_id=[sp.info.id for sp in subproblems],
                    scenario=[sp.info.scenario for sp in subproblems],
                    day=[sp.info.day for sp in subproblems],
                    probability=[sp.info.probability for sp in subproblems],
                    loss_of_load_e_demand=[lol.total for lol in sp_lol],
                    num_timesteps_lol=[lol.num_timesteps for lol in sp_lol],
                    timesteps_lol=[join(lol.timesteps, ";") for lol in sp_lol], # e.g. "13;14;15" (empty if none)
                )]
                write_duals(duals_folder, dual_tables) # append this iteration to the CSV files
            end
        end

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
            for key in keys_x # 
                cut_row["coef_"*x_column_name(key)] = get(subproblem.gradient, key, 0.0)
            end
            push!(cuts, cut_row; cols=:union) # adds the row, creating any columns that don't exist yet
        end

        # 4. Master problem
        time_mp = @elapsed JuMP.optimize!(master.model)
        time_master += time_mp
        if !JuMP.is_solved_and_feasible(master.model)
            error("Master problem not solved to optimality: $(JuMP.termination_status(master.model))")
        end
        lower_bound = JuMP.objective_value(master.model)
        x_next = Dict(key => JuMP.value(var) for (key, var) in master.x) # next first stage vars for the SPs
        previous_theta = Dict(id => JuMP.value(var) for (id, var) in master.theta) # kept for next violation

        # 5. Convergence
        gap = (upper_bound - lower_bound) / max(upper_bound, 1e-10)
        elapsed = time() - start_time

        history_row = Dict{String,Any}(
            "iteration" => iteration,
            "lower_bound" => lower_bound,
            "upper_bound_iteration" => upper_bound_k,
            "upper_bound" => upper_bound,
            "relative_gap" => gap,
            "first_stage_cost_iteration" => first_stage_cost,
            "expected_operational_cost_iteration" => expected_operational_cost,
            "expected_lol_iteration" => expected_lol, # Σ p_ω · loss of load of SP ω at x̂ (MWh)
            "master_first_stage_cost" => JuMP.value(master.first_stage_cost),
            "master_expected_operational_cost" => JuMP.value(master.expected_operational_cost),
            "time_master" => time_mp,
            "master_solver_time" => JuMP.solve_time(master.model),
            "time_subproblems_elapsed" => time_sp,
            "time_subproblems_solver_sum" => sum(sp_solver_times),
            "time_subproblem_mean" => sum(sp_elapsed_times) / length(sp_elapsed_times),
            "time_subproblem_max" => maximum(sp_elapsed_times),
            "time_saving_duals" => time_duals, # included in time_iteration and time_cumulative
            "time_iteration" => time() - iteration_start,
            "time_cumulative" => elapsed,
            "cuts_added" => length(subproblems),
            "master_num_constraints" => JuMP.num_constraints(master.model; count_variable_in_set_constraints=false),
        )
        for key in keys_x
            history_row[x_column_name(key)] = x_hat[key] # point at which the SPs were solved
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
        time_subproblems_elapsed,
        time_loop=time() - start_time,
    )
end


# Main

results_df = DataFrame(;
    base_name=String[],
    solver=Symbol[],
    hours_per_subproblem=Int[],
    n_scenarios=Int[],
    n_subproblems=Int[],
    status=String[], # if it converged
    n_iterations=Int[],
    best_iteration=Int[],
    lower_bound=Float64[],
    upper_bound=Float64[],
    relative_gap=Float64[],
    objective_value=Float64[], # cost at the best point found (re-evaluated at the end)
    assets_investment_cost=Float64[],
    assets_fixed_cost=Float64[], # add the others later if needed
    expected_operational_cost=Float64[],
    time_to_read=Float64[], # base data (for the master)
    time_to_build_subproblems=Float64[], # read + cluster + TEM build of all SPs
    time_to_build_master=Float64[],
    time_benders_loop=Float64[],
    time_master_total=Float64[],
    time_subproblems_total_elapsed=Float64[],
    time_subproblems_total_solver=Float64[],
    time_subproblem_mean=Float64[], # mean elapsed time of one SP solve
    time_subproblem_max=Float64[],
    time_final_evaluation=Float64[], # resolve of the SPs at the best point
    time_to_save=Float64[],
    time_total=Float64[],
    master_num_variables=Int[],
    master_num_constraints=Int[],
    n_cuts_total=Int[],
    subproblem_num_variables=Int[],# of one SP
    subproblem_num_constraints=Int[], # of one SP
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
        raw_data = create_raw_data_file(input_data_path) # CSVs read once, copied by every SP
    end
    subproblem_infos = get_subproblem_infos(base_connection; hours_per_subproblem, days_to_include)
    # subproblem_infos = [merge(first(subproblem_infos), (; probability=1.0))]

    n_scenarios = length(unique(info.scenario for info in subproblem_infos))
    @info "$(length(subproblem_infos)) subproblems ($n_scenarios scenarios x days of $hours_per_subproblem h)"

    for solver in solvers
        solver_start = time()
        optimizer, subproblem_parameters, master_parameters = get_benders_solver(solver)

        # computed here (before building the SPs and not in the save part) because the duals are written during the loop,
        # and so that a problem with the output folder stops the run before the long build of the subproblems
        output_folder = joinpath(@__DIR__, "outputs", base_name, string(solver))
        duals_folder = nothing # nothing = run_benders! does not save the duals
        if save_duals_every_iteration
            duals_folder = joinpath(output_folder, "duals") # outputs/<base_name>/<solver>/duals
            mkpath(duals_folder) # create the folder (and its parents) if needed
            # the files are appended to at every iteration: remove those of a previous run with the same base_name.
            # only the files are removed, not the folder: on OneDrive the folder can be locked by the sync (EACCES)
            for file in readdir(duals_folder; join=true)
                rm(file; force=true)
            end
        end

        # subproblems
        @info "Building the subproblems with TEM ($solver)"
        subproblems = BendersSubproblem[]
        time_to_build_subproblems = @elapsed for (i, info) in enumerate(subproblem_infos)
            push!(subproblems, create_subproblem(raw_data, info, optimizer, subproblem_parameters))
            # garbage collection of the temporary TEM/DuckDB objects of this build,
            # so they do not pile up between builds LOOK AT THIS 
            GC.gc(false)
            (i % 100 == 0 || i == length(subproblem_infos)) && @info "  built $i / $(length(subproblem_infos)) subproblems"
        end

        # master
        @info "Building the master problem ($solver)"
        time_to_build_master = @elapsed master = build_master_problem(
            base_connection,
            subproblem_infos;
            optimizer=optimizer,
            optimizer_parameters=master_parameters,
            theta_lower_bound=theta_lower_bound,
        )
        # check = the investment variables of the SPs and of the MP must be the same
        for subproblem in subproblems
            @assert Set(keys(subproblem.first_stage_vars)) == Set(keys(master.x)) "SP $(subproblem.info.id) and MP have different investment variables"
        end
        master_num_variables = JuMP.num_variables(master.model)

        # Benders
        @info "Running Benders ($solver)"
        result = run_benders!(
            master,
            subproblems;
            max_iterations=max_iterations,
            relative_gap_tolerance=relative_gap_tolerance,
            time_limit_seconds=time_limit_seconds,
            duals_folder=duals_folder, # nothing if save_duals_every_iteration = false
        )
        @info "Benders finished: $(result.status) after $(result.n_iterations) iterations, gap = $(round(100 * result.gap; digits=4)) %"

        # JuMP.write_to_file(master.model, "Benders_1day_simpl_MP.lp")
        # JuMP.write_to_file(only(subproblems).model, "Benders_1day_simpl_SP.lp")

        # Final evaluation at the best point (operation of the best investment plan) which is not necessarily the last one
        @info "Re-solving the subproblems at the best point (iteration $(result.best_iteration))"
        time_final_evaluation = @elapsed for subproblem in subproblems
            solve_subproblem!(subproblem, result.x_best)
        end
        assets_investment_cost = evaluate_at(master, master.investment_cost, result.x_best)
        assets_fixed_cost = evaluate_at(master, master.fixed_cost, result.x_best)
        expected_operational_cost = sum(sp.info.probability * sp.objective_value for sp in subproblems)
        objective_value = assets_investment_cost + assets_fixed_cost + expected_operational_cost

        # save --> I cannot just call TEM functions to save as I closed the connections
        # MODIFY THIS IF YOU HAVE STORAGE AND NEED MORE VARS SAVED AND OBJECTIVE TERMS
        mkpath(output_folder)
        @info "Saving the results in $output_folder"
        time_to_save = @elapsed begin
            # convergence history and all the cuts
            result.history |> CSV.write(joinpath(output_folder, "iterations.csv"))
            result.cuts |> CSV.write(joinpath(output_folder, "cuts.csv"))

            # investments (same columns as TEM var_assets_investment, plus the invested MW)
            sorted_keys = sort(collect(keys(result.x_best)))
            investments = DataFrame(; # builds a table from x_best, whose keys are (asset, year)
                asset=[k[1] for k in sorted_keys],
                milestone_year=[k[2] for k in sorted_keys],
                solution=[result.x_best[k] for k in sorted_keys],
            )
            capacities = DataFrame(DuckDB.query(base_connection, "SELECT asset, capacity FROM asset"))
            investments = leftjoin(investments, capacities; on=:asset)
            investments.invested_capacity = investments.solution .* investments.capacity
            investments |> CSV.write(joinpath(output_folder, "var_assets_investment.csv")) # similar to how it is done in TEM to save

            # objective breakdown (same names as TEM obj_breakdown)
            DataFrame(;
                name=["assets_investment_cost", "assets_fixed_cost_aggregated_vintage_method", "flows_operational_cost"],
                value=[assets_investment_cost, assets_fixed_cost, expected_operational_cost],
            ) |> CSV.write(joinpath(output_folder, "obj_breakdown.csv"))

            # per-subproblem information and flows at the best point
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
                    total_elapsed_time=sp.total_elapsed_time,
                    total_solver_time=sp.total_solver_time,
                    num_variables=JuMP.num_variables(model),
                    num_constraints=JuMP.num_constraints(model; count_variable_in_set_constraints=false),
                ))
                # same columns as TEM var_flow (the SP is solved at the best point, see the final evaluation)
                flow = copy(sp.flow_indices)
                flow.solution = JuMP.value.(sp.flow_vars)
                flow.scenario .= sp.info.scenario
                flow.day .= sp.info.day
                flow.timestep = flow.time_block_start .+ (sp.info.first_timestep - 1) # timestep in the full year
                push!(flows, flow)
            end
            subproblem_rows |> CSV.write(joinpath(output_folder, "subproblems.csv"))
            var_flow = reduce(vcat, flows) # all flows tables into one
            var_flow |> CSV.write(joinpath(output_folder, "var_flow.csv"))
        end

        # loss of load (as in run_monolithic_problem.jl, summed over all scenarios)
        flow_ens = filter(row -> row.from_asset == "ens" && row.to_asset == "e_demand", var_flow)
        n_lol_ens = count(>(1e-8), flow_ens.solution)
        lol_ens = sum(flow_ens.solution)

        sp_num_variables = [JuMP.num_variables(sp.model) for sp in subproblems]
        sp_num_constraints = [JuMP.num_constraints(sp.model; count_variable_in_set_constraints=false) for sp in subproblems]
        sp_elapsed_times_all = [sp.total_elapsed_time / sp.num_solves for sp in subproblems]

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
            time_subproblems_total_elapsed=result.time_subproblems_elapsed,
            time_subproblems_total_solver=sum(result.history.time_subproblems_solver_sum),
            time_subproblem_mean=sum(sp_elapsed_times_all) / length(sp_elapsed_times_all),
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
    rm(raw_data.file; force=true) # remove the temporary raw data file
    @info "Total time: $(round(time() - total_start; digits=2)) s"

    return nothing
end

main()
