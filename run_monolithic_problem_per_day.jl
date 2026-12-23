
# Monolithic problem (same as run_monolithic_problem.jl), but with every day as its own representative period
# instead of one representative period with the whole year.

#     - each (milestone_year, scenario, day) is one representative period of 24 h with weight 1
#     - assets with use_inter_period_constraints = true are not treated (the script stops with an error), so nothing links the days:
#       storage is cyclic within each day and ramping only acts inside a day, like in the Benders subproblems.
#       The result can then be compared with basic_Benders.jl run on the same days_to_include.
#     - nothing depends on which input tables there are: all profiles (availability, demand, inflows, ...)
#       are split into days in the same way.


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
import Distances
import CSV
import JuMP
import TOML
using Revise
using DataFrames

@info "Including helper functions"
include("utils/functions.jl")


input_data_path = "input_data/simplified/" # "input_data/storage/" or "input_data/simplified/"
base_name = "Monolithic_per_day_simpl_365days_3scen" # name of the output folder (outputs/<base_name>/<solver>/)

hours_per_period = 24 # one representative period = one day
days_to_include = nothing # `nothing` = all days
#days_to_include = 1:3

solvers = [:Gurobi] #[:HiGHS, :Gurobi]

enable_names = true
direct_model = false
results_df = DataFrame(;
    base_name=String[],
    rp=Int[],
    solver=Symbol[],
    time_to_cluster=Float64[],
    time_to_read=Float64[],
    time_to_create=Float64[],
    time_to_solve=Float64[],
    time_to_save=Float64[],
    objective_value=Float64[],
    termination_status=String[],
    num_constraints=Int[],
    num_variables=Int[],
    num_loss_of_load_e_demand=Int[],
    loss_of_load_e_demand=Float64[],
    num_loss_of_load_h2_demand=Int[],
    loss_of_load_h2_demand=Float64[],
    spillage=Float64[],
    water_borrowed=Float64[],
)

"""
    cluster_per_day!(connection; layout, hours_per_period, days_to_include)

Used instead of `TC.dummy_cluster!`. It writes the same 4 tables as the TulipaClustering functions
(profiles_rep_periods, rep_periods_mapping, rep_periods_data, timeframe_data), but with
one representative period per (milestone_year, scenario, day) and weight 1, so no clustering is done.
- only the days in `days_to_include` are kept (`nothing` = all days), in chronological order;
- the days kept are the periods 1, 2, ... of the timeframe;
- each scenario has its own representative periods (as with TC: profiles_rep_periods has no scenario
  column, so two scenarios cannot share a representative period).

Returns the table rep_period => (milestone_year, scenario, period, day), to read the results
(e.g. var_flow.csv has the rep_period, this table says which day of the year it is).
"""
function cluster_per_day!(connection; layout, hours_per_period, days_to_include)
    profiles = DataFrame(DuckDB.query(connection, "FROM profiles")) # long table made by TC.transform_wide_to_long!

    # TC function: timestep 1..8760 -> period (the day) and timestep 1..24 within that day
    TC.split_into_periods!(profiles; period_duration=hours_per_period, layout)
    rename!(profiles, layout.period => :day)

    # keep only the selected days
    all_days = sort(unique(profiles.day))
    days = isnothing(days_to_include) ? all_days : sort(unique(collect(days_to_include)))
    @assert issubset(days, all_days) "days_to_include must be within 1..$(maximum(all_days))"
    filter!(:day => in(Set(days)), profiles) # keeping only the days we want

    # one representative period per (milestone_year, scenario, day), numbered in this order
    rep_periods = sort!(unique(profiles[:, [:milestone_year, :scenario, :day]])) # all combinations of year, scenario, day
    rep_periods.rep_period = 1:nrow(rep_periods) # each row gets a RP
    position_of_day = Dict(day => i for (i, day) in enumerate(days)) # day -> 1, 2, ... among the selected days
    rep_periods.period = [position_of_day[day] for day in rep_periods.day] # if I did not give them ordered

    # the 4 tables, with the same columns as those written by TC
    profiles_rep_periods = select(
        innerjoin(profiles, rep_periods; on=[:milestone_year, :scenario, :day]), # basically I am adding the RP number to each day
        :rep_period, :timestep, :milestone_year, :scenario, :profile_name, :value,
    )
    rep_periods_mapping = select(rep_periods, :milestone_year, :scenario, :period, :rep_period)
    rep_periods_mapping.weight = fill(1.0, nrow(rep_periods_mapping)) # each day counts once
    rep_periods_data = select(rep_periods, :milestone_year, :rep_period)
    rep_periods_data.num_timesteps = fill(hours_per_period, nrow(rep_periods_data))
    rep_periods_data.resolution = fill(1.0, nrow(rep_periods_data))
    timeframe_data = unique(select(rep_periods, :milestone_year, :period))
    timeframe_data.num_timesteps = fill(hours_per_period, nrow(timeframe_data))

    # write them in the database, as TC does (register the DataFrame as a view, copy it into a table)
    for (table_name, df) in (
        "profiles_rep_periods" => profiles_rep_periods,
        "rep_periods_mapping" => rep_periods_mapping,
        "rep_periods_data" => rep_periods_data,
        "timeframe_data" => timeframe_data,
    )
        DuckDB.register_data_frame(connection, df, "t_$table_name")
        DuckDB.query(connection, "CREATE OR REPLACE TABLE $table_name AS FROM t_$table_name")
        DuckDB.query(connection, "DROP VIEW t_$table_name")
    end

    return select(rep_periods, :rep_period, :milestone_year, :scenario, :period, :day)
end

function main()
    @info "Running the monolithic problem with one representative period per day ($base_name)"

    # set up the connection and read the data
    connection_benchmark = DuckDB.DBInterface.connect(DuckDB.DB)
    TIO.read_csv_folder(connection_benchmark, input_data_path)

    # transform the profiles data from wide to long
    TC.transform_wide_to_long!(
        connection_benchmark,
        "profiles_wide",
        "profiles";
        exclude_columns=["scenario", "milestone_year", "timestep"],
    )

    layout = TC.ProfilesTableLayout(; year=:milestone_year, cols_to_groupby=[:milestone_year, :scenario]) # we should distinguish clustering based on scenario and milestone_year
    time_to_cluster = @elapsed rep_periods = cluster_per_day!(
        connection_benchmark;
        layout=layout,
        hours_per_period=hours_per_period,
        days_to_include=days_to_include,
    )

    TEM.populate_with_defaults!(connection_benchmark)
    # assets with inter-period (e.g. seasonal storage) constraints would link the days, which the Benders subproblems cannot do yet
    inter_period_assets = [String(row.asset) for row in DuckDB.query(connection_benchmark, "SELECT asset FROM asset WHERE use_inter_period_constraints")]
    if !isempty(inter_period_assets)
        error("Assets with use_inter_period_constraints = true are not treated: $(join(inter_period_assets, ", "))")
    end

    time_to_read = @elapsed energy_problem_benchmark = TEM.EnergyProblem(connection_benchmark)

    for solver in solvers
        optimizer, parameters = get_solver_parameters(solver)

        output_folder = joinpath(@__DIR__, "outputs", base_name, string(solver))
        mkpath(output_folder)

        @info "Creating the model ($base_name) with $solver"
        time_to_create = @elapsed TEM.create_model!(
            energy_problem_benchmark;
            optimizer=optimizer,
            optimizer_parameters=parameters,
            # model_file_name=joinpath(output_folder, "$base_name.lp"),
            enable_names=enable_names,
            direct_model=direct_model,
        )

        @info "Solving the model and saving the solution ($base_name) with $solver"
        time_to_solve = @elapsed TEM.solve_model!(energy_problem_benchmark)
        time_to_save = @elapsed TEM.save_solution!(energy_problem_benchmark)
        TEM.export_solution_to_csv_files(output_folder, energy_problem_benchmark)
        CSV.write(joinpath(output_folder, "rep_periods_days.csv"), rep_periods) # rep_period -> scenario and day

        var_flow_df = TIO.get_table(connection_benchmark, "var_flow")
        flow_ens = filter(row -> row.from_asset == "ens" && row.to_asset == "e_demand", var_flow_df)
        flow_smr_ccs = filter(row -> row.from_asset == "smr_ccs" && row.to_asset == "h2_demand", var_flow_df)
        water_spilled = filter(row -> row.from_asset == "hydro_reservoir" && row.to_asset == "spillage", var_flow_df)
        water_borrowed = filter(row -> row.from_asset == "water_borrower" && row.to_asset == "hydro_reservoir", var_flow_df)

        # count steps with loss of load
        n_lol_ens = count(row -> row.solution > 1e-8, eachrow(flow_ens))
        lol_ens = sum(flow_ens.solution)
        n_lol_smr_ccs = count(row -> row.solution > 1e-8, eachrow(flow_smr_ccs))
        lol_smr_ccs = sum(flow_smr_ccs.solution)
        amount_water_spilled = sum(water_spilled.solution)
        amount_water_borrowed = sum(water_borrowed.solution)

        new_results_row = (
            base_name=base_name,
            rp=nrow(rep_periods),
            solver=solver,
            time_to_cluster=time_to_cluster,
            time_to_read=time_to_read,
            time_to_create=time_to_create,
            time_to_solve=time_to_solve,
            time_to_save=time_to_save,
            objective_value=energy_problem_benchmark.objective_value,
            termination_status=string(energy_problem_benchmark.termination_status),
            num_constraints=JuMP.num_constraints(
                energy_problem_benchmark.model;
                count_variable_in_set_constraints=false,
            ),
            num_variables=JuMP.num_variables(energy_problem_benchmark.model),
            num_loss_of_load_e_demand=n_lol_ens,
            loss_of_load_e_demand=lol_ens,
            num_loss_of_load_h2_demand=n_lol_smr_ccs,
            loss_of_load_h2_demand=lol_smr_ccs,
            spillage=amount_water_spilled,
            water_borrowed=amount_water_borrowed,
        )
        push!(results_df, new_results_row)

    end

    results_df |> CSV.write("outputs/results_monolithic_per_day.csv"; writeheader=true)

    return nothing
end

main()
