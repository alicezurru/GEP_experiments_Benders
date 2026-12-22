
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

function main()
    # optimize for the base case study (0_HourlyBenchmark)
    @info "Running the base case study (0_HourlyBenchmark)"
    base_name = "0_HourlyBenchmark"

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
    time_to_cluster = @elapsed TC.dummy_cluster!(connection_benchmark; layout=layout)

    TEM.populate_with_defaults!(connection_benchmark)
    DuckDB.query(connection_benchmark, "UPDATE asset SET use_inter_period_constraints = false") # because it's hourly

    time_to_read = @elapsed energy_problem_benchmark = TEM.EnergyProblem(connection_benchmark)

    for solver in solvers
        optimizer, parameters = get_solver_parameters(solver)

        @info "Creating the model for the base case study (0_HourlyBenchmark) with $solver"
        time_to_create = @elapsed TEM.create_model!(
            energy_problem_benchmark;
            optimizer=optimizer,
            optimizer_parameters=parameters,
            model_file_name="monolithic.lp",
            enable_names=enable_names,
            direct_model=direct_model,
        )

        output_folder = joinpath(@__DIR__, "outputs", base_name, string(solver))
        mkpath(output_folder)

        @info "Solving the model and saving the solution for the base case study (0_HourlyBenchmark) with $solver"
        time_to_solve = @elapsed TEM.solve_model!(energy_problem_benchmark)
        time_to_save = @elapsed TEM.save_solution!(energy_problem_benchmark)
        TEM.export_solution_to_csv_files(output_folder, energy_problem_benchmark)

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
            rp=1,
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

    results_df |> CSV.write("outputs/results.csv"; writeheader=true)

    return nothing
end

main()