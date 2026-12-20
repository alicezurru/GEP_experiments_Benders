function get_solver_parameters(optimizer::Symbol)
    if optimizer == :HiGHS
        return HiGHS.Optimizer,
        Dict(
            "output_flag" => true,
            "solver" => "hipo",
            "parallel" => "on",
            "run_crossover" => "off"
        )
    elseif optimizer == :Gurobi
        return Gurobi.Optimizer, Dict("OutputFlag" => 1)
    else
        return HiGHS.Optimizer, Dict()
    end
end

function get_benders_solver(solver::Symbol)
    if solver == :Gurobi
        env = Gurobi.Env() # one environment shared by all models, better so that it does not check license every time, but if you parallelize later this could not work
        optimizer = () -> Gurobi.Optimizer(env)
        subproblem_parameters = Dict("OutputFlag" => 0)
        master_parameters = Dict("OutputFlag" => 0)
    elseif solver == :HiGHS
        optimizer = HiGHS.Optimizer
        subproblem_parameters = Dict("output_flag" => false, "solver" => "simplex")
        master_parameters = Dict("output_flag" => false)
    else
        error("Solver $solver not supported")
    end
    return optimizer, subproblem_parameters, master_parameters
end

function read_base_data(input_data_path)
    connection = DuckDB.DBInterface.connect(DuckDB.DB)
    TIO.read_csv_folder(connection, input_data_path)
    TC.transform_wide_to_long!(
        connection,
        "profiles_wide",
        "profiles";
        exclude_columns=["scenario", "milestone_year", "timestep"],
    )
    layout = TC.ProfilesTableLayout(; year=:milestone_year, cols_to_groupby=[:milestone_year, :scenario])
    TC.dummy_cluster!(connection; layout=layout)
    TEM.populate_with_defaults!(connection)
    return connection
end

"""
    get_scenario_probabilities(connection)

Same rule as TEM (`_calculate_stochastic_scenario_probabilities`): if a `stochastic_scenario`
table is given, use its probabilities; otherwise each scenario gets probability 1 / n_scenarios.
"""
function get_scenario_probabilities(connection)
    scenarios = [Int(row.scenario) for row in DuckDB.query(connection, "SELECT DISTINCT scenario FROM profiles_wide ORDER BY scenario")]
    has_table = nrow(DataFrame(DuckDB.query(
        connection,
        "SELECT table_name FROM information_schema.tables WHERE table_name = 'stochastic_scenario'",
    ))) > 0 # we check if there is a table 
    if has_table
        given = Dict(Int(row.scenario) => Float64(row.probability) for row in DuckDB.query(connection, "FROM stochastic_scenario"))
        if !isempty(given)
            return Dict(s => given[s] for s in scenarios) # it gives the probabilities for the scenarios that are actually in the profiles 
        end
    end
    return Dict(s => 1.0 / length(scenarios) for s in scenarios) # each scenario gets probability 1 / n_scenarios if not indicated otherwise
end


function get_subproblem_infos(connection; hours_per_subproblem, days_to_include) # Returns one NamedTuple per subproblem: (id, milestone_year, scenario, day, first_timestep, last_timestep, probability)
    probabilities = get_scenario_probabilities(connection)
    rows = DataFrame(DuckDB.query(
        connection,
        "SELECT milestone_year, scenario, MIN(timestep) AS first_timestep, MAX(timestep) AS last_timestep, COUNT(*) AS n
        FROM profiles_wide
        GROUP BY milestone_year, scenario
        ORDER BY milestone_year, scenario",
    )) # one summary row per scenario, such as 2030, 1995, 1, 8760, 8760
    # With more than one milestone year the SPs would also need the operation of the other years:
    # not handled in this basic version.
    @assert length(unique(rows.milestone_year)) == 1 "Only one milestone year is supported for now"

    infos = NamedTuple[] # empty vector of NamedTuples
    id = 0
    for row in eachrow(rows)
        @assert row.first_timestep == 1 && row.n == row.last_timestep "Timesteps of scenario $(row.scenario) are not 1..N"
        @assert row.n % hours_per_subproblem == 0 "The horizon ($(row.n) h) is not a multiple of $hours_per_subproblem h"
        n_days = row.n ÷ hours_per_subproblem
        days = isnothing(days_to_include) ? (1:n_days) : days_to_include # if I do not specify, take them all 
        for day in days
            id += 1
            push!(infos, (;
                id=id,
                milestone_year=Int(row.milestone_year),
                scenario=Int(row.scenario),
                day=day,
                first_timestep=(day - 1) * hours_per_subproblem + 1,
                last_timestep=day * hours_per_subproblem,
                probability=probabilities[Int(row.scenario)],
            )) # all these info for each day
        end
    end
    return infos # returns one NamedTuple per day with its information
end


function create_raw_data_file(input_data_path) # reads the input CSV files ONCE into a temporary DuckDB database file, without any processing. Every subproblem then copies its tables from this file instead of parsing the CSVs again.
    file = tempname() * ".duckdb" # temp name so separate runs never clash
    connection = DuckDB.DBInterface.connect(DuckDB.DB)  # in-memory
    TIO.read_csv_folder(connection, input_data_path)
    tables = [String(row.table_name) for row in DuckDB.query(connection, "SELECT table_name FROM duckdb_tables()")] # list the names of the tables created
    # Write the tables to the file through ATTACH/DETACH: DETACH releases the file
    # (closing a Julia DuckDB connection does not, and Windows would keep the file locked)
    DuckDB.query(connection, "ATTACH '$(replace(file, "'" => "''"))' AS raw_file") # replace(file, "'" => "''") is to be cautious, as SQL uses ' to mark where text starts and ends
    for table in tables
        DuckDB.query(connection, "CREATE TABLE raw_file.$table AS FROM main.$table")
    end
    DuckDB.query(connection, "DETACH raw_file")
    return (; file, tables) # ; to create a Named tuple
end # it was not enough to just close the connection after reading, as it did not release the database object that holds the file, but it is done later at the following garbage collector














function fix_variables_from_solution!(benchmark_model, reduced_model, var_symbol)

    var_to_fix = benchmark_model.variables[var_symbol].container
    val_to_fix = JuMP.value(reduced_model.variables[var_symbol].container)

    for (var, val) in zip(var_to_fix, val_to_fix)
        JuMP.fix(var, val; force=true)
    end
end