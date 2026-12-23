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














function fix_variables_from_solution!(benchmark_model, reduced_model, var_symbol)

    var_to_fix = benchmark_model.variables[var_symbol].container
    val_to_fix = JuMP.value(reduced_model.variables[var_symbol].container)

    for (var, val) in zip(var_to_fix, val_to_fix)
        JuMP.fix(var, val; force=true)
    end
end