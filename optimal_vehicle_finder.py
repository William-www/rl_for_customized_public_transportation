import ga_test
import pandas as pd
import matplotlib.pyplot as plt
import time
import numpy as np
from pricing_model import calculate_tiered_fare # NEW: Import the tiered pricing model

# --- Profit Function Parameters ---
# F_KM is deprecated in favor of the new tiered model.
# C_KM represents the total operational cost per kilometer for a vehicle (fuel, maintenance, driver salary, etc.)
COST_PER_VEHICLE_KM = 4.0 

# --- Experiment Parameters ---
N_VEHICLES_RANGE = range(130, 251, 10)
NUM_RUNS_PER_N_VEHICLES = 1 # Number of times to run GA for each N_VEHICLES to average results (set to 1 for faster tests)
GA_SEED = 42 # Seed for reproducibility

def run_optimal_vehicle_finder_experiment():
    print("--- Optimal Vehicle Finder Experiment ---")
    print(f"Using tiered pricing model for revenue. Cost per vehicle km: {COST_PER_VEHICLE_KM}")
    print(f"Testing N_VEHICLES from {N_VEHICLES_RANGE.start} to {N_VEHICLES_RANGE.stop-1} in steps of {N_VEHICLES_RANGE.step}")
    print(f"GA Seed: {GA_SEED}")
    print("-" * 40)

    results = []

    # Initialize demand data once
    print("[Experiment] Initializing demand and grid data (this is done only once)...")
    fixed_raw_requests, fixed_grid_graph, fixed_depots, fixed_labels = ga_test.initialize_demand_and_grid(seed=GA_SEED)
    print(f"[Experiment] Initialized with {len(fixed_raw_requests)} requests.")

    for n_vehicles in N_VEHICLES_RANGE:
        print(f"\n> Running experiment for N_VEHICLES = {n_vehicles}...")
        
        for run_idx in range(NUM_RUNS_PER_N_VEHICLES):
            print(f"  Run {run_idx+1}/{NUM_RUNS_PER_N_VEHICLES} for {n_vehicles} vehicles.")
            run_start_time = time.time()

            # Load problem data for the current number of vehicles
            # This ensures that N_VEHICLES in problem_data is set correctly
            # Instead of calling load_problem_data, we now call run_ga_experiment
            # with the pre-initialized demand data.
            best_sol, min_z = ga_test.run_ga_experiment(
                seed=GA_SEED,
                raw_requests=fixed_raw_requests,
                grid_graph=fixed_grid_graph,
                depots=fixed_depots,
                labels=fixed_labels,
                n_vehicles=n_vehicles
            )
            
            # --- MODIFIED: Use the restored analyze_solution_details for profit calc ---
            details, aggregate_metrics = ga_test.analyze_solution_details(best_sol)
            requests = ga_test.problem_data['requests'] # Access the full requests list

            # Debug: Print the first few details to check ideal_distance values
            if details:
                # The structure of details is now a list of dicts, each representing a request
                print(f"  Debug - First request details: {details[0]}")
            
            total_ideal_passenger_distance = sum(d['ideal_distance'] * requests[d['req_idx']]['pax'] for d in details)
            total_actual_vehicle_travel_distance = aggregate_metrics.get('total_actual_vehicle_travel_distance', 0)
            
            # --- NEW: Calculate Average Occupancy ---
            avg_occupancy = total_ideal_passenger_distance / total_actual_vehicle_travel_distance if total_actual_vehicle_travel_distance > 0 else 0
            print(f"  Debug - Average Occupancy: {avg_occupancy:.2f} pax/km")
 
            # --- NEW: Calculate revenue using the tiered pricing model ---
            total_revenue = sum(calculate_tiered_fare(d['ideal_distance']) * requests[d['req_idx']]['pax'] for d in details)
            total_cost = COST_PER_VEHICLE_KM * total_actual_vehicle_travel_distance
            profit = total_revenue - total_cost
            # --- End of new calculation ---

            # Debug: Print the total distances
            print(f"  Debug - Total ideal passenger distance: {total_ideal_passenger_distance}")
            print(f"  Debug - Total actual vehicle distance: {total_actual_vehicle_travel_distance}")
            
            # OLD PROFIT CALCULATION (REMOVED)
            # profit, revenue, cost = calculate_profit(
            #     F_KM, C_KM, total_ideal_passenger_distance, total_actual_vehicle_travel_distance
            # )

            served_count = 0
            # Correctly count served passengers by summing up pax from detailed results
            if details:
                served_passengers = sum(d['pax'] for d in details)
            else:
                served_passengers = 0
            
            total_requests = len(ga_test.problem_data['requests'])


            run_time = time.time() - run_start_time

            results.append({
                'n_vehicles': n_vehicles,
                'run_id': run_idx,
                'ga_cost_Z': min_z,
                'total_served_requests': len(details), # Number of trips
                'total_served_passengers': served_passengers, # Number of passengers
                'total_requests': total_requests,
                'total_ideal_passenger_distance_km': total_ideal_passenger_distance,
                'total_actual_vehicle_travel_distance_km': total_actual_vehicle_travel_distance,
                'avg_occupancy': avg_occupancy, # NEW: Add average occupancy
                'revenue': total_revenue,
                'cost': total_cost,
                'profit': profit,
                'duration_sec': round(run_time, 2)
            })
            print(f"    Finished in {run_time:.2f}s. GA Cost: {min_z:.2f}, Served Trips: {len(details)}/{total_requests}, Profit: {profit:.2f}")

    # Process and save results
    results_df = pd.DataFrame(results)
    output_csv = '1110paper_9.csv'
    results_df.to_csv(output_csv, index=False)
    print(f"\nAll results saved to '{output_csv}'")

    # Plotting the results
    avg_results = results_df.groupby('n_vehicles').agg(
        avg_profit=('profit', 'mean'),
        std_profit=('profit', 'std'),
        avg_cost_Z=('ga_cost_Z', 'mean'),
        avg_revenue=('revenue', 'mean'),
        avg_cost=('cost', 'mean')
    ).reset_index()

    plt.figure(figsize=(10, 6))
    plt.errorbar(avg_results['n_vehicles'], avg_results['avg_profit'], yerr=avg_results['std_profit'], capsize=4, marker='o', linestyle='-', color='blue', label='Average Profit')
    plt.plot(avg_results['n_vehicles'], avg_results['avg_revenue'], marker='x', linestyle='--', color='green', label='Average Revenue')
    plt.plot(avg_results['n_vehicles'], avg_results['avg_cost'], marker='s', linestyle=':', color='red', label='Average Cost')

    plt.title('Profit, Revenue, and Cost vs. Number of Vehicles (Tiered Pricing)')
    plt.xlabel('Number of Vehicles')
    plt.ylabel('Value (Yuan)')
    plt.xticks(N_VEHICLES_RANGE)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig('profit_vs_vehicles.png', dpi=300)
    plt.close()
    print("Profit vs. Number of Vehicles plot saved to 'profit_vs_vehicles.png'")

    # Print best N_VEHICLES based on profit
    if not avg_results.empty:
        best_n_vehicles_row = avg_results.loc[avg_results['avg_profit'].idxmax()]
        print(f"\nOptimal N_VEHICLES (based on average profit): {int(best_n_vehicles_row['n_vehicles'])}")
        print(f"  Max Average Profit: {best_n_vehicles_row['avg_profit']:.2f}")
        print(f"  Corresponding GA Cost Z: {best_n_vehicles_row['avg_cost_Z']:.2f}")

if __name__ == "__main__":
    run_optimal_vehicle_finder_experiment() 