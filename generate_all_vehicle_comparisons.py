"""
Generate GA vs GA+RL comparison graphs for ALL vehicles.
This script loads existing trained model and data, runs evaluation only (no training),
and creates individual comparison images for each vehicle in a dedicated folder.
"""

import torch
from ppo_agent import PPOAgent
from ppo_vpr_env import DvrpEnv
import numpy as np
import pickle
import matplotlib.pyplot as plt
import networkx as nx
from datetime import datetime
import os
from pathlib import Path
import config
from rl_request_generator import generate_rl_requests_and_visualize
from pricing_model import calculate_tiered_fare


def _snap_point_to_closest_node(point, G_nodes):
    """Finds the closest node in a set of graph nodes to a given point."""
    min_dist_sq = float('inf')
    closest_node = None
    point_arr = np.array(point)

    for node in G_nodes:
        dist_sq = np.sum((point_arr - np.array(node))**2)
        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
            closest_node = node
            
    return closest_node


def reconstruct_full_trajectory(stops, path_matrix):
    """Reconstructs a full path from stops using the path matrix."""
    if len(stops) < 2:
        return stops
    
    full_path = [stops[0]]
    for i in range(len(stops) - 1):
        u, v = stops[i], stops[i+1]
        path_segment = path_matrix.get(u, {}).get(v)
        
        if path_segment and len(path_segment) > 1:
            full_path.extend(path_segment[1:])
        else:
            full_path.append(v)
            
    return full_path


def evaluate_trained_agent(ppo_agent, env, dynamic_requests, initial_ga_plan, problem_data):
    """
    Evaluate the trained agent and return detailed results including vehicle assignments.
    """
    print("\n[Evaluation] Running trained agent on dynamic requests...")
    
    state = env.reset(
        dynamic_requests_list=dynamic_requests, 
        initial_ga_plan=initial_ga_plan,
        problem_data=problem_data
    )
    
    done = False
    assigned_requests = []
    rejected_requests = []
    
    while not done:
        # Select best action (no exploration)
        action, _ = ppo_agent.select_action(state, use_exploration=False)
        
        current_req = env.current_request
        state, _, done, info = env.step(action)
        
        if current_req:
            assigned_vehicle_id = info.get('assigned_vehicle', -1)
            
            if assigned_vehicle_id != -1:
                assigned_requests.append({'request': current_req, 'vehicle_id': assigned_vehicle_id})
            else:
                rejected_requests.append(current_req)
    
    total_requests = len(dynamic_requests)
    assigned_count = len(assigned_requests)
    acceptance_rate = (assigned_count / total_requests) * 100 if total_requests > 0 else 0
    
    print(f"   ✓ Evaluation complete: {assigned_count}/{total_requests} requests accepted ({acceptance_rate:.1f}%)")
    
    return {
        "accepted": assigned_requests,
        "rejected": rejected_requests,
        "final_vehicles": env.vehicles,
        "total_requests": total_requests,
        "assigned_count": assigned_count
    }


def generate_single_vehicle_comparison(v_idx, initial_ga_plan, evaluation_results, problem_data, output_file):
    """
    Generate a two-panel comparison for a single vehicle.
    Returns True if successful, False if vehicle has no data to visualize.
    """
    
    G = problem_data["grid_graph"]
    pos = {n: n for n in G.nodes()}
    static_requests = problem_data["requests"]
    
    # Get data for this vehicle
    ga_static_count = len(initial_ga_plan[v_idx])
    
    # Get dynamic requests for this vehicle
    dynamic_reqs_for_vehicle = [res['request'] for res in evaluation_results['accepted'] 
                                if res['vehicle_id'] == v_idx]
    rl_dynamic_count = len(dynamic_reqs_for_vehicle)
    
    # Skip vehicles with no GA route and no RL additions
    if ga_static_count == 0 and rl_dynamic_count == 0:
        return False
    
    total_count = ga_static_count + rl_dynamic_count
    improvement_pct = (rl_dynamic_count / ga_static_count * 100) if ga_static_count > 0 else float('inf')
    
    # Create figure
    fig, (ax_ga, ax_rl) = plt.subplots(1, 2, figsize=(24, 11))
    
    # Determine title based on what changed
    # Simplified title without vehicle number or request counts
    fig.suptitle('Route Comparison', fontsize=28, y=0.98, weight='bold')
    
    def draw_base_map(ax, title):
        """Draw base map with road network (depot removed per user request)."""
        ax.set_title(title, fontsize=20, weight='bold', pad=15)
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="lightgrey", width=0.5, alpha=0.4)
        # Depot display removed per user request
        ax.grid(True, alpha=0.2)
        ax.set_xlabel("X Coordinate", fontsize=14)
        ax.set_ylabel("Y Coordinate", fontsize=14)
        ax.tick_params(axis='both', which='major', labelsize=12)
    
    # =============================================
    # LEFT PANEL: GA ONLY
    # =============================================
    draw_base_map(ax_ga, "Stage 1: GA Static Plan")
    
    static_req_indices = initial_ga_plan[v_idx]
    
    if static_req_indices:
        ga_schedule = problem_data.get('ga_schedules', {}).get(v_idx, [])
        ga_stops = [step[0] for step in ga_schedule]
        
        if ga_stops:
            ga_traj = reconstruct_full_trajectory(ga_stops, problem_data['path_matrix'])
            
            if len(ga_traj) > 1:
                nx.draw_networkx_edges(G, pos, ax=ax_ga, 
                                      edgelist=list(zip(ga_traj[:-1], ga_traj[1:])), 
                                      edge_color='#1f77b4', width=3.5, arrows=True, 
                                      arrowsize=25, node_size=100, alpha=0.8,
                                      label='GA Route')
                
                # Start: Green empty circle
                ax_ga.plot(ga_traj[0][0], ga_traj[0][1], 'o', markersize=22, 
                          markerfacecolor='none', markeredgecolor='green', 
                          markeredgewidth=3.5, label='Start', zorder=10)
                # End: Red filled circle
                ax_ga.plot(ga_traj[-1][0], ga_traj[-1][1], 'o', markersize=22, 
                          color='red', markeredgecolor='darkred', 
                          markeredgewidth=2, label='End', zorder=10)
            
            p_nodes = [static_requests[i]['p_node'] for i in static_req_indices]
            d_nodes = [static_requests[i]['d_node'] for i in static_req_indices]
            
            nx.draw_networkx_nodes(G, pos, ax=ax_ga, nodelist=p_nodes, 
                                  node_color="#1f77b4", node_shape='o', node_size=200, 
                                  label="Pickup", edgecolors='white', linewidths=2)
            nx.draw_networkx_nodes(G, pos, ax=ax_ga, nodelist=d_nodes, 
                                  node_color="#1f77b4", node_shape='s', node_size=200, 
                                  label="Dropoff", edgecolors='white', linewidths=2)
    else:
        # No GA route
        ax_ga.text(0.5, 0.5, 'No GA Route\n(Idle Vehicle)', 
                  transform=ax_ga.transAxes, fontsize=18, 
                  ha='center', va='center', color='gray',
                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Info box removed per user request
    
    ax_ga.legend(loc='upper right', fontsize=13, framealpha=0.9)
    
    # =============================================
    # RIGHT PANEL: GA + RL
    # =============================================
    draw_base_map(ax_rl, "Stage 2: GA+RL Enhanced Plan")
    
    final_vehicle_state = evaluation_results['final_vehicles'][v_idx]
    final_stops = final_vehicle_state['route']
    
    if len(final_stops) > 1:
        # Create lookup maps
        static_p_map = {req['p_node']: req for req in static_requests}
        static_d_map = {req['d_node']: req for req in static_requests}
        
        dynamic_p_map = {req['p_node']: req for req in dynamic_reqs_for_vehicle}
        dynamic_d_map = {req['d_node']: req for req in dynamic_reqs_for_vehicle}
        
        # Find nodes on route
        static_p_on_route = [stop for stop in final_stops if stop in static_p_map]
        static_d_on_route = [stop for stop in final_stops if stop in static_d_map]
        dynamic_p_on_route = [stop for stop in final_stops if stop in dynamic_p_map]
        dynamic_d_on_route = [stop for stop in final_stops if stop in dynamic_d_map]
        
        # Draw route
        final_traj = reconstruct_full_trajectory(final_stops, problem_data['path_matrix'])
        if len(final_traj) > 1:
            route_color = '#ff7f0e' if rl_dynamic_count > 0 else '#1f77b4'
            nx.draw_networkx_edges(G, pos, ax=ax_rl, 
                                  edgelist=list(zip(final_traj[:-1], final_traj[1:])), 
                                  edge_color=route_color, width=3.5, arrows=True, 
                                  arrowsize=25, node_size=100, alpha=0.8,
                                  label='Enhanced Route' if rl_dynamic_count > 0 else 'Route')
            
            # Start: Green empty circle
            ax_rl.plot(final_traj[0][0], final_traj[0][1], 'o', markersize=22, 
                      markerfacecolor='none', markeredgecolor='green', 
                      markeredgewidth=3.5, label='Start', zorder=10)
            # End: Red filled circle
            ax_rl.plot(final_traj[-1][0], final_traj[-1][1], 'o', markersize=22, 
                      color='red', markeredgecolor='darkred', 
                      markeredgewidth=2, label='End', zorder=10)
        
        # Draw nodes
        if static_p_on_route:
            nx.draw_networkx_nodes(G, pos, ax=ax_rl, nodelist=static_p_on_route, 
                                  node_color="#1f77b4", node_shape='o', node_size=180, 
                                  alpha=0.4, label="Static Pickup (GA)",
                                  edgecolors='grey', linewidths=1.5)
        if static_d_on_route:
            nx.draw_networkx_nodes(G, pos, ax=ax_rl, nodelist=static_d_on_route, 
                                  node_color="#1f77b4", node_shape='s', node_size=180, 
                                  alpha=0.4, label="Static Dropoff (GA)",
                                  edgecolors='grey', linewidths=1.5)
        
        if dynamic_p_on_route:
            nx.draw_networkx_nodes(G, pos, ax=ax_rl, nodelist=dynamic_p_on_route, 
                                  node_color="#2ca02c", node_shape='o', node_size=220, 
                                  label="Dynamic Pickup (RL)",
                                  edgecolors='white', linewidths=2.5)
        if dynamic_d_on_route:
            nx.draw_networkx_nodes(G, pos, ax=ax_rl, nodelist=dynamic_d_on_route, 
                                  node_color="#d62728", node_shape='s', node_size=220, 
                                  label="Dynamic Dropoff (RL)",
                                  edgecolors='white', linewidths=2.5)
    else:
        # No route
        ax_rl.text(0.5, 0.5, 'No Route', 
                  transform=ax_rl.transAxes, fontsize=18, 
                  ha='center', va='center', color='gray',
                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Info box removed per user request
    
    ax_rl.legend(loc='upper right', fontsize=13, framealpha=0.9)
    
    # Save
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    plt.close()
    
    return True


def generate_all_vehicle_comparisons(
    ga_plan_file="ga_plan.pkl",
    model_file="PPO_DVRP_latest.pth",
    output_dir="vehicle_comparisons"
):
    """
    Main function to generate comparison graphs for all vehicles.
    """
    
    print("\n" + "="*70)
    print("  GENERATING GA vs GA+RL COMPARISONS FOR ALL VEHICLES")
    print("="*70)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    print(f"\n[Setup] Output directory: {output_path.absolute()}")
    
    # --- 1. Load GA Plan ---
    print("\n[1/5] Loading GA plan...")
    try:
        with open(ga_plan_file, 'rb') as f:
            ga_data = pickle.load(f)
    except FileNotFoundError:
        print(f"   ✗ Error: {ga_plan_file} not found. Please run ga_test.py first.")
        return
    
    initial_ga_plan = ga_data['ga_plan']
    problem_data = ga_data['problem_data']
    n_vehicles = len(initial_ga_plan)
    
    print(f"   ✓ Loaded GA plan with {n_vehicles} vehicles")
    
    # --- 2. Generate Dynamic Requests ---
    print("\n[2/5] Generating dynamic requests...")
    grid_graph = problem_data['grid_graph']
    graph_nodes = list(grid_graph.nodes())
    
    dynamic_requests = generate_rl_requests_and_visualize(
        peak_rate=config.RL_REQUEST_PEAK_RATE,
        seed=config.RL_SEED,
        visualize=False,
        output_csv_filename=None,
        output_image_filename=None
    )
    
    # Snap and price requests
    for req in dynamic_requests:
        snapped_pickup = _snap_point_to_closest_node(req['pickup_coords'], graph_nodes)
        snapped_dropoff = _snap_point_to_closest_node(req['dropoff_coords'], graph_nodes)
        
        req['p_node'] = snapped_pickup
        req['d_node'] = snapped_dropoff
        req['pax'] = req.get('pax', 1)
        
        if snapped_pickup and snapped_dropoff and \
           snapped_pickup in problem_data['distance_matrix'] and \
           snapped_dropoff in problem_data['distance_matrix'][snapped_pickup]:
            distance_km = problem_data['distance_matrix'][snapped_pickup][snapped_dropoff]
            req['price'] = calculate_tiered_fare(distance_km)
        else:
            req['price'] = 0
    
    print(f"   ✓ Generated {len(dynamic_requests)} dynamic requests")
    
    # --- 3. Load Trained Model and Run Evaluation ---
    print("\n[3/5] Loading trained model and running evaluation...")
    
    env = DvrpEnv(
        num_vehicles=n_vehicles,
        capacity=config.VEHICLE_CAPACITY,  # Must match training environment (40)
        graph=grid_graph,
        max_route_duration_hours=config.MAX_VEHICLE_ROUTE_DURATION_HOURS,
        op_cost_per_km=config.op_cost_per_km,
        # Reward parameters must match training
        w_service_reward=config.W_SERVICE_REWARD,
        w_acceptance_bonus=config.W_ACCEPTANCE_BONUS,
        w_rejection_penalty=config.W_REJECTION_PENALTY
    )
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    ppo = PPOAgent(state_dim, action_dim, config.LR, config.GAMMA, config.K_EPOCHS, config.EPS_CLIP)
    
    # Try to load the trained model
    try:
        ppo.policy.load_state_dict(torch.load(model_file))
        ppo.policy_old.load_state_dict(torch.load(model_file))
        print(f"   ✓ Loaded trained model from {model_file}")
    except FileNotFoundError:
        print(f"   ⚠ Warning: {model_file} not found. Using untrained model.")
        print("      Results will show GA routes only without RL enhancements.")
    
    # Run evaluation
    evaluation_results = evaluate_trained_agent(ppo, env, dynamic_requests, initial_ga_plan, problem_data)
    
    # --- 4. Generate Comparison Graphs ---
    print(f"\n[4/5] Generating comparison graphs for {n_vehicles} vehicles...")
    
    generated_count = 0
    skipped_count = 0
    
    # Track statistics
    vehicles_with_ga_only = []
    vehicles_with_rl_additions = []
    vehicles_idle = []
    
    for v_idx in range(n_vehicles):
        output_file = output_path / f"vehicle_{v_idx:03d}_comparison.png"
        
        success = generate_single_vehicle_comparison(
            v_idx, initial_ga_plan, evaluation_results, problem_data, output_file
        )
        
        if success:
            generated_count += 1
            
            # Categorize vehicle
            ga_count = len(initial_ga_plan[v_idx])
            rl_count = len([r for r in evaluation_results['accepted'] if r['vehicle_id'] == v_idx])
            
            if ga_count > 0 and rl_count > 0:
                vehicles_with_rl_additions.append(v_idx)
            elif ga_count > 0:
                vehicles_with_ga_only.append(v_idx)
            elif rl_count > 0:
                # Idle vehicle activated by RL
                pass
            
            if (v_idx + 1) % 20 == 0:
                print(f"   Progress: {v_idx + 1}/{n_vehicles} vehicles processed...")
        else:
            skipped_count += 1
    
    print(f"   ✓ Generated {generated_count} comparison images")
    print(f"   ✓ Skipped {skipped_count} idle vehicles with no routes")
    
    # --- 5. Generate Summary Report ---
    print(f"\n[5/5] Generating summary report...")
    
    summary_file = output_path / "summary_report.txt"
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("  VEHICLE COMPARISON SUMMARY REPORT\n")
        f.write("="*70 + "\n\n")
        f.write(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write(f"Total Vehicles: {n_vehicles}\n")
        f.write(f"Vehicles with Comparisons Generated: {generated_count}\n")
        f.write(f"Idle Vehicles (No Routes): {skipped_count}\n\n")
        
        f.write(f"RL Enhancement Statistics:\n")
        f.write(f"  - Vehicles with GA+RL enhancements: {len(vehicles_with_rl_additions)}\n")
        f.write(f"  - Vehicles with GA only: {len(vehicles_with_ga_only)}\n\n")
        
        if vehicles_with_rl_additions:
            # Calculate balance scores
            vehicle_scores = []
            for v_id in vehicles_with_rl_additions:
                ga_cnt = len(initial_ga_plan[v_id])
                rl_cnt = len([r for r in evaluation_results['accepted'] if r['vehicle_id'] == v_id])
                
                if ga_cnt >= 3 and rl_cnt >= 2:
                    rl_ratio = rl_cnt / ga_cnt
                    total_reqs = ga_cnt + rl_cnt
                    
                    if 0.15 <= rl_ratio <= 0.6:
                        ratio_score = 1.0 - abs(rl_ratio - 0.35) / 0.35
                        size_bonus = min(total_reqs / 20.0, 1.0)
                        balance_score = ratio_score * 0.7 + size_bonus * 0.3
                    else:
                        balance_score = 0.1
                    
                    vehicle_scores.append((v_id, ga_cnt, rl_cnt, balance_score))
            
            vehicle_scores.sort(key=lambda x: x[3], reverse=True)
            
            f.write(f"\nTOP 10 RECOMMENDED VEHICLES FOR PAPER (Balanced GA+RL):\n")
            f.write(f"{'Rank':<6} {'Vehicle':<10} {'GA Reqs':<10} {'RL Adds':<10} {'Total':<8} {'Improvement':<12} {'Balance Score':<15}\n")
            f.write("-" * 85 + "\n")
            
            for i, (v_id, ga_cnt, rl_cnt, score) in enumerate(vehicle_scores[:10], 1):
                improvement_pct = (rl_cnt / ga_cnt * 100)
                f.write(f"{i:<6} {v_id:<10} {ga_cnt:<10} {rl_cnt:<10} {ga_cnt + rl_cnt:<8} +{improvement_pct:.0f}%{'':<8} {score:.3f}\n")
            
            f.write(f"\n\nAll Vehicles Enhanced by RL (sorted by balance score):\n")
            for v_id, ga_cnt, rl_cnt, score in vehicle_scores[:30]:
                f.write(f"  - Vehicle {v_id}: {ga_cnt} static + {rl_cnt} dynamic = {ga_cnt + rl_cnt} total (score: {score:.3f})\n")
        
        f.write(f"\n\nAll comparison images saved in: {output_path.absolute()}\n")
    
    print(f"   ✓ Summary report saved: {summary_file}")
    
    # Final summary
    print("\n" + "="*70)
    print("  GENERATION COMPLETE!")
    print("="*70)
    print(f"\n✓ {generated_count} comparison images generated")
    print(f"✓ All files saved in: {output_path.absolute()}")
    print(f"✓ Summary report: {summary_file.name}")
    
    if len(vehicles_with_rl_additions) > 0:
        print(f"\n📊 Recommended vehicles to showcase in paper (balanced GA+RL):")
        # Calculate balance scores for vehicles with RL enhancements
        vehicle_scores = []
        for v_id in vehicles_with_rl_additions:
            ga_cnt = len(initial_ga_plan[v_id])
            rl_cnt = len([r for r in evaluation_results['accepted'] if r['vehicle_id'] == v_id])
            
            # Balance score: prefer vehicles where RL adds 20-50% more requests
            # and both GA and RL have meaningful contributions (at least 3 requests each)
            if ga_cnt >= 3 and rl_cnt >= 2:
                rl_ratio = rl_cnt / ga_cnt
                total_reqs = ga_cnt + rl_cnt
                
                # Ideal ratio is 0.2 to 0.5 (RL adds 20-50% of GA baseline)
                # Score is higher when ratio is closer to 0.35 (sweet spot)
                if 0.15 <= rl_ratio <= 0.6:
                    # Calculate distance from ideal ratio (0.35)
                    ratio_score = 1.0 - abs(rl_ratio - 0.35) / 0.35
                    # Bonus for having more total requests (but not too dominant)
                    size_bonus = min(total_reqs / 20.0, 1.0)  # Cap at 20 requests
                    balance_score = ratio_score * 0.7 + size_bonus * 0.3
                else:
                    balance_score = 0.1  # Low score for extreme ratios
                
                vehicle_scores.append((v_id, ga_cnt, rl_cnt, balance_score))
        
        # Sort by balance score (descending)
        vehicle_scores.sort(key=lambda x: x[3], reverse=True)
        
        for i, (v_id, ga_cnt, rl_cnt, score) in enumerate(vehicle_scores[:5], 1):
            improvement_pct = (rl_cnt / ga_cnt * 100)
            print(f"   {i}. Vehicle {v_id}: {ga_cnt} static + {rl_cnt} dynamic = {ga_cnt + rl_cnt} total (+{improvement_pct:.0f}%)")
            print(f"      Balance Score: {score:.2f} → vehicle_{v_id:03d}_comparison.png")
        
        if len(vehicle_scores) == 0:
            print("   ⚠ No vehicles with balanced GA+RL distribution found.")
            print("      Showing top vehicles by RL additions instead:")
            rl_impacts = [(v_id, len(initial_ga_plan[v_id]), 
                          len([r for r in evaluation_results['accepted'] if r['vehicle_id'] == v_id]))
                         for v_id in vehicles_with_rl_additions]
            rl_impacts.sort(key=lambda x: x[2], reverse=True)
            for i, (v_id, ga_cnt, rl_cnt) in enumerate(rl_impacts[:5], 1):
                print(f"   {i}. Vehicle {v_id}: {ga_cnt} static + {rl_cnt} dynamic = {ga_cnt + rl_cnt} total")
                print(f"      → vehicle_{v_id:03d}_comparison.png")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    # Check if trained model exists
    model_file = "PPO_DVRP_latest.pth"
    
    if not os.path.exists(model_file):
        print("\n⚠ Warning: Trained model not found!")
        print("Looking for alternative model files...")
        
        # Look for any PPO model files
        ppo_files = [f for f in os.listdir('.') if f.startswith('PPO') and f.endswith('.pth')]
        
        if ppo_files:
            model_file = ppo_files[0]
            print(f"✓ Found: {model_file}\n")
        else:
            print("✗ No trained model found. Will generate GA-only comparisons.\n")
            model_file = None
    
    generate_all_vehicle_comparisons(
        ga_plan_file="ga_plan.pkl",
        model_file=model_file if model_file else "PPO_DVRP_latest.pth",
        output_dir="vehicle_comparisons"
    )
