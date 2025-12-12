import torch
from ppo_agent import PPOAgent
from ppo_vpr_env import DvrpEnv
import numpy as np
from collections import deque, defaultdict
import pickle
from rl_request_generator import generate_rl_requests_and_visualize
from pricing_model import calculate_tiered_fare
import config # <-- Import the new config file
import matplotlib.pyplot as plt
import networkx as nx
from datetime import timedelta, datetime
import pandas as pd
import json # <-- Add json for saving summary
from plot_training_curves import plot_training_curves
from plot_comparison import plot_system_comparison
from plot_learning_diagnostics import plot_learning_diagnostics

# 辅助类, 用于存储经验
class Memory:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
    
    def clear_memory(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]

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

def evaluate_agent(ppo_agent, env, dynamic_requests, initial_ga_plan, problem_data):
    """
    在训练后评估智能体的性能，并返回详细的决策结果。
    """
    print("\n--- Evaluating Trained Agent ---")
    
    # 在评估时不使用随机性
    state = env.reset(
        dynamic_requests_list=dynamic_requests, 
        initial_ga_plan=initial_ga_plan,
        problem_data=problem_data
    )
    
    done = False
    assigned_requests = []
    rejected_requests = []
    
    while not done:
        # 选择最优动作 (0=拒绝, 1=接受)
        # Use stochastic policy (use_exploration=True) to allow rejection decisions
        action, _ = ppo_agent.select_action(state, use_exploration=True)
        
        # 保存当前请求, 因为env.step会消耗它
        current_req = env.current_request
        
        # 执行动作, 并获取包含真实分配结果的info字典
        state, _, done, info = env.step(action)
        
        if current_req:
            # 以info字典中的结果为准, 而不是action
            assigned_vehicle_id = info.get('assigned_vehicle', -1)
            
            if assigned_vehicle_id != -1:
                # NEW: Store the request and the ID of the vehicle it was assigned to
                assigned_requests.append({'request': current_req, 'vehicle_id': assigned_vehicle_id})
            else:
                rejected_requests.append(current_req)

    # --- 评估总结 ---
    total_requests = len(dynamic_requests)
    assigned_count = len(assigned_requests)
    
    # 在这个简化模拟中, "Assigned" 是我们能追踪到的最准确的成功指标
    acceptance_rate = (assigned_count / total_requests) * 100 if total_requests > 0 else 0
    
    # print("\n--- RL Agent Evaluation Summary ---")
    # print(f"Total Dynamic Requests: {total_requests}")
    # print(f"  - Rejected Requests: {len(rejected_requests)}")
    # print(f"  - Assigned Requests: {assigned_count} ({acceptance_rate:.2f}%)")
    
    # --- NEW: Print rejection diagnostics ---
    env.print_rejection_diagnostics()
    
    # 返回智能体“决定”要服务的请求
    return {
        "accepted": assigned_requests,
        "rejected": rejected_requests,
        "final_vehicles": env.vehicles,
        "total_requests": total_requests,
        "assigned_count": assigned_count
    }

def visualize_rl_results(results, problem_data, filename="rl_final_routes.png"):
    """
    可视化RL智能体的最终决策和车辆路线。
    """
    print(f"\n--- Generating RL result visualization to {filename} ---")
    
    G = problem_data["grid_graph"]
    path_matrix = problem_data.get("path_matrix", {}) # 获取路径矩阵
    
    plt.figure(figsize=(20, 20))
    pos = {n: n for n in G.nodes()}
    nx.draw_networkx_edges(G, pos, edge_color="lightgrey", width=0.5, alpha=0.6)
    
    # 1. 绘制被拒绝的请求 (灰色X标记上车点)
    rejected_pickups = [r['p_node'] for r in results['rejected']]
    if rejected_pickups:
        nx.draw_networkx_nodes(G, pos, nodelist=rejected_pickups, node_color="grey", node_shape='x', node_size=100, label="Rejected Pickups")

    # 2. 绘制被接受的请求 (上车点绿色圆圈, 下车点红色方块)
    accepted_pickups = [r['request']['p_node'] for r in results['accepted']]
    accepted_dropoffs = [r['request']['d_node'] for r in results['accepted']]
    if accepted_pickups:
        nx.draw_networkx_nodes(G, pos, nodelist=accepted_pickups, node_color="green", node_shape='o', node_size=90, label="Accepted Pickups")
    if accepted_dropoffs:
        nx.draw_networkx_nodes(G, pos, nodelist=accepted_dropoffs, node_color="red", node_shape='s', node_size=90, label="Accepted Dropoffs")
        
    # 4. 为接受的请求添加序号
    for i, res in enumerate(results['accepted']):
        req = res['request']
        p_node = req['p_node']
        d_node = req['d_node']
        # 在节点旁边稍微偏移一点的位置显示文本
        plt.text(p_node[0] + 0.5, p_node[1] + 0.5, str(i), color="black", fontsize=12)
        plt.text(d_node[0] + 0.5, d_node[1] + 0.5, str(i), color="black", fontsize=12)

    # 3. 随机选择最多5辆车并绘制它们在路网上的真实行驶路径
    all_vehicles = results['final_vehicles']
    num_vehicles_to_show = min(5, len(all_vehicles))
    
    indices_to_show = np.random.choice(len(all_vehicles), size=num_vehicles_to_show, replace=False)
    vehicles_to_show = [all_vehicles[i] for i in indices_to_show]
    
    print(f"Displaying routes for {num_vehicles_to_show} randomly selected vehicles: {indices_to_show}")

    # --- 收集所有要绘制的路线，然后一次性用蓝色绘制 ---
    all_route_edges = []
    for vehicle in vehicles_to_show:
        route_nodes = vehicle['route']
        if len(route_nodes) > 1:
            # 标记起点和终点
            start_node = route_nodes[0]
            end_node = route_nodes[-1]
            plt.text(start_node[0], start_node[1] - 1.5, 'Start', color='blue', fontsize=10, weight='bold', ha='center')
            plt.text(end_node[0], end_node[1] + 0.5, 'End', color='black', fontsize=10, weight='bold', ha='center')

            for j in range(len(route_nodes) - 1):
                u, v = route_nodes[j], route_nodes[j+1]
                path_segment = path_matrix.get(u, {}).get(v)
                if path_segment:
                    all_route_edges.extend(list(zip(path_segment[:-1], path_segment[1:])))
    
    if all_route_edges:
        nx.draw_networkx_edges(G, pos, edgelist=all_route_edges, edge_color='blue', width=2.0, alpha=0.7, label="Vehicle Routes")

    # 重新绘制节点以确保它们在路径之上
    nx.draw_networkx_nodes(G, pos, node_color="lightgrey", node_size=8, alpha=0.5)
    if rejected_pickups: nx.draw_networkx_nodes(G, pos, nodelist=rejected_pickups, node_color="grey", node_shape='x', node_size=100)
    if accepted_pickups: nx.draw_networkx_nodes(G, pos, nodelist=accepted_pickups, node_color="green", node_shape='o', node_size=90)
    if accepted_dropoffs: nx.draw_networkx_nodes(G, pos, nodelist=accepted_dropoffs, node_color="red", node_shape='s', node_size=90)

    # 重新绘制序号以确保它们在最上层
    for i, res in enumerate(results['accepted']):
        req = res['request']
        p_node = req['p_node']
        d_node = req['d_node']
        plt.text(p_node[0] + 0.5, p_node[1] + 0.5, str(i), color="black", fontsize=12, zorder=5)
        plt.text(d_node[0] + 0.5, d_node[1] + 0.5, str(i), color="black", fontsize=12, zorder=5)


    plt.legend(loc='upper right', fontsize=12)
    plt.title("RL Agent: Final Vehicle Routes and Dynamic Request Decisions (Random 5 Vehicles)", fontsize=20)
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.grid(True)
    plt.axis('on')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print("--- Visualization saved ---")


def reconstruct_full_trajectory(stops, path_matrix):
    """
    Reconstructs a full, drivable path from a sequence of stops using the pre-computed path matrix.
    """
    if len(stops) < 2:
        return stops
    
    full_path = [stops[0]]
    for i in range(len(stops) - 1):
        u, v = stops[i], stops[i+1]
        path_segment = path_matrix.get(u, {}).get(v)
        
        if path_segment and len(path_segment) > 1:
            # The path_segment includes the start node 'u', which is already
            # the last node in our full_path. So, we append from the second element.
            full_path.extend(path_segment[1:])
        else:
            # Fallback for safety, though this implies a problem with the path matrix
            full_path.append(v)
            
    return full_path


def visualize_snapped_requests(requests, problem_data, filename="rl_requests.png"):
    """
    Visualizes the snapped pickup and dropoff nodes of generated requests.
    """
    print(f"\n--- Generating visualization of snapped RL requests to {filename} ---")
    
    G = problem_data["grid_graph"]
    
    plt.figure(figsize=(20, 20))
    pos = {n: n for n in G.nodes()}
    nx.draw_networkx_edges(G, pos, edge_color="lightgrey", width=0.5, alpha=0.6)
    
    pickup_nodes = [r['p_node'] for r in requests if 'p_node' in r]
    dropoff_nodes = [r['d_node'] for r in requests if 'd_node' in r]

    # Draw depot as a reference
    if problem_data.get('vehicles'):
        depot = problem_data['vehicles'][0]['home_depot']
        nx.draw_networkx_nodes(G, pos, nodelist=[depot], node_color="black", node_shape='s', node_size=150, label="Depot")

    if pickup_nodes:
        nx.draw_networkx_nodes(G, pos, nodelist=pickup_nodes, node_color="green", node_shape='o', node_size=90, label="Request Pickups")
    if dropoff_nodes:
        nx.draw_networkx_nodes(G, pos, nodelist=dropoff_nodes, node_color="red", node_shape='s', node_size=90, label="Request Dropoffs")
        
    plt.legend(loc='upper right', fontsize=12)
    plt.title("Generated Dynamic Requests (Snapped to Grid)", fontsize=20)
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.grid(True)
    plt.axis('on')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print("--- Request visualization saved ---")


def visualize_ga_vs_rl_comparison(initial_ga_plan, final_rl_results, problem_data, filename="ga_vs_rl_comparison.png"):
    """
    Generates a side-by-side comparison for a single vehicle that demonstrates RL value-add.
    Prioritizes vehicles that have BOTH GA static routes AND RL dynamic additions.
    """
    print(f"\n--- Generating Enhanced GA vs. RL Comparison Visualization ---")
    
    G = problem_data["grid_graph"]
    pos = {n: n for n in G.nodes()}
    static_requests = problem_data["requests"]

    # --- 1. Smart Vehicle Selection: Prioritize vehicles with BOTH GA routes AND RL additions ---
    print("\n[Selection] Finding vehicle with both GA static routes and RL dynamic additions...")
    
    # Count dynamic requests per vehicle
    dynamic_requests_by_vehicle = {i: [] for i in range(len(initial_ga_plan))}
    for res in final_rl_results['accepted']:
        v_id = res['vehicle_id']
        dynamic_requests_by_vehicle[v_id].append(res['request'])
    
    # Find vehicles that have BOTH GA assignments AND RL additions
    hybrid_vehicles = []
    for v_idx in range(len(initial_ga_plan)):
        has_ga_route = len(initial_ga_plan[v_idx]) > 0
        has_rl_additions = len(dynamic_requests_by_vehicle[v_idx]) > 0
        
        if has_ga_route and has_rl_additions:
            # Score = number of RL additions (prioritize high-impact vehicles)
            score = len(dynamic_requests_by_vehicle[v_idx])
            hybrid_vehicles.append((v_idx, score))
    
    # Select best vehicle
    v_idx_to_show = -1
    if hybrid_vehicles:
        # Sort by score (descending) and pick the best
        hybrid_vehicles.sort(key=lambda x: x[1], reverse=True)
        v_idx_to_show = hybrid_vehicles[0][0]
        print(f"[Selection] Vehicle {v_idx_to_show} selected: {len(initial_ga_plan[v_idx_to_show])} GA requests, {hybrid_vehicles[0][1]} RL additions")
    else:
        # Fallback 1: Vehicle with most RL additions (even without GA route)
        if any(len(v) > 0 for v in dynamic_requests_by_vehicle.values()):
            v_idx_to_show = max(dynamic_requests_by_vehicle, key=lambda k: len(dynamic_requests_by_vehicle[k]))
            print(f"[Selection] Fallback: Vehicle {v_idx_to_show} has RL additions but no GA route")
        else:
            # Fallback 2: Any vehicle with GA route
            ga_vehicles_with_routes = [i for i, route in enumerate(initial_ga_plan) if route]
            if ga_vehicles_with_routes:
                v_idx_to_show = ga_vehicles_with_routes[0]
                print(f"[Selection] Fallback: Vehicle {v_idx_to_show} has GA route only")

    if v_idx_to_show == -1:
        print("[Warning] No vehicles with routes to visualize. Skipping comparison plot.")
        return
    
    # --- 2. Calculate Metrics for Both Plans ---
    ga_static_count = len(initial_ga_plan[v_idx_to_show])
    rl_dynamic_count = len(dynamic_requests_by_vehicle[v_idx_to_show])
    total_count = ga_static_count + rl_dynamic_count
    improvement_pct = (rl_dynamic_count / ga_static_count * 100) if ga_static_count > 0 else 0
    
    print(f"\n[Metrics] Vehicle {v_idx_to_show}:")
    print(f"  - GA Static Requests: {ga_static_count}")
    print(f"  - RL Dynamic Additions: {rl_dynamic_count}")
    print(f"  - Total Requests Served: {total_count}")
    print(f"  - Improvement: +{improvement_pct:.1f}% requests")
        
    fig, (ax_ga, ax_rl) = plt.subplots(1, 2, figsize=(26, 12))
    fig.suptitle(f'RL Value Demonstration: Vehicle {v_idx_to_show} Route Evolution', fontsize=28, y=0.98, weight='bold')

    def draw_base_map(ax, title):
        ax.set_title(title, fontsize=20, weight='bold', pad=15)
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="lightgrey", width=0.6, alpha=0.5)
        depot = problem_data['vehicles'][v_idx_to_show]['home_depot']
        nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=[depot], node_color="black", node_shape='s', node_size=250, label="Depot", edgecolors='white', linewidths=2)

    # =============================================
    # == Panel 1: Initial GA Plan (Static Only)
    # =============================================
    draw_base_map(ax_ga, f"Stage 1: GA Static Plan ({ga_static_count} requests)")
    static_req_indices = initial_ga_plan[v_idx_to_show]
    
    if static_req_indices:
        ga_schedule = problem_data.get('ga_schedules', {}).get(v_idx_to_show, [])
        ga_stops = [step[0] for step in ga_schedule]
        ga_traj = reconstruct_full_trajectory(ga_stops, problem_data['path_matrix'])

        if len(ga_traj) > 1:
            nx.draw_networkx_edges(G, pos, ax=ax_ga, edgelist=list(zip(ga_traj[:-1], ga_traj[1:])), 
                                 edge_color='#1f77b4', width=3.0, arrows=True, arrowsize=30, 
                                 node_size=100, alpha=0.8, label='GA Route')
            ax_ga.plot(ga_traj[0][0], ga_traj[0][1], 'D', markersize=16, color='lime', 
                      label='Route Start', markeredgecolor='black', markeredgewidth=2)
            ax_ga.plot(ga_traj[-1][0], ga_traj[-1][1], 'p', markersize=16, color='magenta', 
                      label='Route End', markeredgecolor='black', markeredgewidth=2)

        p_nodes = {static_requests[i]['p_node']: i for i in static_req_indices}
        d_nodes = {static_requests[i]['d_node']: i for i in static_req_indices}
        
        static_pickups = list(p_nodes.keys())
        static_dropoffs = list(d_nodes.keys())
        
        p_counter, d_counter = 1, 1
        for stop in ga_stops:
            if stop in p_nodes:
                ax_ga.text(stop[0] + 0.4, stop[1] + 0.4, f'{p_counter}', color='white', 
                         fontsize=11, weight='bold', ha='center', va='center',
                         bbox=dict(boxstyle='circle', facecolor='#1f77b4', edgecolor='white', linewidth=1.5))
                p_counter += 1
            if stop in d_nodes:
                ax_ga.text(stop[0] + 0.4, stop[1] - 0.4, f'{d_counter}', color='white', 
                         fontsize=11, weight='bold', ha='center', va='center',
                         bbox=dict(boxstyle='square', facecolor='#1f77b4', edgecolor='white', linewidth=1.5))
                d_counter += 1

        nx.draw_networkx_nodes(G, pos, ax=ax_ga, nodelist=static_pickups, node_color="#1f77b4", 
                              node_shape='o', node_size=200, label="Static Pickup", 
                              edgecolors='white', linewidths=2)
        nx.draw_networkx_nodes(G, pos, ax=ax_ga, nodelist=static_dropoffs, node_color="#1f77b4", 
                              node_shape='X', node_size=220, label="Static Dropoff", 
                              edgecolors='white', linewidths=2)
    
    # Add metrics box to GA panel
    ax_ga.text(0.02, 0.98, f"Static Requests: {ga_static_count}\nDynamic Additions: 0", 
              transform=ax_ga.transAxes, fontsize=14, verticalalignment='top',
              bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax_ga.legend(loc='upper right', fontsize=13, framealpha=0.9)
    ax_ga.grid(True, alpha=0.3)

    # =============================================
    # == Panel 2: Final RL-Enhanced Plan (Static + Dynamic)
    # =============================================
    draw_base_map(ax_rl, f"Stage 2: RL-Enhanced Plan ({total_count} requests, +{improvement_pct:.0f}%)")
    
    final_vehicle_state = final_rl_results['final_vehicles'][v_idx_to_show]
    final_stops = final_vehicle_state['route']
    
    # Create lookup maps for all static requests
    static_p_map = {req['p_node']: req for req in static_requests}
    static_d_map = {req['d_node']: req for req in static_requests}
    
    # Create lookup maps for ONLY the dynamic requests served by THIS vehicle
    dynamic_reqs_served = dynamic_requests_by_vehicle[v_idx_to_show]
    dynamic_p_map = {req['p_node']: req for req in dynamic_reqs_served}
    dynamic_d_map = {req['d_node']: req for req in dynamic_reqs_served}

    # Build explicit lists of nodes to plot by iterating through the final route
    static_p_on_route = [stop for stop in final_stops if stop in static_p_map]
    static_d_on_route = [stop for stop in final_stops if stop in static_d_map]
    dynamic_p_on_route = [stop for stop in final_stops if stop in dynamic_p_map]
    dynamic_d_on_route = [stop for stop in final_stops if stop in dynamic_d_map]

    # Draw ONLY the nodes that are on this vehicle's final route
    # Static requests shown with reduced opacity
    nx.draw_networkx_nodes(G, pos, ax=ax_rl, nodelist=static_p_on_route, node_color="#1f77b4", 
                          node_shape='o', node_size=180, alpha=0.35, label="Static Pickup (GA)",
                          edgecolors='grey', linewidths=1.5)
    nx.draw_networkx_nodes(G, pos, ax=ax_rl, nodelist=static_d_on_route, node_color="#1f77b4", 
                          node_shape='X', node_size=200, alpha=0.35, label="Static Dropoff (GA)",
                          edgecolors='grey', linewidths=1.5)
    
    # Dynamic requests shown prominently
    nx.draw_networkx_nodes(G, pos, ax=ax_rl, nodelist=dynamic_p_on_route, node_color="#2ca02c", 
                          node_shape='o', node_size=220, label="Dynamic Pickup (RL)",
                          edgecolors='white', linewidths=2.5)
    nx.draw_networkx_nodes(G, pos, ax=ax_rl, nodelist=dynamic_d_on_route, node_color="#d62728", 
                          node_shape='X', node_size=240, label="Dynamic Dropoff (RL)",
                          edgecolors='white', linewidths=2.5)

    # Add sequential labels with color coding
    p_counter, d_counter = 1, 1
    for stop in final_stops:
        is_dynamic_p = stop in dynamic_p_map
        is_dynamic_d = stop in dynamic_d_map
        is_static_p = stop in static_p_map
        is_static_d = stop in static_d_map
        
        if is_dynamic_p or is_static_p:
            bgcolor = '#2ca02c' if is_dynamic_p else '#1f77b4'
            alpha_val = 1.0 if is_dynamic_p else 0.4
            ax_rl.text(stop[0] + 0.4, stop[1] + 0.4, f'{p_counter}', color='white', 
                     fontsize=11, weight='bold', ha='center', va='center',
                     bbox=dict(boxstyle='circle', facecolor=bgcolor, alpha=alpha_val, 
                              edgecolor='white', linewidth=1.5))
            p_counter += 1
        if is_dynamic_d or is_static_d:
            bgcolor = '#d62728' if is_dynamic_d else '#1f77b4'
            alpha_val = 1.0 if is_dynamic_d else 0.4
            ax_rl.text(stop[0] + 0.4, stop[1] - 0.4, f'{d_counter}', color='white', 
                     fontsize=11, weight='bold', ha='center', va='center',
                     bbox=dict(boxstyle='square', facecolor=bgcolor, alpha=alpha_val, 
                              edgecolor='white', linewidth=1.5))
            d_counter += 1

    # Draw final, continuous route with enhanced styling
    final_traj = reconstruct_full_trajectory(final_stops, problem_data['path_matrix'])
    if len(final_traj) > 1:
        nx.draw_networkx_edges(G, pos, ax=ax_rl, edgelist=list(zip(final_traj[:-1], final_traj[1:])), 
                               edge_color='#ff7f0e', width=3.5, arrows=True, arrowsize=30, 
                               node_size=100, alpha=0.8, label='RL-Enhanced Route')
        ax_rl.plot(final_traj[0][0], final_traj[0][1], 'D', markersize=16, color='lime', 
                  label='Route Start', markeredgecolor='black', markeredgewidth=2)
        ax_rl.plot(final_traj[-1][0], final_traj[-1][1], 'p', markersize=16, color='magenta', 
                  label='Route End', markeredgecolor='black', markeredgewidth=2)
    
    # Add metrics box to RL panel with improvement highlighted
    metrics_text = f"Static Requests: {ga_static_count}\nDynamic Additions: {rl_dynamic_count}\nTotal: {total_count}\n\n✓ Improvement: +{improvement_pct:.0f}%"
    ax_rl.text(0.02, 0.98, metrics_text, 
              transform=ax_rl.transAxes, fontsize=14, verticalalignment='top',
              bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8, edgecolor='darkgreen', linewidth=2))
    
    ax_rl.legend(loc='upper right', fontsize=13, framealpha=0.9)
    ax_rl.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n[Success] Enhanced comparison visualization saved to {filename}")
    print(f"[Summary] Vehicle {v_idx_to_show}: {ga_static_count} static → {total_count} total (+{rl_dynamic_count} dynamic, +{improvement_pct:.1f}%)")


def analyze_rl_performance(evaluation_results, problem_data, config):
    """
    对RL智能体的最终决策进行详细的财务和运营分析，并生成行程报告。
    计算INCREMENTAL cost (增量成本)，即动态请求导致的额外成本。
    """
    print("\n--- Performing Detailed RL Performance Analysis ---")

    # 从 problem_data 和 config 中获取所需信息
    graph = problem_data['grid_graph']
    op_cost_per_km = config.op_cost_per_km

    # 创建一个从请求ID到请求详情的快速查找字典
    all_accepted_reqs = {r['request']['demand_id']: r['request'] for r in evaluation_results['accepted']}

    # 获取初始GA路线（静态请求）用于计算baseline
    ga_schedules = problem_data.get('ga_schedules', {})

    journey_log = []
    vehicle_summaries = []

    # 遍历RL agent决策后的每辆车的最终状态
    for vehicle_state in evaluation_results['final_vehicles']:
        v_id = vehicle_state['id']
        final_route = vehicle_state['route']
        
        # 筛选出这辆车服务的所有请求
        served_req_ids = {
            r['request']['demand_id'] 
            for r in evaluation_results['accepted'] if r['vehicle_id'] == v_id
        }
        
        if not served_req_ids:
            continue # 如果这辆车没有服务任何动态请求，则跳过

        # 建立该车辆服务的上车点和下车点字典 (修正后可处理同一站点的多个请求)
        pickup_nodes = defaultdict(list)
        for rid in served_req_ids:
            pickup_nodes[all_accepted_reqs[rid]['p_node']].append(rid)

        dropoff_nodes = defaultdict(list)
        for rid in served_req_ids:
            dropoff_nodes[all_accepted_reqs[rid]['d_node']].append(rid)

        # --- Calculate BASELINE distance (only static requests) ---
        vehicle_ga_schedule = ga_schedules.get(v_id, [])
        baseline_route = [stop[0] for stop in vehicle_ga_schedule]  # Extract nodes from GA schedule
        
        baseline_distance_km = 0
        if len(baseline_route) > 1:
            for i in range(len(baseline_route) - 1):
                try:
                    segment_dist = nx.shortest_path_length(graph, source=baseline_route[i], target=baseline_route[i+1], weight='length')
                    baseline_distance_km += segment_dist
                except nx.NetworkXNoPath:
                    pass  # Skip if no path

        # --- Calculate CURRENT total distance (static + dynamic) ---
        current_location = final_route[0]
        total_distance_km = 0
        total_revenue = 0

        # Set start time based on the pre-computed GA schedule if available
        if vehicle_ga_schedule and vehicle_ga_schedule[0][1] is not None:
            # The schedule time might be a datetime object or minutes from midnight.
            schedule_time = vehicle_ga_schedule[0][1]
            
            if isinstance(schedule_time, datetime):
                # Convert datetime object to total minutes from midnight
                start_minutes = schedule_time.hour * 60 + schedule_time.minute
                current_time = timedelta(minutes=start_minutes)
            else:
                # Assume it's already in minutes as originally intended
                current_time = timedelta(minutes=schedule_time)
        else:
            # If no GA schedule, assume the vehicle starts from its depot at the global simulation start time
            current_time = timedelta(hours=config.SIMULATION_START_HOUR)

        # 遍历路线中的每一段路程来重建时间线
        for i in range(len(final_route) - 1):
            u, v = final_route[i], final_route[i+1]
            
            # The route is a sequence of STOPS, not adjacent nodes. We must calculate
            # the shortest path between stops to get actual travel time and distance.
            try:
                travel_time_minutes = nx.shortest_path_length(graph, source=u, target=v, weight='weight')
                segment_distance_km = nx.shortest_path_length(graph, source=u, target=v, weight='length')
            except nx.NetworkXNoPath:
                print(f"  [Analysis Warning] No path found between {u} and {v} for vehicle {v_id}. Skipping this route segment.")
                continue

            # 更新时间和总距离
            current_time += timedelta(minutes=travel_time_minutes)
            total_distance_km += segment_distance_km
            current_location = v

            # 检查当前节点 v 是否为上车点
            if v in pickup_nodes:
                req_ids_at_stop = pickup_nodes[v]
                for req_id in req_ids_at_stop:
                    req_details = all_accepted_reqs[req_id]
                    total_revenue += req_details['price']
                    
                    # Defensively handle expected_pickup_time format, which could be datetime or string
                    expected_time_val = req_details.get('expected_pickup_time')
                    expected_time_str = "N/A"  # Default value
                    if isinstance(expected_time_val, datetime):
                        expected_time_str = expected_time_val.strftime('%H:%M')
                    elif isinstance(expected_time_val, str):
                        # If it's a string, trust the format but ensure it's not too long
                        expected_time_str = expected_time_val[:5]

                    journey_log.append({
                        'Vehicle ID': v_id,
                        'Timestamp': f"{int(current_time.total_seconds() // 3600):02d}:{int((current_time.total_seconds() % 3600) // 60):02d}",
                        'Node': v,
                        'Event Type': 'Pickup',
                        'Request ID': req_id,
                        'Expected Time': expected_time_str,
                        'Actual Time': f"{int(current_time.total_seconds() // 3600):02d}:{int((current_time.total_seconds() % 3600) // 60):02d}",
                        'Fare': req_details['price']
                    })
            
            # 检查当前节点 v 是否为下车点
            if v in dropoff_nodes:
                req_ids_at_stop = dropoff_nodes[v]
                for req_id in req_ids_at_stop:
                    journey_log.append({
                        'Vehicle ID': v_id,
                        'Timestamp': f"{int(current_time.total_seconds() // 3600):02d}:{int((current_time.total_seconds() % 3600) // 60):02d}",
                        'Node': v,
                        'Event Type': 'Dropoff',
                        'Request ID': req_id,
                        'Expected Time': 'N/A', # 原始请求中没有预期下车时间
                        'Actual Time': f"{int(current_time.total_seconds() // 3600):02d}:{int((current_time.total_seconds() % 3600) // 60):02d}",
                        'Fare': 0 # 收入在上车时计算
                    })

        # 计算该车辆的INCREMENTAL成本和利润
        incremental_distance_km = total_distance_km - baseline_distance_km
        incremental_cost = incremental_distance_km * op_cost_per_km
        profit = total_revenue - incremental_cost
        
        vehicle_summaries.append({
            'Vehicle ID': v_id,
            'Baseline Distance (km)': round(baseline_distance_km, 2),
            'Total Distance (km)': round(total_distance_km, 2),
            'Incremental Distance (km)': round(incremental_distance_km, 2),
            'Total Revenue': round(total_revenue, 2),
            'Incremental Cost': round(incremental_cost, 2),
            'Profit': round(profit, 2)
        })

    # --- 结果汇总与输出 ---
    if not journey_log:
        print("\n[Analysis] No dynamic requests were served by the RL agent. No report to generate.")
        return {"revenue": 0, "cost": 0, "profit": 0}

    # 1. 输出详细的行程日志
    journey_df = pd.DataFrame(journey_log)
    journey_df = journey_df.sort_values(by=['Timestamp', 'Vehicle ID']).reset_index(drop=True)
    # print("\n--- RL Agent Detailed Journey Log ---")
    # print(journey_df.to_string())
    journey_df.to_csv("rl_journey_details.csv", index=False)
    print("\nFull journey log saved to rl_journey_details.csv")

    # 2. 输出每辆车的财务摘要
    summary_df = pd.DataFrame(vehicle_summaries)
    # print("\n--- RL Agent Vehicle Financial Summary ---")
    # print(summary_df.to_string())

    # 3. 输出整个系统的总计 (使用增量成本)
    total_system_revenue = summary_df['Total Revenue'].sum()
    total_system_cost = summary_df['Incremental Cost'].sum()
    total_system_profit = summary_df['Profit'].sum()
    
    # print("\n--- RL System-Wide Financial Summary ---")
    # print(f"Total Revenue from Dynamic Requests: {total_system_revenue:.2f}")
    # print(f"Total Operating Cost for Routes: {total_system_cost:.2f}")
    # print(f"Total Profit from Dynamic Requests: {total_system_profit:.2f}")
    # print("-----------------------------------------")
    
    return {
        "revenue": total_system_revenue,
        "cost": total_system_cost,
        "profit": total_system_profit
    }


def _simulate_final_routes_for_metrics(evaluation_results, problem_data, initial_ga_plan):
    """
    Simulates the final vehicle routes to calculate detailed operational metrics,
    including total passenger-kilometers for average occupancy calculation.
    """
    final_vehicles = evaluation_results['final_vehicles']
    static_requests = {req['id']: req for req in problem_data['requests']}
    
    # Create a lookup for dynamic requests served by each vehicle
    dynamic_reqs_served = defaultdict(list)
    for res in evaluation_results['accepted']:
        v_id = res['vehicle_id']
        dynamic_reqs_served[v_id].append(res['request'])

    total_passenger_km = 0
    total_vehicle_km = 0
    
    for v_state in final_vehicles:
        v_id = v_state['id']
        route_stops = v_state['route']
        
        if len(route_stops) < 2:
            continue
            
        # Build maps of where pickups and dropoffs occur for this vehicle's requests
        pax_events = defaultdict(int)
        
        # Static requests for this vehicle
        ga_req_indices = initial_ga_plan[v_id]
        for req_idx in ga_req_indices:
            req = problem_data['requests'][req_idx]
            # Handle legacy pickle files that might use 'num_passengers'
            pax_count = req.get('pax') or req.get('num_passengers', 0)
            pax_events[req['p_node']] += pax_count
            pax_events[req['d_node']] -= pax_count
            
        # Dynamic requests for this vehicle
        for req in dynamic_reqs_served[v_id]:
            # 'pax' key is now guaranteed by normalization in main()
            pax_events[req['p_node']] += req['pax']
            pax_events[req['d_node']] -= req['pax']
            
        # Simulate the route
        passengers_on_board = 0
        
        # Travel from depot to first stop
        home_depot = problem_data['vehicles'][v_id]['home_depot']
        first_stop = route_stops[0]
        dist_to_first = problem_data['distance_matrix'].get(home_depot, {}).get(first_stop, 0)
        total_vehicle_km += dist_to_first
        # Passenger km is 0 on this leg

        # Travel between stops
        for i in range(len(route_stops)):
            current_stop = route_stops[i]
            
            # 1. Update passenger count at the current stop
            passengers_on_board += pax_events[current_stop]
            
            # 2. Calculate metrics for the next travel segment
            if i < len(route_stops) - 1:
                next_stop = route_stops[i+1]
                dist_segment = problem_data['distance_matrix'].get(current_stop, {}).get(next_stop, 0)
                
                total_vehicle_km += dist_segment
                total_passenger_km += dist_segment * passengers_on_board

        # Travel from last stop back to depot
        last_stop = route_stops[-1]
        dist_from_last = problem_data['distance_matrix'].get(last_stop, {}).get(home_depot, 0)
        total_vehicle_km += dist_from_last
        # Passenger km is 0 on this leg
        
    return total_vehicle_km, total_passenger_km


def generate_final_summary_report(evaluation_results, problem_data, initial_ga_plan, config):
    """
    (REWRITTEN FOR ACCURATE ACCOUNTING)
    Generates a comprehensive summary report for each vehicle and the entire system,
    correctly attributing revenue and costs for both GA (static) and RL (dynamic) phases.
    """
    print("\n--- Generating Final System Performance Report ---")

    # --- 1. Load Pre-calculated GA Summary ---
    ga_summary = problem_data.get('ga_summary', {})
    if not ga_summary:
        print("[Error] 'ga_summary' not found in problem_data. GA metrics will be zero. Please re-run ga_test.py.")
        ga_summary = {'revenue': 0, 'cost': 0, 'profit': 0, 'avg_occupancy': 0, 'served_passengers': 0}

    # --- 2. Calculate Final Hybrid System Metrics ---
    final_total_vehicle_km, final_total_passenger_km = _simulate_final_routes_for_metrics(evaluation_results, problem_data, initial_ga_plan)
    final_avg_occupancy = final_total_passenger_km / final_total_vehicle_km if final_total_vehicle_km > 0 else 0
    final_total_cost = final_total_vehicle_km * config.op_cost_per_km
    
    # --- NEW: Calculate Marginal Cost correctly by re-simulating GA routes ---
    # We cannot rely on 'ga_summary' for cost subtraction because of potential calculation differences.
    # We must calculate the GA baseline distance using the SAME method as the final distance.
    
    # Construct a fake "results" object representing the initial state (no dynamic requests)
    ga_baseline_results = {
        'final_vehicles': [],
        'accepted': [] # No dynamic requests accepted
    }
    # Reconstruct initial vehicle states from GA plan
    ga_schedules = problem_data.get('ga_schedules', {})
    for v_id, req_indices in enumerate(initial_ga_plan):
        schedule = ga_schedules.get(v_id, [])
        route = [step[0] for step in schedule] if schedule else [problem_data['vehicles'][v_id]['home_depot']]
        ga_baseline_results['final_vehicles'].append({
            'id': v_id,
            'route': route
        })
        
    ga_baseline_km, _ = _simulate_final_routes_for_metrics(ga_baseline_results, problem_data, initial_ga_plan)
    ga_baseline_cost = ga_baseline_km * config.op_cost_per_km
    
    # Now we can accurately calculate marginals
    rl_marginal_cost = max(0, final_total_cost - ga_baseline_cost)
    
    # Calculate revenue from all served requests (static + dynamic)
    ga_revenue = ga_summary.get('revenue', 0)
    rl_revenue = sum(
        r['request'].get('price', 0) for r in evaluation_results['accepted']
    )
    final_total_revenue = ga_revenue + rl_revenue
    
    # USER FORMULA: Total Profit = GA Revenue + RL Revenue - GA Cost - RL Marginal Cost
    # This ensures consistency with the reported GA metrics.
    ga_cost = ga_summary.get('cost', 0)
    final_total_profit = (ga_revenue + rl_revenue) - (ga_cost + rl_marginal_cost)
    
    # Note: final_total_cost is still calculated for occupancy metrics, 
    # but we decouple profit calculation from it to match the user's preferred accounting.

    # --- 3. Decompose RL-specific Metrics ---
    rl_served_pax = sum(r['request']['pax'] for r in evaluation_results['accepted'])
    # rl_marginal_cost is already calculated above
    rl_profit = rl_revenue - rl_marginal_cost

    # --- 4. Print Detailed Report ---
    print("\n" + "="*50)
    print("--- Final Performance Summary ---")
    print("="*50)
    
    print("\n[GA Static Plan - Initial State]")
    print(f"  - Served Passengers: {ga_summary.get('served_passengers', 0)}")
    print(f"  - Average Occupancy: {ga_summary.get('avg_occupancy', 0):.2f} pax/km")
    print(f"  - Revenue: ¥{ga_summary.get('revenue', 0):,.2f}")
    print(f"  - Cost:    ¥{ga_summary.get('cost', 0):,.2f}")
    print(f"  - Profit:  ¥{ga_summary.get('profit', 0):,.2f}")

    print("\n[RL Dynamic Insertions - Marginal Performance]")
    print(f"  - Served Passengers: {rl_served_pax}")
    print(f"  - Revenue: ¥{rl_revenue:,.2f}")
    print(f"  - Marginal Cost: ¥{rl_marginal_cost:,.2f}")
    print(f"  - Profit:  ¥{rl_profit:,.2f}")

    print("\n[Hybrid System - Final State]")
    print(f"  - Total Served Passengers: {ga_summary.get('served_passengers', 0) + rl_served_pax}")
    print(f"  - Final Average Occupancy: {final_avg_occupancy:.2f} pax/km")
    print(f"  - Total Revenue: ¥{final_total_revenue:,.2f}")
    print(f"  - Total Cost:    ¥{final_total_cost:,.2f}")
    print(f"  - Final Profit:  ¥{final_total_profit:,.2f}")
    print("="*50 + "\n")

    # --- 5. Return JSON-serializable dictionary ---
    summary_dict = {
        # GA Metrics
        "ga_profit": float(ga_summary.get('profit', 0)),
        "ga_revenue": float(ga_summary.get('revenue', 0)),
        "ga_cost": float(ga_summary.get('cost', 0)),
        "ga_avg_occupancy": float(ga_summary.get('avg_occupancy', 0)),
        # RL Metrics
        "rl_profit": float(rl_profit),
        "rl_revenue": float(rl_revenue),
        "rl_marginal_cost": float(rl_marginal_cost),
        # Final Hybrid Metrics
        "total_profit": float(final_total_profit),
        "total_revenue": float(final_total_revenue),
        "total_cost": float(final_total_cost),
        "final_avg_occupancy": float(final_avg_occupancy)
    }
    return summary_dict


def main(training_logs: list, seed=None, service_reward_override=None): # <-- Added service_reward_override
    ############## 超参数 (Now loaded from config.py) ##############
    env_name = "DVRP"
    render = config.RENDER
    solved_reward = config.SOLVED_REWARD
    log_interval = config.LOG_INTERVAL
    max_episodes = config.MAX_EPISODES
    max_timesteps = config.MAX_TIMESTEPS
    
    update_timestep = config.UPDATE_TIMESTEP
    K_epochs = config.K_EPOCHS
    eps_clip = config.EPS_CLIP
    gamma = config.GAMMA
    
    lr = config.LR
    
    if seed is None:
        random_seed = config.SEED
    else:
        random_seed = seed
        
    GA_PLAN_PATH = config.GA_PLAN_PATH
    #############################################

    # --- 1. Load GA Initial Plan ---
    print(f"--- Loading initial GA plan from {GA_PLAN_PATH} ---")
    try:
        with open(GA_PLAN_PATH, 'rb') as f:
            saved_data = pickle.load(f)
        initial_ga_plan = saved_data['ga_plan']
        problem_data = saved_data['problem_data']
        grid_graph = problem_data['grid_graph']
        graph_nodes = list(grid_graph.nodes())
        n_vehicles_from_ga = len(initial_ga_plan)
        print(f"GA plan loaded for {n_vehicles_from_ga} vehicles.")
    except FileNotFoundError:
        print(f"Error: GA plan file not found at {GA_PLAN_PATH}.")
        print("Please run ga_test.py first to generate the plan.")
        return

    # --- 2. Generate Dynamic Requests for RL ---
    print("--- Generating dynamic requests for RL ---")
    dynamic_requests = generate_rl_requests_and_visualize(
        peak_rate=config.RL_REQUEST_PEAK_RATE,
        seed=config.RL_SEED,
        start_hour=config.SIMULATION_START_HOUR,
        duration_hours=config.SIMULATION_DURATION_HOURS,
        visualize=False,
        output_csv_filename=None,
        commute_direction='morning'
    )
    
    # Calculate price for each dynamic request and snap coordinates
    print("[RL] Snapping dynamic request coordinates to the graph and calculating fares...")
    for req in dynamic_requests:
        # Snap pickup and dropoff coordinates to the nearest node
        snapped_pickup = _snap_point_to_closest_node(req['pickup_coords'], graph_nodes)
        snapped_dropoff = _snap_point_to_closest_node(req['dropoff_coords'], graph_nodes)
        
        req['p_node'] = snapped_pickup
        req['d_node'] = snapped_dropoff
        
        # Add 'pax' field if missing (dynamic requests typically have 1 passenger)
        if 'pax' not in req:
            req['pax'] = 1
        
        if snapped_pickup and snapped_dropoff and \
           snapped_pickup in problem_data['distance_matrix'] and \
           snapped_dropoff in problem_data['distance_matrix'][snapped_pickup]:
            distance_km = problem_data['distance_matrix'][snapped_pickup][snapped_dropoff]
            req['price'] = calculate_tiered_fare(distance_km)
        else:
            req['price'] = 0
            print(f"Warning: Could not calculate price for request {req.get('demand_id', 'N/A')}.")
    
    print(f"[RL] Generated and processed {len(dynamic_requests)} dynamic requests.")

    # --- 3. Setup RL Environment ---
    env_kwargs = {
        'num_vehicles': n_vehicles_from_ga, 
        'capacity': config.VEHICLE_CAPACITY,  # Now using capacity=40 to match GA
        'graph': grid_graph,
        'max_route_duration_hours': config.MAX_VEHICLE_ROUTE_DURATION_HOURS,
        'op_cost_per_km': config.op_cost_per_km,
        # Profit calculation weights (from config)
        'w_fare': config.W_FARE,
        'w_op_cost': config.W_OP_COST,
        'w_time_cost': config.W_TIME_COST,
        # Reward shaping parameters (bonuses/penalties)
        'w_service_reward': config.W_SERVICE_REWARD,
        'w_acceptance_bonus': config.W_ACCEPTANCE_BONUS,
        'w_rejection_penalty': config.W_REJECTION_PENALTY
    }
    
    if service_reward_override is not None:
        print(f"[Override] Setting w_service_reward to {service_reward_override}")
        env_kwargs['w_service_reward'] = service_reward_override
        
    env = DvrpEnv(**env_kwargs)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    if random_seed:
        print("Random Seed: {}".format(random_seed))
        torch.manual_seed(random_seed)
        env.seed(random_seed)
        np.random.seed(random_seed)
    
    memory = Memory()
    ppo = PPOAgent(state_dim, action_dim, lr, gamma, K_epochs, eps_clip)
    print(lr,gamma)
    
    # logging variables
    running_reward = 0
    avg_length = 0
    time_step = 0
    
    # training loop
    for i_episode in range(1, max_episodes+1):
        # --- REMOVED: Bonus decay was causing agent to learn rejection ---
        # The actor network already has accept_bias=5.0 for initial preference.
        # Keeping bonus constant prevents the agent from learning to reject everything.
        # env.w_acceptance_bonus remains at the initialization value (5.0)

        print(f"\n--- Episode {i_episode}/{max_episodes} [Bonus: {env.w_acceptance_bonus:.2f}] ---")
        state = env.reset(
            dynamic_requests_list=dynamic_requests, 
            initial_ga_plan=initial_ga_plan,
            problem_data=problem_data
        )
        
        episode_reward = 0
        accepted_count = 0
        
        # --- NEW: Track detailed statistics ---
        step_rewards = []
        action_distribution = {0: 0, 1: 0}  # Track reject vs accept
        feasible_accepted = 0
        feasible_rejected = 0

        for t in range(max_timesteps):
            time_step +=1
            # Running policy_old:
            action, log_prob = ppo.select_action(state)
            state, reward, done, info = env.step(action)
            
            # --- Track statistics for this episode ---
            step_rewards.append(reward)
            action_distribution[action] += 1
            
            # Track if feasible request was accepted/rejected
            was_feasible = (info.get('assigned_vehicle', -1) != -1) or action == 1
            if action == 1:
                if info.get('assigned_vehicle', -1) != -1:
                    feasible_accepted += 1
                    accepted_count += 1
            else:
                # Check if this was a feasible request that was rejected
                # (This is imperfect but gives us insight)
                if reward == env.w_rejection_penalty:
                    feasible_rejected += 1
            
            episode_reward += reward
            
            # Saving reward and is_terminals:
            memory.states.append(torch.tensor(state, dtype=torch.float32))
            memory.actions.append(torch.tensor(action, dtype=torch.int64)) # Actions are discrete indices
            memory.logprobs.append(log_prob)
            memory.rewards.append(torch.tensor(reward, dtype=torch.float32))
            memory.is_terminals.append(torch.tensor(done, dtype=torch.bool))
            
            # update if its time
            if time_step % update_timestep == 0:
                print(f"  [Update] Agent is updating its policy... (Time Step: {time_step})")
                ppo.update(memory)
                memory.clear_memory()
                time_step = 0
            running_reward += reward
            if render:
                env.render()
            if done:
                print(f"--- Episode {i_episode} Finished. Total steps: {t+1} ---")
                break
        
        # --- Add detailed episode summary ---
        total_requests_in_episode = t + 1
        acceptance_rate = (accepted_count / total_requests_in_episode) * 100 if total_requests_in_episode > 0 else 0
        
        # Calculate reward statistics
        reward_mean = np.mean(step_rewards) if step_rewards else 0
        reward_std = np.std(step_rewards) if step_rewards else 0
        reward_min = np.min(step_rewards) if step_rewards else 0
        reward_max = np.max(step_rewards) if step_rewards else 0
        
        print(f"  [Episode {i_episode} Summary]")
        print(f"    - Total Reward: {episode_reward:.2f}")
        print(f"    - Acceptance Rate: {accepted_count}/{total_requests_in_episode} ({acceptance_rate:.2f}%)")
        print(f"    - Agent Actions: Accept={action_distribution[1]}, Reject={action_distribution[0]}")
        print(f"    - Feasible Rejected: {feasible_rejected} (agent chose reject despite feasibility)")
        print(f"    - Reward Stats: Mean={reward_mean:.2f}, Std={reward_std:.2f}, Min={reward_min:.2f}, Max={reward_max:.2f}")
        
        # Append logs for this episode
        training_logs.append({
            'episode': i_episode,
            'total_reward': episode_reward,
            'acceptance_rate': acceptance_rate,
            'avg_length': t + 1,
            # --- NEW: Add detailed learning metrics ---
            'reward_mean': reward_mean,
            'reward_std': reward_std,
            'reward_min': reward_min,
            'reward_max': reward_max,
            'action_accept': action_distribution[1],
            'action_reject': action_distribution[0],
            'feasible_rejected': feasible_rejected,
            'served_count': accepted_count
        })

        avg_length += (t + 1) # Corrected from t
        
        # stop training if avg_reward > solved_reward
        if running_reward > (log_interval*solved_reward):
            print("########## Solved! ##########")
            torch.save(ppo.policy.state_dict(), './PPO_{}.pth'.format(env_name))
            break
        
        # logging
        if i_episode % log_interval == 0:
            avg_length = int(avg_length/log_interval)
            running_reward = int((running_reward/log_interval))
            
            print('Episode {} \t Avg length: {} \t Avg reward: {}'.format(i_episode, avg_length, running_reward))
            
            # --- NEW: Print constraint diagnostics every 10 episodes ---
            print("\n[Diagnostic Check - Episode {}]".format(i_episode))
            env.print_rejection_diagnostics()
            
            running_reward = 0
            avg_length = 0

    # --- NEW: Save the trained model at the end of training ---
    model_filename = 'PPO_DVRP_latest.pth'
    torch.save(ppo.policy.state_dict(), model_filename)
    print(f"\n[Model Saved] Trained model saved to {model_filename}")

    # --- 4. 训练结束后，评估并可视化最终的智能体 ---
    evaluation_results = evaluate_agent(ppo, env, dynamic_requests, initial_ga_plan, problem_data)
    visualize_rl_results(evaluation_results, problem_data)
    visualize_ga_vs_rl_comparison(initial_ga_plan, evaluation_results, problem_data)
    # analyze_rl_performance is now redundant, its logic is integrated into the summary report
    # financial_summary = analyze_rl_performance(evaluation_results, problem_data, config)
    system_wide_summary = generate_final_summary_report(evaluation_results, problem_data, initial_ga_plan, config)
    
    # --- NEW: Save the final summary dictionary to a file for comparison plotting ---
    with open("rl_summary_results.json", "w") as f:
        json.dump(system_wide_summary, f, indent=4)
    print("\n[Notification] Final RL summary results saved to rl_summary_results.json")

    # --- 5. 输出最终的简洁摘要 ---
    print("\n\n==========================================")
    print("===         Hybrid System Summary        ===")
    print("==========================================")
    
    total_reqs = evaluation_results.get('total_requests', 'N/A')
    accepted_reqs = evaluation_results.get('assigned_count', 'N/A')
    
    print(f"Total Dynamic Requests: {total_reqs}")
    print(f"Accepted Dynamic Requests: {accepted_reqs}")
    
    # The detailed financial summary is now the main report, we only need the total profit here
    # if financial_summary:
    #     profit = financial_summary.get('profit', 'N/A')
    #     if isinstance(profit, (int, float)):
    #          print(f"Total Profit from Dynamic Requests: {profit:.2f}")
    #     else:
    #          print(f"Total Profit from Dynamic Requests: {profit}")

    if system_wide_summary:
        total_profit = system_wide_summary.get('total_profit', 'N/A')
        if isinstance(total_profit, (int, float)):
            print(f"Total Profit (GA + RL): {total_profit:.2f}")
        else:
            print(f"Total Profit (GA + RL): {total_profit}")

    print("==========================================")
    
    return system_wide_summary


if __name__ == '__main__':
    # Add a list to store training logs
    training_logs = []
    
    main(training_logs) # <-- Pass list to main

    # After main finishes, save the logs to a CSV
    if training_logs:
        log_df = pd.DataFrame(training_logs)
        log_df.to_csv("training_log.csv", index=False)
        print("\n[Notification] Training logs saved to training_log.csv")

        # --- NEW: Automatically generate plots ---
        print("\n--- Automatically generating final plots ---")
        plot_training_curves()
        plot_learning_diagnostics()  # Shows learning despite constraint ceiling
        plot_system_comparison()
        print("--- All plots generated successfully. ---") 