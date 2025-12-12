import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import random
from datetime import datetime, timedelta # <-- NEW IMPORT
from ppo_utils import load_network_graph, calculate_route_cost, check_constraints
from rl_request_generator import generate_rl_requests_and_visualize
from pricing_model import calculate_tiered_fare # <-- 1. 导入定价模型

class DvrpEnv(gym.Env):
    """
    动态车辆路径问题 (DVRP) 的自定义强化学习环境.
    """
    def __init__(self, num_vehicles=10, capacity=15, peak_rate=200, base_rate=50, graph=None,
                 max_route_duration_hours=3.5,
                 # --- 与分析文件对齐的成本参数 ---
                 op_cost_per_km=4.0,       # 每公里车辆运营成本 (来自 optimal_vehicle_finder.py)
                 passenger_time_value=0.6, # 乘客每分钟的时间价值 (来自 ga_test.py)
                 # --- 奖励函数权重 ---
                 w_fare=1.0,               # 票价收入的权重 (Realism: 1.0)
                 w_op_cost=1.0,            # 运营成本的权重 (Realism: 1.0)
                 w_time_cost=0.1,          # 乘客时间成本的权重 (Service Quality penalty)
                 # --- PURE PROFIT SIGNAL (No Reward Shaping) ---
                 w_service_reward=0.0,      # NO bonuses - pure marginal profit only
                 w_acceptance_bonus=0.0,    # NO bonuses - pure marginal profit only
                 w_rejection_penalty=0.0,   # NO penalties - pure marginal profit only
                 # Agent receives reward = marginal_profit only
                 # Accept if marginal_profit > 0, Reject if marginal_profit < 0
                 # Pure economic optimization
                 ):
        super(DvrpEnv, self).__init__()

        # 加载路网,如果提供了就用提供的,否则就加载默认的
        if graph:
            self.graph = graph
            self.node_positions = {n: n for n in self.graph.nodes()}
        else:
            self.graph, self.node_positions = load_network_graph()
        
        # 保存订单生成参数
        self.peak_rate = peak_rate
        self.base_rate = base_rate
        
        # 保存成本和奖励权重参数
        self.op_cost_per_km = op_cost_per_km
        self.passenger_time_value = passenger_time_value
        self.w_fare = w_fare
        self.w_op_cost = w_op_cost
        self.w_time_cost = w_time_cost
        self.w_service_reward = w_service_reward
        self.w_acceptance_bonus = w_acceptance_bonus
        self.w_rejection_penalty = w_rejection_penalty
        
        # 环境参数
        self.num_vehicles = num_vehicles
        self.vehicle_capacity = capacity
        self.max_route_duration_minutes = max_route_duration_hours * 60 # <-- NEW
        
        # 定义动作空间: 0代表拒绝, 1代表接受
        self.action_space = spaces.Discrete(2)
        
        # 定义状态空间 (简化版)
        # 为了简化, 我们将状态表示为一个固定长度的向量, 包含:
        # 1. 新请求的信息 (pickup_x, pickup_y, dropoff_x, dropoff_y, price)
        # 2. 每辆车的信息 (current_pos_x, current_pos_y, load, remaining_route_cost)
        # 状态空间的维度 = 5 (request) + num_vehicles * 4 (vehicles)
        state_dim = 5 + self.num_vehicles * 4
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(state_dim,), dtype=np.float32)

        # 在 reset 中初始化
        self.vehicles = []
        self.current_request = None
        self.request_iterator = None
        self.current_time = 0.0
        self.requests_df = None # 将在 reset 中创建
        self.problem_data = None # 将在 reset 中设置
        self.completed_requests = [] # 新增：用于跟踪已完成的请求
        self.ga_schedules = None # <-- NEW: To store pre-computed GA schedules
        self.time_matrix = None # <-- NEW: For performance
        self.dist_matrix = None # <-- NEW: For performance
        
        # --- NEW: Diagnostic Counters ---
        self.rejection_reasons = {
            "no_candidates_time_reach": 0, # No vehicle could reach pickup in 30 mins
            "no_candidates_capacity": 0,   # Vehicle could reach but was full
            "constraint_duration": 0,      # Reachable/Space ok, but route too long (max hours)
            "constraint_other": 0,         # Other constraint failures
            "agent_rejected": 0            # Feasible, but agent chose to reject (should be 0 with high bias)
        }

    def reset(self, dynamic_requests_list, initial_ga_plan=None, problem_data=None):
        """
        重置环境。现在可以接收一个由GA预先计算好的初始路线方案。
        
        Args:
            dynamic_requests_list (list): 需要RL动态分配的新请求列表。
            initial_ga_plan (dict, optional): 一个字典，包含车辆的初始路线方案。
            problem_data (dict, optional): 从GA阶段加载的包含矩阵和图的核心数据。
        """
        # --- 0. 保存 problem_data ---
        if problem_data is None:
            raise ValueError("`problem_data` must be provided to the environment.")
        self.problem_data = problem_data
        self.completed_requests = [] # 重置时清空
        
        # --- Reset rejection counters ---
        self.rejection_reasons = {
            "no_candidates_time_reach": 0,
            "no_candidates_capacity": 0,
            "constraint_duration": 0,
            "constraint_other": 0,
            "agent_rejected": 0
        }

        # --- NEW: Cache cost matrices for massive performance boost ---
        self.time_matrix = self.problem_data.get('time_matrix')
        self.dist_matrix = self.problem_data.get('distance_matrix')
        if self.time_matrix is None or self.dist_matrix is None:
            raise ValueError("Cost matrices ('time_matrix', 'distance_matrix') must be in problem_data.")

        # --- NEW: 0b. 保存GA计算的车辆时刻表 ---
        self.ga_schedules = self.problem_data.get('ga_schedules')
        if self.ga_schedules is None:
            print("[Warning] GA schedules not found in problem_data. Candidate finding will be disabled.")

        # --- 1. 处理需要动态分配的请求 ---
        self.pending_requests = sorted(dynamic_requests_list, key=lambda r: r['expected_pickup_time'])
        
        # --- 2. 初始化车辆 ---
        self.vehicles = []
        depot_node = self.problem_data['depots'][0] if self.problem_data['depots'] else (0,0) # Use a real depot
        if initial_ga_plan:
            print("[RL Env] 正在根据GA的初始方案初始化车辆...")
            # (这是一个简化版，完整的实现需要重建详细的路线和负载)
            for i in range(self.num_vehicles):
                # 从 problem_data 获取车辆的家 depot
                vehicle_home_depot = self.problem_data['vehicles'][i]['home_depot']
                
                # --- NEW: Correctly initialize the route from the GA schedule ---
                ga_schedule = self.ga_schedules.get(i, [])
                # The trajectory is the sequence of nodes from the schedule
                route = [step[0] for step in ga_schedule] if ga_schedule else [vehicle_home_depot]
                load = 0
                
                # 基于GA计划中的请求数量来粗略估计负载
                ga_req_indices = initial_ga_plan[i]
                if ga_req_indices:
                    # 更准确地计算负载: 累加乘客数量
                    load = sum(self.problem_data['requests'][req_idx]['pax'] for req_idx in ga_req_indices)
                
                self.vehicles.append({
                    'id': i, 
                    'capacity': self.vehicle_capacity, 
                    'position': vehicle_home_depot, # 初始位置是它的家
                    'route': route, 
                    'passengers': [], 
                    'load': load
                })
        else:
            # 否则，按常规方式初始化
            for i in range(self.num_vehicles):
                self.vehicles.append({
                    'id': i, 'capacity': self.vehicle_capacity, 'position': depot_node,
                    'route': [depot_node], 'passengers': [], 'load': 0
                })

        # --- 3. 获取第一个动态请求并设置初始状态 ---
        self._get_next_request()
        
        return self._get_observation()

    def _get_next_request(self):
        """
        从列表中获取下一个乘客请求.
        """
        if self.pending_requests:
            self.current_request = self.pending_requests.pop(0)
            self.current_time = (
                pd.to_datetime(self.current_request['expected_pickup_time']).hour * 60 +
                pd.to_datetime(self.current_request['expected_pickup_time']).minute
            )
        else:
            self.current_request = None # 表示没有更多请求了

    def _get_observation(self):
        """
        根据当前环境状态构建观测向量.
        """
        if self.current_request is None:
            # 如果没有请求了, 返回一个零向量
            return np.zeros(self.observation_space.shape)
            
        obs = []
        # 1. 请求信息 - 直接使用处理好的p_node和d_node
        pickup_node = self.current_request['p_node']
        dropoff_node = self.current_request['d_node']

        # 确保节点在node_positions中
        if pickup_node not in self.node_positions or dropoff_node not in self.node_positions:
             raise KeyError(f"Node not found in node_positions. Pickup: {pickup_node}, Dropoff: {dropoff_node}")

        obs.extend(self.node_positions[pickup_node])
        obs.extend(self.node_positions[dropoff_node])
        obs.append(self.current_request['price'])

        # 2. 车辆信息
        for vehicle in self.vehicles:
            obs.extend(self.node_positions[vehicle['position']])
            obs.append(vehicle['load'])
            # OPTIMIZATION: Pass time_matrix for fast cost calculation
            remaining_cost = calculate_route_cost(self.graph, vehicle['route'], matrix=self.time_matrix)
            obs.append(remaining_cost)

        return np.array(obs, dtype=np.float32)

    def step(self, action):
        """
        (REWRITTEN FOR HYBRID HEURISTIC/RL APPROACH)
        Executes a decision based on a baseline heuristic policy, which the RL agent
        can choose to follow or override.
        
        action: 0 (Reject), 1 (Accept)
        """
        if self.current_request is None:
            return self._get_observation(), 0, True, {}

        reward = 0
        done = False
        info = {}
        
        req = self.current_request

        # --- 1. Find the best possible assignment (baseline heuristic) ---
        candidate_vehicles = self._find_candidate_vehicles(req)
        
        best_vehicle_id = -1
        best_reward = -float('inf')
        best_details = None

        if candidate_vehicles:
            for v_id in candidate_vehicles:
                vehicle = self.vehicles[v_id]
                route, time, dist = self._find_best_insertion(vehicle['route'], req['p_node'], req['d_node'])

                # OPTIMIZATION: Pass time_matrix to check_constraints
                if route and check_constraints(vehicle, req, route, self.current_time, self.graph, self.max_route_duration_minutes, time_matrix=self.time_matrix):
                    fare = req['price']
                    op_cost = dist * self.op_cost_per_km
                    time_cost = time * vehicle['load'] * self.passenger_time_value
                    
                    profit = self.w_fare * fare - self.w_op_cost * op_cost - self.w_time_cost * time_cost
                    
                    # SIMPLIFIED: Clear reward signal
                    # Always give service reward for accepting feasible requests
                    # Profit provides differentiation between good/bad accepts
                    potential_reward = profit + self.w_service_reward + self.w_acceptance_bonus
                    
                    if potential_reward > best_reward:
                        best_reward = potential_reward
                        best_vehicle_id = v_id
                        best_details = (route, req)

        # --- 2. Determine Final Action based on Agent's choice and feasibility ---
        # If no valid vehicle was found, the action MUST be reject.
        # Otherwise, respect the agent's action.
        if best_vehicle_id == -1:
            final_action_is_accept = False
            # Track why no feasible vehicle was found
            if not candidate_vehicles:
                # Check if it's time/capacity constraint
                has_time_candidate = False
                has_capacity_issue = False
                for v_idx in range(self.num_vehicles):
                    state_at_check_time = self._get_vehicle_state_at_time(v_idx, self.current_time - 30)
                    pos = state_at_check_time['position']
                    load = state_at_check_time['load']
                    time_to_pickup = calculate_route_cost(self.graph, [pos, req['p_node']], attribute='weight', matrix=self.time_matrix)
                    if time_to_pickup <= 30:
                        has_time_candidate = True
                        if load + 1 > self.vehicle_capacity:
                            has_capacity_issue = True
                
                if not has_time_candidate:
                    self.rejection_reasons['no_candidates_time_reach'] += 1
                elif has_capacity_issue:
                    self.rejection_reasons['no_candidates_capacity'] += 1
            else:
                # Had candidates but constraints failed
                self.rejection_reasons['constraint_duration'] += 1
        else:
            final_action_is_accept = (action == 1) # Action 1 is "Accept"
            if not final_action_is_accept:
                self.rejection_reasons['agent_rejected'] += 1

        # --- 3. Execute the Final Action and Calculate Reward ---
        if final_action_is_accept:
            # This implies a valid assignment was found and the agent chose to accept.
            reward = best_reward
            info['assigned_vehicle'] = best_vehicle_id
            
            # Update the chosen vehicle's state
            vehicle = self.vehicles[best_vehicle_id]
            route, assigned_req = best_details
            vehicle['route'] = route
            vehicle['passengers'].append(assigned_req)
            vehicle['load'] += assigned_req.get('pax', 1)
        else: # Reject (either forced or by agent's choice)
            # Apply penalty if rejection was agent's choice (feasible but rejected)
            if best_vehicle_id != -1:
                reward = self.w_rejection_penalty  # Agent rejected a feasible request
            else:
                reward = 0  # No feasible vehicle, no penalty
            info['assigned_vehicle'] = -1
            
        # --- Update simulation state ---
        self._get_next_request()
        if self.current_request is None:
            done = True

        return self._get_observation(), reward, done, info

    def _find_best_insertion(self, current_route, p_node, d_node):
        """
        (REWRITTEN FOR PERFORMANCE)
        Finds the best insertion for a new pickup and dropoff node into an existing route
        by calculating the change in cost (detour) using pre-computed matrices.
        This is much faster than recalculating the entire route cost each time.
        """
        best_route = None
        min_time_increase = float('inf')
        best_dist_increase = float('inf')

        # If the route is empty, the new route is just depot -> pickup -> dropoff
        if not current_route or len(current_route) < 2:
            # Assumes the route starts at a depot, which should be the case.
            depot = self.problem_data['depots'][0]
            new_route = [depot, p_node, d_node]
            
            time_increase = self.time_matrix[depot][p_node] + self.time_matrix[p_node][d_node]
            dist_increase = self.dist_matrix[depot][p_node] + self.dist_matrix[p_node][d_node]

            return new_route, time_increase, dist_increase

        # Iterate through all possible insertion points for the pickup node
        for i in range(len(current_route)):
            # Try to insert pickup_node after route[i]
            u1 = current_route[i]
            v1 = current_route[i+1] if i + 1 < len(current_route) else u1 # Handle end of route

            # Iterate through all subsequent insertion points for the dropoff node
            for j in range(i, len(current_route)):
                # Try to insert dropoff_node after route[j] (or after pickup node if j=i)
                temp_node = p_node if i == j else current_route[j]
                u2 = temp_node
                v2 = current_route[j+1] if j + 1 < len(current_route) else u2

                # --- Calculate time increase (detour) ---
                # Original segments: (u1 -> v1) and (u2 -> v2)
                # New segments: (u1 -> p_node -> v1) and (u2 -> d_node -> v2)
                
                time_increase = -self.time_matrix[u1][v1] + self.time_matrix[u1][p_node] + self.time_matrix[p_node][v1]
                
                # If pickup and dropoff are inserted in the same segment
                if u1 == u2:
                    time_increase = -self.time_matrix[u1][v1] + self.time_matrix[u1][p_node] + self.time_matrix[p_node][d_node] + self.time_matrix[d_node][v1]
                else: # Inserted in different segments
                    time_increase = (-self.time_matrix[u1][v1] - self.time_matrix[u2][v2] +
                                   self.time_matrix[u1][p_node] + self.time_matrix[p_node][v1] +
                                   self.time_matrix[u2][d_node] + self.time_matrix[d_node][v2])

                if time_increase < min_time_increase:
                    min_time_increase = time_increase
                    
                    # --- Calculate corresponding distance increase ---
                    if u1 == u2:
                        dist_increase = -self.dist_matrix[u1][v1] + self.dist_matrix[u1][p_node] + self.dist_matrix[p_node][d_node] + self.dist_matrix[d_node][v1]
                    else:
                        dist_increase = (-self.dist_matrix[u1][v1] - self.dist_matrix[u2][v2] +
                                       self.dist_matrix[u1][p_node] + self.dist_matrix[p_node][v1] +
                                       self.dist_matrix[u2][d_node] + self.dist_matrix[d_node][v2])
                    best_dist_increase = dist_increase

                    # --- Construct the best route ---
                    new_route = current_route[:i+1] + [p_node] + current_route[i+1:]
                    # Find insertion for dropoff in the new temp route
                    d_insert_pos = new_route.index(v1) if u1==u2 else new_route.index(v2)
                    new_route = new_route[:d_insert_pos] + [d_node] + new_route[d_insert_pos:]
                    best_route = new_route

        return best_route, min_time_increase, best_dist_increase

    def _get_vehicle_state_at_time(self, vehicle_id, time_t):
        """
        根据预先计算的GA时刻表，估算车辆在特定时间的状态（位置和负载）。
        """
        if self.ga_schedules is None or vehicle_id not in self.ga_schedules:
            # 如果没有时刻表，返回车辆的初始状态
            vehicle = self.vehicles[vehicle_id]
            return {'position': vehicle['position'], 'load': vehicle['load']}

        schedule = self.ga_schedules[vehicle_id]
        
        # 如果请求时间早于计划开始时间，则车辆在车库
        if not schedule or schedule[0][1] is None:
             # --- FIX: Handle empty schedule for idle vehicles ---
             return {'position': self.vehicles[vehicle_id]['position'], 'load': 0}

        # --- FIX: Convert schedule's datetime object to minutes for comparison ---
        schedule_start_time_obj = schedule[0][1]
        schedule_start_time_minutes = schedule_start_time_obj.hour * 60 + schedule_start_time_obj.minute

        if time_t < schedule_start_time_minutes:
            return {'position': schedule[0][0], 'load': 0}

        # 遍历时刻表找到车辆所在的路段
        for i in range(len(schedule) - 1):
            start_node, start_time_obj, start_load = schedule[i]
            end_node, end_time_obj, _ = schedule[i+1]

            # --- FIX: Convert datetimes to minutes for comparison ---
            if start_time_obj is None or end_time_obj is None:
                continue # Skip corrupted schedule entries
            
            start_time_minutes = start_time_obj.hour * 60 + start_time_obj.minute
            end_time_minutes = end_time_obj.hour * 60 + end_time_obj.minute

            if start_time_minutes <= time_t < end_time_minutes:
                # 为简单起见，我们假设车辆在路段的起点
                # 一个更复杂的模型可以根据时间插值位置
                return {'position': start_node, 'load': start_load}

        # 如果时间超出了整个计划，则车辆在最后一个已知位置
        last_node, _, last_load = schedule[-1]
        return {'position': last_node, 'load': last_load}

    def _find_candidate_vehicles(self, request):
        """
        根据时间和空间约束，为新请求找到一组候选车辆。
        """
        if self.ga_schedules is None:
            # 如果没有时刻表，所有车辆都是候选
            return list(range(self.num_vehicles))

        candidates = []
        try:
            # 确保时间字符串是可解析的
            pickup_time = pd.to_datetime(request['expected_pickup_time'])
        except (ValueError, TypeError):
             # 如果时间格式无效，则返回所有车辆
            return list(range(self.num_vehicles))

        check_time = pickup_time - timedelta(minutes=30)
        
        # Convert the datetime object to total minutes from midnight for comparison
        check_time_minutes = check_time.hour * 60 + check_time.minute

        for v_idx in range(self.num_vehicles):
            state_at_check_time = self._get_vehicle_state_at_time(v_idx, check_time_minutes)
            pos = state_at_check_time['position']
            load = state_at_check_time['load']
            
            # 计算从估算位置到新请求上车点的时间
            time_to_pickup = calculate_route_cost(self.graph, [pos, request['p_node']], attribute='weight', matrix=self.time_matrix)
            
            # 检查约束
            time_is_feasible = (time_to_pickup <= 30) # 必须在30分钟内到达
            capacity_is_feasible = (load + 1 <= self.vehicle_capacity) # 必须有足够容量

            if time_is_feasible and capacity_is_feasible:
                candidates.append(v_idx)
                
        return candidates

    def print_rejection_diagnostics(self):
        """
        Print a detailed breakdown of why requests were rejected.
        """
        total_rejections = sum(self.rejection_reasons.values())
        if total_rejections == 0:
            print("\n[Rejection Diagnostics] No rejections occurred!")
            return
            
        print("\n" + "="*50)
        print("--- Rejection Diagnostics ---")
        print("="*50)
        print(f"Total Rejections: {total_rejections}")
        print(f"  - No vehicle could reach in 30 mins: {self.rejection_reasons['no_candidates_time_reach']} ({100*self.rejection_reasons['no_candidates_time_reach']/total_rejections:.1f}%)")
        print(f"  - Vehicles at capacity: {self.rejection_reasons['no_candidates_capacity']} ({100*self.rejection_reasons['no_candidates_capacity']/total_rejections:.1f}%)")
        print(f"  - Route duration too long: {self.rejection_reasons['constraint_duration']} ({100*self.rejection_reasons['constraint_duration']/total_rejections:.1f}%)")
        print(f"  - Other constraint failures: {self.rejection_reasons['constraint_other']} ({100*self.rejection_reasons['constraint_other']/total_rejections:.1f}%)")
        print(f"  - Agent chose to reject: {self.rejection_reasons['agent_rejected']} ({100*self.rejection_reasons['agent_rejected']/total_rejections:.1f}%)")
        print("="*50 + "\n")

    def render(self, mode='human'):
        pass # 可选: 用于可视化环境状态

    def seed(self, seed=None):
        """
        设置环境的随机种子.
        """
        np.random.seed(seed)
        random.seed(seed)
        return [seed]

if __name__ == '__main__':
    # 测试环境
    env = DvrpEnv(num_vehicles=5)
    obs = env.reset()
    print("Initial observation shape:", obs.shape)
    
    action = env.action_space.sample() # 随机采样一个动作
    obs, reward, done, info = env.step(action)
    
    print(f"Action taken: {action}")
    print(f"Reward: {reward}")
    print(f"Done: {done}")
    print("Next observation shape:", obs.shape) 