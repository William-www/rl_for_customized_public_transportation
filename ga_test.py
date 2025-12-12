import random
import numpy as np
import datetime
import networkx as nx
from random_generator import PassengerDemandGenerator
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
import pandas as pd
from create_csv import DISTANCE_PER_EDGE_KM
import pickle
import config  # <-- Import the new config file

# ==============================================================================
#  Problem & GA Parameters (Now loaded from config.py)
# ==============================================================================

# --- Problem Parameters (can be tuned in config.py) ---
N_VEHICLES = config.N_VEHICLES
VEHICLE_CAPACITY = config.VEHICLE_CAPACITY
LATEST_PICKUP_DELAY_MINS = config.LATEST_PICKUP_DELAY_MINS
DEPOT_NODE = config.DEPOT_NODE
MAX_VEHICLE_ROUTE_DURATION_HOURS = config.MAX_VEHICLE_ROUTE_DURATION_HOURS

# --- Demand Generation Parameters (Gaussian Model) ---
BASE_RATE = config.BASE_RATE
PEAK_RATE = config.PEAK_RATE
MORNING_PEAK_HOUR = config.MORNING_PEAK_HOUR
EVENING_PEAK_HOUR = config.EVENING_PEAK_HOUR
PEAK_WIDTH = config.PEAK_WIDTH
OUTSKIRTS_PICKUP_RATIO = config.OUTSKIRTS_PICKUP_RATIO
SIMULATION_START_HOUR = config.SIMULATION_START_HOUR
SIMULATION_DURATION_HOURS = config.SIMULATION_DURATION_HOURS


# --- NEW Objective Function Parameters (from image) ---
# L_REF and T_REF will now be calculated dynamically based on the dataset.
AVERAGE_SPEED_KMH = config.AVERAGE_SPEED_KMH
# Weight for excess travel distance, corresponds to lambda_l in the image
W_EXCESS_DISTANCE = config.W_EXCESS_DISTANCE

# --- Objective Function Weights (from problem description) ---
W_WAIT = config.W_WAIT
W_RIDE = config.W_RIDE
W_LATE = config.W_LATE
W_EMPTY = config.W_EMPTY
W_SHARING_REWARD = config.W_SHARING_REWARD
W_SKIP = config.W_SKIP


# --- Genetic Algorithm Parameters ---
POPULATION_SIZE = config.POPULATION_SIZE
N_GENERATIONS = config.N_GENERATIONS
MUTATION_RATE = config.MUTATION_RATE
TOURNAMENT_SIZE = config.TOURNAMENT_SIZE
ELITISM_COUNT = config.ELITISM_COUNT

# --- Depot parameters ---
N_DEPOTS = config.N_DEPOTS

# --- Global Data Structures ---
problem_data = {}

def _find_closest_edge(point, G):
    """Finds the edge in graph G that a point lies on."""
    # Ensure point is a numpy array for vector operations
    point_arr = np.array(point)

    for u, v in G.edges():
        # Using numpy for vectorized distance calculations
        dist_u = np.linalg.norm(point_arr - np.array(u))
        dist_v = np.linalg.norm(point_arr - np.array(v))
        dist_uv = np.linalg.norm(np.array(u) - np.array(v))
        
        # Check if the point lies on the line segment defined by u and v
        if np.isclose(dist_u + dist_v, dist_uv):
            return (u, v)
            
    return None

def _augment_graph_with_points(base_graph, points_to_add):
    """
    Augments the graph by adding new nodes for points that lie on existing edges.
    This is necessary for routing when pickup/dropoff points are not on grid intersections.
    """
    augmented_G = base_graph.copy()
    
    new_points = [p for p in points_to_add if p not in base_graph.nodes()]
    
    points_on_edges = {} 
    
    for p in new_points:
        edge = _find_closest_edge(p, base_graph)
        if edge:
            sorted_edge = tuple(sorted(edge))
            if sorted_edge not in points_on_edges:
                points_on_edges[sorted_edge] = []
            points_on_edges[sorted_edge].append(p)
        
    for edge, points in points_on_edges.items():
        u, v = edge
        
        points.sort(key=lambda p: np.linalg.norm(np.array(p) - np.array(u)))
        
        path_nodes = [u] + points + [v]
        
        original_length = base_graph.edges[u,v]['length']
        original_weight = base_graph.edges[u,v]['weight']
        dist_uv = np.linalg.norm(np.array(u) - np.array(v))

        if augmented_G.has_edge(u,v):
            augmented_G.remove_edge(u,v)
            
        for i in range(len(path_nodes) - 1):
            start_node = path_nodes[i]
            end_node = path_nodes[i+1]
            
            dist_segment = np.linalg.norm(np.array(end_node) - np.array(start_node))
            
            if not np.isclose(dist_uv, 0):
                ratio = dist_segment / dist_uv
                augmented_G.add_edge(start_node, end_node,
                                     length=(ratio * original_length),
                                     weight=(ratio * original_weight))

    return augmented_G, set(augmented_G.nodes())

def _snap_point_to_graph(point, G):
    """Finds the closest point on the graph G (nodes or edges) to a given point."""
    min_dist_sq = float('inf')
    snapped_point = None
    point_arr = np.array(point)

    # First, find the closest node
    for node in G.nodes():
        dist_sq = np.sum((point_arr - np.array(node))**2)
        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
            snapped_point = node

    # Then, check for closer projections on edges
    for u, v in G.edges():
        u_arr, v_arr = np.array(u), np.array(v)
        line_vec = v_arr - u_arr
        p_vec = point_arr - u_arr
        
        line_len_sq = np.dot(line_vec, line_vec)
        if np.isclose(line_len_sq, 0):
            continue

        t = np.dot(p_vec, line_vec) / line_len_sq
        
        if 0 < t < 1: # Only consider projections strictly between nodes
            projection = u_arr + t * line_vec
            dist_sq = np.sum((point_arr - projection)**2)
            if dist_sq < min_dist_sq:
                min_dist_sq = dist_sq
                snapped_point = tuple(projection)
                
    return snapped_point

def group_requests(requests, base_graph, 
                   pickup_eps=0.6, pickup_min_samples=2, time_weight=0.1,
                   dropoff_eps=0.3, dropoff_min_samples=2):
    """
    Groups nearby requests using DBSCAN clustering.
    First, it performs spatio-temporal clustering on pickup locations.
    Second, it performs spatial-only clustering on dropoff locations.
    
    Args:
        requests: The list of raw request dictionaries.
        base_graph: The base grid network for snapping centroids.
        pickup_eps: The maximum spatio-temporal distance for pickup clustering.
        pickup_min_samples: The number of samples for a pickup point to be a core point.
        time_weight: Factor to scale time difference for pickup clustering.
        dropoff_eps: The maximum spatial distance for dropoff clustering.
        dropoff_min_samples: The number of samples for a dropoff point to be a core point.

    Returns:
        - A new list of requests with pickup and dropoff locations adjusted for clusters.
        - A list of pickup rendezvous points (centroids of pickup clusters).
        - A list of dropoff rendezvous points (centroids of dropoff clusters).
    """
    if not requests:
        return [], [], []

    modified_requests = [r.copy() for r in requests] # Start with a deep copy
    
    # --- Part 1: Spatio-temporal clustering for pickups ---
    pickup_rendezvous_points = []
    if len(requests) >= pickup_min_samples:
        print(f"[Request Grouping] Starting spatio-temporal grouping on {len(requests)} pickup requests (eps={pickup_eps}, min_samples={pickup_min_samples}, time_weight={time_weight})...")
        
        requests_with_datetime = []
        for r in modified_requests:
            # This modification is safe because modified_requests is a deep copy
            r['e_d_dt'] = datetime.datetime.strptime(r['expected_pickup_time'], "%Y-%m-%d %H:%M:%S")
            requests_with_datetime.append(r)

        sim_start_time = min(r['e_d_dt'] for r in requests_with_datetime)
        
        features = np.array([
            [r["pickup_coords"][0], r["pickup_coords"][1], ((r['e_d_dt'] - sim_start_time).total_seconds() / 60.0) * time_weight]
            for r in requests_with_datetime
        ])
        
        db_pickup = DBSCAN(eps=pickup_eps, min_samples=pickup_min_samples).fit(features)
        pickup_labels = db_pickup.labels_
        
        n_pickup_clusters = len(set(pickup_labels)) - (1 if -1 in pickup_labels else 0)
        n_pickup_noise = np.sum(pickup_labels == -1)
        print(f"[Request Grouping] Found {n_pickup_clusters} pickup clusters and {n_pickup_noise} noise points.")
        
        if n_pickup_clusters > 0:
            pickup_coords = np.array([r["pickup_coords"] for r in modified_requests])
            for cluster_id in range(n_pickup_clusters):
                cluster_indices = np.where(pickup_labels == cluster_id)[0]
                if len(cluster_indices) > 0:
                    centroid = np.mean(pickup_coords[cluster_indices], axis=0)
                    snapped_centroid = _snap_point_to_graph(tuple(centroid), base_graph)
                    pickup_rendezvous_points.append(snapped_centroid)
                    
                    for idx in cluster_indices:
                        modified_requests[idx]["pickup_coords"] = snapped_centroid
                        modified_requests[idx]["p_node"] = snapped_centroid

    # --- Part 2: Spatial clustering for dropoffs ---
    dropoff_rendezvous_points = []
    if len(modified_requests) >= dropoff_min_samples:
        print(f"[Request Grouping] Starting spatial grouping on {len(modified_requests)} dropoff locations (eps={dropoff_eps}, min_samples={dropoff_min_samples})...")
        
        dropoff_coords = np.array([r["dropoff_coords"] for r in modified_requests])
        db_dropoff = DBSCAN(eps=dropoff_eps, min_samples=dropoff_min_samples).fit(dropoff_coords)
        dropoff_labels = db_dropoff.labels_
        
        n_dropoff_clusters = len(set(dropoff_labels)) - (1 if -1 in dropoff_labels else 0)
        n_dropoff_noise = np.sum(dropoff_labels == -1)
        print(f"[Request Grouping] Found {n_dropoff_clusters} dropoff clusters and {n_dropoff_noise} noise points.")
        
        if n_dropoff_clusters > 0:
            for cluster_id in range(n_dropoff_clusters):
                cluster_indices = np.where(dropoff_labels == cluster_id)[0]
                if len(cluster_indices) > 0:
                    centroid = np.mean(dropoff_coords[cluster_indices], axis=0)
                    snapped_centroid = _snap_point_to_graph(tuple(centroid), base_graph)
                    dropoff_rendezvous_points.append(snapped_centroid)
                    
                    for idx in cluster_indices:
                        modified_requests[idx]["dropoff_coords"] = snapped_centroid
                        modified_requests[idx]["d_node"] = snapped_centroid

    return modified_requests, pickup_rendezvous_points, dropoff_rendezvous_points

def initialize_demand_and_grid(seed: int = 42):
    """Generates synthetic demand and the grid network. This part is independent of N_VEHICLES.
    Returns raw requests, grid graph, and intermediate K-Means results (depots, labels).
    """
    print("[Problem Data] Generating synthetic grid and demands...")
    gen = PassengerDemandGenerator(seed=seed)
    grid_graph = gen.G

    start_date = datetime.datetime(2024, 1, 1, SIMULATION_START_HOUR, 0, 0)
    end_date = start_date + datetime.timedelta(hours=SIMULATION_DURATION_HOURS)
    raw_requests = gen.generate_passenger_demands(
        start_date=start_date,
        end_date=end_date,
        base_rate=BASE_RATE,
        peak_rate=PEAK_RATE,
        morning_peak_hour=MORNING_PEAK_HOUR,
        evening_peak_hour=EVENING_PEAK_HOUR,
        peak_width=PEAK_WIDTH,
        outskirts_pickup_ratio=OUTSKIRTS_PICKUP_RATIO, # NEWLY ADDED
    )
    print(f"[Problem Data] Generated {len(raw_requests)} raw requests.")

    print("[Problem Data] Applying K-Means to derive depot locations...")
    pickup_coords = np.array([r["pickup_coords"] for r in raw_requests])
    if pickup_coords.shape[0] < N_DEPOTS:
        depots = [tuple(p) for p in pickup_coords]  # trivial if few demands
        while len(depots) < N_DEPOTS:
            depots.append(depots[-1])
        labels = np.zeros(len(raw_requests), dtype=int)
    else:
        km = KMeans(n_clusters=N_DEPOTS, random_state=seed, n_init=10).fit(pickup_coords)
        depots = []
        for c in km.cluster_centers_:
            snapped_node = (int(round(c[0])), int(round(c[1])))
            if snapped_node in grid_graph.nodes():
                depots.append(snapped_node)
            else:
                all_nodes = list(grid_graph.nodes())
                if all_nodes:
                    depots.append(min(all_nodes, key=lambda node: (node[0] - c[0])**2 + (node[1] - c[1])**2))
                else:
                    depots.append(DEPOT_NODE)
        labels = km.labels_
    print(f"[Problem Data] Derived {len(depots)} depot locations.")
    
    # Debug: Check for requests with same pickup and dropoff coordinates
    same_coords_requests = [r for r in raw_requests if r["pickup_coords"] == r["dropoff_coords"]]
    if same_coords_requests:
        print(f"[Debug] Found {len(same_coords_requests)} requests where pickup_coords == dropoff_coords. These will have ideal_distance = 0.")

    return raw_requests, grid_graph, depots, labels

def setup_vehicles_and_matrices(raw_requests, grid_graph, depots, labels, n_vehicles: int):
    """Sets up vehicles, converts requests, and pre-computes SP matrices.
    This part depends on the N_VEHICLES parameter.
    """
    global problem_data # Make sure we modify the global problem_data
    
    print("[Problem Data] Allocating vehicles across depots proportionally...")
    demand_per_depot = np.bincount(labels, minlength=N_DEPOTS)
    fleet_share = demand_per_depot / demand_per_depot.sum()

    vehicles = []
    vid = 0
    for d_idx, share in enumerate(fleet_share):
        n_v = max(1, int(round(n_vehicles * share)))
        for _ in range(n_v):
            vehicles.append({
                "id": vid,
                "capacity": VEHICLE_CAPACITY,
                "home_depot": depots[d_idx],
            })
            vid += 1
    if len(vehicles) > n_vehicles:
        vehicles = vehicles[:n_vehicles]
    while len(vehicles) < n_vehicles:
        max_d = int(np.argmax(demand_per_depot))
        vehicles.append({"id": vid, "capacity": VEHICLE_CAPACITY, "home_depot": depots[max_d]}); vid += 1
    print(f"[Problem Data] Allocated {len(vehicles)} vehicles.")

    print("[Problem Data] Converting requests and building node set...")
    requests = []
    points_to_include = set(depots)
    points_to_include.add(DEPOT_NODE)
    for r, lbl in zip(raw_requests, labels):
        e_d = datetime.datetime.strptime(r["expected_pickup_time"], "%Y-%m-%d %H:%M:%S")
        l_d = e_d + datetime.timedelta(minutes=LATEST_PICKUP_DELAY_MINS)

        p_node = r["pickup_coords"]
        d_node = r["dropoff_coords"]
        points_to_include.add(p_node)
        points_to_include.add(d_node)

        requests.append({
            "id": r["demand_id"],
            "p_node": p_node,
            "d_node": d_node,
            "pax": r["num_passengers"],
            "e_d": e_d,
            "l_d": l_d,
            "cluster": int(lbl),
        })
    print(f"[Problem Data] Converted {len(requests)} requests and identified {len(points_to_include)} unique points to include in graph.")

    print("[Problem Data] Augmenting grid graph with request-specific points...")
    augmented_G, node_set = _augment_graph_with_points(grid_graph, points_to_include)
    print(f"[Problem Data] Augmented graph created with {augmented_G.number_of_nodes()} nodes and {augmented_G.number_of_edges()} edges.")

    print("[Problem Data] Pre-computing shortest-path time/distance matrices (this may take a while if grid is large)...")
    node_list = list(node_set)
    node_to_idx = {n: i for i, n in enumerate(node_list)}

    sp_time = dict(nx.all_pairs_dijkstra_path_length(augmented_G, weight="weight"))
    sp_dist = dict(nx.all_pairs_dijkstra_path_length(augmented_G, weight="length"))
    sp_path = dict(nx.all_pairs_dijkstra_path(augmented_G, weight="weight"))
    print("[Problem Data] Shortest-path matrices pre-computed.")

    print("[Problem Data] Calculating L_ref and T_ref...")
    ideal_dists = [sp_dist[req["p_node"]][req["d_node"]] for req in requests]
    # Debug: Print ideal_dists to check their values
    print(f"[Debug - setup_vehicles_and_matrices] ideal_dists sample (first 5): {ideal_dists[:5]}")
    print(f"[Debug - setup_vehicles_and_matrices] All ideal_dists are zero: {all(d == 0 for d in ideal_dists)}")

    L_ref = float(np.mean(ideal_dists)) if ideal_dists else 10.0
    T_ref = L_ref / (AVERAGE_SPEED_KMH / 60.0)
    print(f"[Problem Data] L_ref={L_ref:.2f} km, T_ref={T_ref:.2f} min.")

    lambdas = {
        "l1": W_RIDE / W_WAIT,
        "l2": W_LATE / W_WAIT,
        "l3": W_EXCESS_DISTANCE / W_WAIT,
        "l4": W_SKIP / (W_WAIT * T_ref),
        "l5": W_EMPTY * L_ref / W_WAIT,
        "l6": W_SHARING_REWARD / W_WAIT, # NEW: Add the sharing reward lambda
    }

    problem_data.update({
        "requests": requests,
        "vehicles": vehicles,
        "node_list": node_list,
        "node_to_idx": node_to_idx,
        "time_matrix": sp_time,
        "distance_matrix": sp_dist,
        "path_matrix": sp_path,
        "L_ref": L_ref,
        "T_ref": T_ref,
        "lambdas": lambdas,
        "grid_graph": augmented_G,
        "depots": depots,
    })
    print(f"Loaded {len(requests)} requests, {len(vehicles)} vehicles across {N_DEPOTS} depots | L_ref={L_ref:.2f} km")

def load_problem_data(seed: int = 42, n_vehicles: int = N_VEHICLES):
    """Deprecated: Use initialize_demand_and_grid and setup_vehicles_and_matrices instead.
    This function is kept for backward compatibility.
    """
    raw_requests, grid_graph, depots, labels = initialize_demand_and_grid(seed)
    setup_vehicles_and_matrices(raw_requests, grid_graph, depots, labels, n_vehicles)

# ==============================================================================
#  Helper functions for matrix lookup
# ==============================================================================

def get_time_between_nodes(u, v):
    if u == v:
        return 0
    # idx1, idx2 = problem_data["node_to_idx"][u], problem_data["node_to_idx"][v] # Old: used for matrix lookup
    return problem_data["time_matrix"][u][v] # Corrected: direct dict lookup using nodes

def get_distance_between_nodes(u, v):
    if u == v:
        return 0
    # idx1, idx2 = problem_data["node_to_idx"][u], problem_data["node_to_idx"][v] # Old: used for matrix lookup
    return problem_data["distance_matrix"][u][v] # Corrected: direct dict lookup using nodes

def get_path_between_nodes(u, v):
    """Retrieves the shortest path (list of nodes) between u and v."""
    if u == v:
        return [u]
    return problem_data["path_matrix"][u][v]

# ==============================================================================
#  Chromosome Representation & Fitness Evaluation
# ==============================================================================

def build_route_and_schedule(vehicle_req_indices, vehicle):
    """
    Builds a route and schedule for a single vehicle and calculates all components
    needed for the Z_hat objective function.
    """
    requests = problem_data['requests']
    L_ref = problem_data['L_ref']
    
    # Debug: Print initial vehicle_req_indices
    # print(f"[Debug - build_route_and_schedule] Vehicle {vehicle['id']} processing requests: {vehicle_req_indices}")

    # passenger_details will store a list of dicts for each served request
    passenger_details = [] 
    
    # vehicle_empty_seat_term is the sum of epsilon_uv^v for this vehicle's route
    vehicle_empty_seat_term = 0
    capacity_penalty = 0
    
    vehicle_trajectory_nodes = [] # To store the sequence of nodes visited by the vehicle

    # NEW: for sharing efficiency calculation
    total_vehicle_distance = 0.0
    total_passenger_distance = 0.0

    if not vehicle_req_indices:
        # Return the new dictionary structure for an empty route
        return {
            "passenger_details": [],
            "vehicle_empty_seat_term": 0,
            "capacity_penalty": 0,
            "trajectory": [vehicle['home_depot']], # Start at depot, go nowhere
            "failed_req_indices": set(),
            "total_vehicle_distance": 0.0,
            "total_passenger_distance": 0.0,
            "total_operational_duration_min": 0.0
        }

    vehicle_capacity = vehicle['capacity']
    vehicle_home_depot = vehicle['home_depot'] # Get the vehicle's assigned home depot
    
    # Prepare all pickup and dropoff events for this vehicle
    # Store dictionaries: {'node': node, 'type': type_str, 'req_idx': req_idx}
    all_events = []
    for req_idx in vehicle_req_indices:
        all_events.append({'node': requests[req_idx]['p_node'], 'type': 'pickup', 'req_idx': req_idx})
        all_events.append({'node': requests[req_idx]['d_node'], 'type': 'dropoff', 'req_idx': req_idx})

    current_route_with_events = [(vehicle_home_depot, 'depot', None)] # (node, type, req_idx)
    served_pickups = set() # To track which requests have been picked up

    while all_events:
        current_loc = current_route_with_events[-1][0] # Node from last stop
        
        best_next_event = None
        min_distance = float('inf')

        for event in all_events:
            node = event['node']
            req_idx = event['req_idx']
            
            # Enforce pickup before dropoff constraint
            if event['type'] == 'dropoff' and req_idx not in served_pickups:
                continue # Cannot drop off before picking up

            dist = get_distance_between_nodes(current_loc, node)
            if dist < min_distance:
                min_distance = dist
                best_next_event = event
        
        if best_next_event:
            current_route_with_events.append((best_next_event['node'], best_next_event['type'], best_next_event['req_idx']))
            all_events.remove(best_next_event)
            if best_next_event['type'] == 'pickup':
                served_pickups.add(best_next_event['req_idx'])
        else:
            # No valid next point found. This can happen if all remaining dropoffs have not been picked up.
            # Or if there are unreachable nodes (unlikely with grid graph).
            # For now, break. Remaining requests in all_events are considered 'unroutable' for this vehicle.
            # print(f"[Debug - build_route_and_schedule] Vehicle {vehicle['id']}: No valid next event found. Remaining events: {len(all_events)}")
            break

    # Extract just the nodes for the trajectory and main loop
    route_nodes = [event[0] for event in current_route_with_events]

    # 2. Simulate the route to calculate schedule and costs
    initial_start_time = datetime.datetime(2024, 1, 1, SIMULATION_START_HOUR, 0, 0) # Base time from simulation start
    current_time = initial_start_time # Represents time zero for the vehicle
    current_loc = vehicle_home_depot # Start location is home depot
    vehicle_trajectory_nodes.append(vehicle_home_depot) # Start at home depot
    passengers_on_board = 0
    
    # Map request index to its state (s_d, f_d, l_i, etc.)
    schedule_details = {req_idx: {} for req_idx in vehicle_req_indices}

    # Keep track of who is inside the vehicle and their actual distance traveled
    onboard_requests = {} # {req_idx: {'l_actual': distance}}

    # Calculate the maximum allowed operational time for the vehicle
    max_operational_time = datetime.timedelta(hours=MAX_VEHICLE_ROUTE_DURATION_HOURS)
    end_of_service_time = initial_start_time + max_operational_time

    # To track the vehicle's own total distance for debug purposes
    vehicle_current_total_distance = 0.0

    # NEW: To store the detailed schedule of (node, arrival_time, load) tuples
    # Load is the number of requests on board.
    full_schedule = [(current_loc, current_time, 0)]

    # Now, iterate through the route_nodes and use the information from current_route_with_events
    for i in range(len(route_nodes) - 1):
        # Check if the vehicle has exceeded its maximum operational time BEFORE moving to the next segment
        if current_time > end_of_service_time:
            # If time limit exceeded, remaining requests are effectively skipped by this vehicle
            # We need to account for passengers still on board being dropped off at the current location
            # For now, we will simply break and not process further events for this vehicle.
            # A more sophisticated model might include a penalty for unfinished routes.
            # print(f"[Debug - build_route_and_schedule] Vehicle {vehicle['id']} exceeding max operational time. Stopping route. Current time: {current_time}, End of service: {end_of_service_time}")
            break

        start_node = route_nodes[i]
        end_node = route_nodes[i+1]
        
        # Look up the type of stop and request index from current_route_with_events
        # Note: current_route_with_events has one more element than route_nodes (the initial depot)
        # So the (i+1)th element in current_route_with_events corresponds to end_node
        current_event_info = current_route_with_events[i+1] # (node, type, req_idx)
        event_type = current_event_info[1]
        req_idx_at_stop = current_event_info[2]

        travel_time = get_time_between_nodes(start_node, end_node)
        travel_distance = get_distance_between_nodes(start_node, end_node)

        # NEW: Accumulate distances for sharing efficiency
        total_vehicle_distance += travel_distance
        total_passenger_distance += travel_distance * passengers_on_board

        # Update vehicle's total distance
        vehicle_current_total_distance += travel_distance

        # Corrected Debug print for route segment, showing vehicle's total distance
        # print(f"  Vehicle {vehicle['id']}: Traveling from {start_node} to {end_node}. Dist: {travel_distance:.2f} km. Vehicle Total: {vehicle_current_total_distance:.2f} km. Pax on board: {passengers_on_board}")

        # Update actual distance for all passengers currently on board
        for req_idx in onboard_requests:
            onboard_requests[req_idx]['l_actual'] += travel_distance

        if travel_distance > 0:
            # Calculate empty seat term for this leg of the journey (epsilon_uv^v)
            # epsilon = (l_uv / L_ref) * (1 - n_uv^v / q)
            empty_seat_factor = (vehicle_capacity - passengers_on_board) / vehicle_capacity
            vehicle_empty_seat_term += (travel_distance / L_ref) * empty_seat_factor if L_ref > 0 else 0
        
        current_time += datetime.timedelta(minutes=travel_time)
        current_loc = end_node
        
        # Extend the trajectory with the actual path taken
        if start_node != end_node:
            path_segment = get_path_between_nodes(start_node, end_node)
            # path_segment includes start_node, which is already the last node in our trajectory.
            # So we append the rest of the path.
            if len(path_segment) > 1:
                vehicle_trajectory_nodes.extend(path_segment[1:])

        # --- Check if current_loc is a pickup, a dropoff, or neither (final depot leg) ---
        # These are no longer based on simple indices
        
        if event_type == 'pickup':
            req_idx = req_idx_at_stop # Use the request index from the event
            request = requests[req_idx]
            
            s_d = max(current_time, request['e_d'])
            
            # --- Passenger time-related calculations ---
            wait_time = (s_d - request['e_d']).total_seconds() / 60
            late_time = 0
            if s_d > request['l_d']:
                late_time = (s_d - request['l_d']).total_seconds() / 60
            
            # --- Passenger distance-related calculations ---
            # Ideal ride time and long_distance (shortest path)
            T_ideal_ride = get_time_between_nodes(request['p_node'], request['d_node'])
            S_ideal_dist = get_distance_between_nodes(request['p_node'], request['d_node'])

            # Store details needed for dropoff calculation
            schedule_details[req_idx] = {
                's_d': s_d,
                't_wait': wait_time,
                'L_late': late_time,
                'T_ideal_ride': T_ideal_ride,
                'S_ideal_dist': S_ideal_dist
            }
            
            current_time = s_d # Vehicle waits if it arrived early
            passengers_on_board += request['pax']
            onboard_requests[req_idx] = {'l_actual': 0}

            if passengers_on_board > vehicle_capacity:
                capacity_penalty += 1_000_000
        
        elif event_type == 'dropoff': # It's a dropoff
            req_idx = req_idx_at_stop # Use the request index from the event
            request = requests[req_idx]
            details = schedule_details[req_idx]

            f_d = current_time
            
            # --- Finalize calculations for this passenger ---
            ride_time = (f_d - details['s_d']).total_seconds() / 60
            
            # Store all details for this passenger in a dictionary
            passenger_details.append({
                "req_idx": req_idx,
                "t_wait": details['t_wait'],
                "t_ride": ride_time,
                "L_late": details['L_late'],
                "l_actual": onboard_requests[req_idx]['l_actual'],
                "pax": request['pax'],
                "T_ideal_ride": details['T_ideal_ride'],
                "S_ideal_dist": details['S_ideal_dist'],
                "pickup_time": details['s_d'], # NEW: actual pickup time
                "dropoff_time": f_d, # NEW: actual dropoff time
            })
            
            passengers_on_board -= request['pax']
            del onboard_requests[req_idx]

        # NEW: Record the state (location, time, load) after the event at this stop is processed.
        # The load is the number of requests on board for the *next* travel segment.
        full_schedule.append((current_loc, current_time, len(onboard_requests)))

    # NEW: Identify requests that were assigned but not completed
    completed_req_indices = {d['req_idx'] for d in passenger_details}
    failed_req_indices = set(vehicle_req_indices) - completed_req_indices
    
    # NEW: Calculate total operational duration
    total_operational_duration_min = (current_time - initial_start_time).total_seconds() / 60.0

    return {
        "passenger_details": passenger_details,
        "vehicle_empty_seat_term": vehicle_empty_seat_term,
        "capacity_penalty": capacity_penalty,
        "trajectory": vehicle_trajectory_nodes,
        "failed_req_indices": failed_req_indices,
        "total_vehicle_distance": total_vehicle_distance,
        "total_passenger_distance": total_passenger_distance,
        "total_operational_duration_min": total_operational_duration_min,
        "full_schedule": full_schedule,
    }


def calculate_fitness(chromosome):
    """
    Calculates the fitness of a chromosome using the Z_hat objective function.
    """
    total_z_hat = 0
    served_request_indices = set()

    all_requests = problem_data['requests']
    vehicles = problem_data['vehicles']
    lambdas = problem_data['lambdas']

    # Part 1 & 3: Calculate costs for served requests and vehicle empty travel
    for i, vehicle_req_indices in enumerate(chromosome):
        vehicle = vehicles[i]
        
        route_details = build_route_and_schedule(vehicle_req_indices, vehicle)
        
        # Add a large penalty for capacity violations to steer evolution away from them
        total_z_hat += route_details['capacity_penalty']

        # NEW: Add an *additional* penalty for requests that failed.
        # These will also be penalized as "skipped" later, so this is an extra punishment
        # for attempting and failing, which is worse than not attempting at all.
        extra_penalty_for_failure = 0.5 # 50% more penalty than just skipping
        total_z_hat += len(route_details['failed_req_indices']) * lambdas['l4'] * extra_penalty_for_failure

        # NEW: Add sharing efficiency reward
        vehicle_dist = route_details['total_vehicle_distance']
        pax_dist = route_details['total_passenger_distance']
        if vehicle_dist > 0:
            sharing_efficiency = pax_dist / vehicle_dist
            # Normalize by capacity to make it a ratio between 0 and 1, keeping cost function balanced
            normalized_sharing_efficiency = sharing_efficiency / vehicle['capacity']
            
            # The reward is subtracted from the total cost (z_hat)
            total_z_hat -= lambdas['l6'] * normalized_sharing_efficiency

        # Process costs for each passenger served by this vehicle
        for p in route_details['passenger_details']:
            t_wait, t_ride, L_late, l_actual, T_ideal, S_ideal = \
                p['t_wait'], p['t_ride'], p['L_late'], p['l_actual'], p['T_ideal_ride'], p['S_ideal_dist']
            
            # tau_wait = t_wait / T_ideal
            # Note: The formula shows normalization by T_i, which is ambiguous.
            # If T_i is ideal *departure* time, this term is problematic for departures at time 0.
            # If T_i is ideal *ride* time, it makes more sense. We use ideal ride time here.
            # A ride time of 0 would mean pickup and dropoff are the same node.
            tau_wait = t_wait / T_ideal if T_ideal > 0 else (0 if t_wait == 0 else float('inf'))

            # tau_ride = (t_ride - T_ideal) / T_ideal
            tau_ride = (t_ride - T_ideal) / T_ideal if T_ideal > 0 else 0

            # tau_late = L_late / T_ideal
            tau_late = L_late / T_ideal if T_ideal > 0 else (0 if L_late == 0 else float('inf'))
            
            # delta = (l_actual - S_ideal) / S_ideal
            delta = (l_actual - S_ideal) / S_ideal if S_ideal > 0 else 0

            # Add passenger-related terms to total cost, weighted by lambdas
            # NEW: Apply a non-linear (quadratic) penalty for lateness
            total_z_hat += (tau_wait + 
                            lambdas['l1'] * tau_ride + 
                            lambdas['l2'] * (tau_late ** 2) + # Late penalty is now quadratic
                            lambdas['l3'] * delta)

        # Part 3: Add vehicle-related empty travel cost
        # The sum over epsilon_uv^v is vehicle_empty_seat_term
        total_z_hat += lambdas['l5'] * route_details['vehicle_empty_seat_term']
        
        # Corrected: Update served_request_indices with ONLY the successfully completed requests
        completed_req_indices = set(vehicle_req_indices) - route_details['failed_req_indices']
        served_request_indices.update(completed_req_indices)

    # Part 2: Add penalty for skipped requests (this now includes failed requests)
    num_all_requests = len(all_requests)
    skipped_requests_indices = set(range(num_all_requests)) - served_request_indices
    
    # The term is lambda_4 * (1 - z_i), where z_i=0 for skipped requests.
    total_z_hat += len(skipped_requests_indices) * lambdas['l4']

    return total_z_hat

# ==============================================================================
#  Genetic Algorithm Operators
# ==============================================================================

def initialize_population():
    """
    Creates the initial population.
    Instead of purely random assignment, this version implements a spatially-aware
    assignment, where requests are preferentially assigned to vehicles whose depots
    are nearby.
    """
    population = []
    requests = problem_data['requests']
    vehicles = problem_data['vehicles']
    num_requests = len(requests)
    num_vehicles = len(vehicles)
    
    # Pre-calculate distances from each request's pickup point to each depot
    # to find the nearest vehicles for each request.
    depot_locations = [v['home_depot'] for v in vehicles]
    
    for _ in range(POPULATION_SIZE):
        chromosome = [[] for _ in range(num_vehicles)]
        
        for i in range(num_requests):
            req_p_node = requests[i]['p_node']
            
            # Calculate distances to all vehicle depots
            distances_to_depots = [
                (v_idx, get_distance_between_nodes(req_p_node, depot_loc))
                for v_idx, depot_loc in enumerate(depot_locations)
            ]
            
            # Sort vehicles by distance and get the closest ones
            distances_to_depots.sort(key=lambda x: x[1])
            
            # Consider the 5 nearest vehicles as candidates (or all if < 5)
            # This makes the assignment smarter and spatially aware.
            num_candidates = min(5, num_vehicles)
            candidate_vehicle_indices = [d[0] for d in distances_to_depots[:num_candidates]]

            # Add a chance to leave the request unassigned (represents skipping)
            # We now choose between the candidate vehicles or skipping.
            # +1 for the option to skip.
            choice = random.randint(0, len(candidate_vehicle_indices))
            
            if choice < len(candidate_vehicle_indices):
                assigned_vehicle_idx = candidate_vehicle_indices[choice]
                chromosome[assigned_vehicle_idx].append(i)
                
        # Randomize the order of requests within each vehicle's list
        for vehicle_requests in chromosome:
            random.shuffle(vehicle_requests)
            
        population.append(chromosome)
        
    return population

def selection(population_with_fitness):
    """Selects one parent using tournament selection."""
    tournament = random.sample(population_with_fitness, TOURNAMENT_SIZE)
    # The fitness is the cost, so we are minimizing. Lower is better.
    winner = min(tournament, key=lambda x: x[1])
    return winner[0] # Return the chromosome

def crossover(parent1, parent2):
    """
    Performs a uniform-like crossover based on request assignments.
    For each request, it randomly chooses which parent's assignment to inherit.
    """
    num_vehicles = len(parent1)
    child = [[] for _ in range(num_vehicles)]
    
    num_requests = len(problem_data['requests'])
    
    # Create maps for easy lookup of which vehicle serves which request
    p1_req_map = {req_idx: v_idx for v_idx, req_list in enumerate(parent1) for req_idx in req_list}
    p2_req_map = {req_idx: v_idx for v_idx, req_list in enumerate(parent2) for req_idx in req_list}

    for i in range(num_requests):
        p1_assign = p1_req_map.get(i, -1) # -1 if unassigned
        p2_assign = p2_req_map.get(i, -1)

        # If both parents agree, the child inherits
        if p1_assign == p2_assign:
            if p1_assign != -1:
                child[p1_assign].append(i)
        # If they disagree, choose one parent's assignment randomly
        else:
            chosen_assign = random.choice([p1_assign, p2_assign])
            if chosen_assign != -1:
                child[chosen_assign].append(i)
    
    # The order of requests within a vehicle is lost in this crossover.
    # A simple way to reconstruct is to shuffle, but it's better to inherit order.
    # For now, we shuffle to maintain a valid (but maybe not optimal) order.
    for vehicle_requests in child:
        random.shuffle(vehicle_requests)
        
    return child

def mutate(chromosome):
    """
    Performs one of several types of mutation on a chromosome.
    """
    mutated_chromosome = [list(requests) for requests in chromosome] # Deep copy
    
    mutation_type = random.choice(['reassign', 'swap_intra', 'swap_inter'])
    
    num_vehicles = len(mutated_chromosome)
    
    if mutation_type == 'reassign' and sum(len(r) for r in mutated_chromosome) > 0:
        # Pick a random vehicle that has requests
        non_empty_vehicles = [i for i, r in enumerate(mutated_chromosome) if r]
        if not non_empty_vehicles: return mutated_chromosome # Should not happen with check above
        
        v_idx_from = random.choice(non_empty_vehicles)
        
        # Pick a random request to move
        req_to_move = random.choice(mutated_chromosome[v_idx_from])
        
        # Pick a new vehicle (can be the same, or unassigned)
        v_idx_to = random.randint(0, num_vehicles)
        
        mutated_chromosome[v_idx_from].remove(req_to_move)
        if v_idx_to < num_vehicles:
            mutated_chromosome[v_idx_to].append(req_to_move)
            random.shuffle(mutated_chromosome[v_idx_to]) # Shuffle to get new order

    elif mutation_type == 'swap_intra':
        # Find a vehicle with at least two requests to swap
        swappable_vehicles = [i for i, r in enumerate(mutated_chromosome) if len(r) >= 2]
        if not swappable_vehicles: return mutated_chromosome
        
        v_idx = random.choice(swappable_vehicles)
        
        # Swap two requests within this vehicle's route
        req_idx1, req_idx2 = random.sample(range(len(mutated_chromosome[v_idx])), 2)
        (mutated_chromosome[v_idx][req_idx1], mutated_chromosome[v_idx][req_idx2]) = \
        (mutated_chromosome[v_idx][req_idx2], mutated_chromosome[v_idx][req_idx1])

    elif mutation_type == 'swap_inter':
        # Find two different vehicles that both have requests
        non_empty_vehicles = [i for i, r in enumerate(mutated_chromosome) if r]
        if len(non_empty_vehicles) < 2: return mutated_chromosome
            
        v_idx1, v_idx2 = random.sample(non_empty_vehicles, 2)
        
        # Pick one request from each to swap
        req1 = random.choice(mutated_chromosome[v_idx1])
        req2 = random.choice(mutated_chromosome[v_idx2])
        
        # Perform the swap
        mutated_chromosome[v_idx1].remove(req1)
        mutated_chromosome[v_idx2].remove(req2)
        mutated_chromosome[v_idx1].append(req2)
        mutated_chromosome[v_idx2].append(req1)
        
        # Shuffle to get new valid orders
        random.shuffle(mutated_chromosome[v_idx1])
        random.shuffle(mutated_chromosome[v_idx2])

    return mutated_chromosome

# ==============================================================================
#  Main GA Loop
# ==============================================================================

def genetic_algorithm():
    """The main genetic algorithm process."""
    population = initialize_population()
    
    print("\n--- Starting Genetic Algorithm ---")
    print(f"Parameters: Population={POPULATION_SIZE}, Generations={N_GENERATIONS}, Mutation Rate={MUTATION_RATE}, Elitism={ELITISM_COUNT}")

    for generation in range(N_GENERATIONS):
        # Calculate fitness for the entire population
        pop_with_fitness = [(chrom, calculate_fitness(chrom)) for chrom in population]
        
        # Sort population by fitness (lower is better)
        pop_with_fitness.sort(key=lambda x: x[1])
        
        # Logging best fitness for the current generation
        if generation == 0 or (generation + 1) % 10 == 0 or generation + 1 == N_GENERATIONS:
            best_chrom = pop_with_fitness[0][0]
            best_fitness = pop_with_fitness[0][1]
            
            # Recalculate the *true* number of served requests for the best chromosome
            # This is more accurate than just counting assigned requests, as some may fail due to time limits.
            vehicles = problem_data['vehicles']
            true_served_count = 0
            for i, vehicle_req_indices in enumerate(best_chrom):
                if not vehicle_req_indices:
                    continue
                route_details = build_route_and_schedule(vehicle_req_indices, vehicles[i])
                true_served_count += len(route_details['passenger_details'])

            total_count = len(problem_data['requests'])
            print(f"Gen {generation+1: >3}/{N_GENERATIONS}: Best Cost = {best_fitness: >8.2f} | Served = {true_served_count}/{total_count}")

        new_population = []
        
        # Elitism: Keep the best individuals
        for i in range(ELITISM_COUNT):
            new_population.append(pop_with_fitness[i][0])

        # Generate the rest of the new population
        while len(new_population) < POPULATION_SIZE:
            parent1 = selection(pop_with_fitness)
            parent2 = selection(pop_with_fitness)
            
            child = crossover(parent1, parent2)
            
            if random.random() < MUTATION_RATE:
                child = mutate(child)
                
            new_population.append(child)
            
        population = new_population

    # Return the best solution found
    final_pop_with_fitness = sorted([(chrom, calculate_fitness(chrom)) for chrom in population], key=lambda x: x[1])
    best_solution = final_pop_with_fitness[0][0]
    min_z = final_pop_with_fitness[0][1]
    
    return best_solution, min_z

def analyze_and_save_detailed_report(solution, filename="线路详情0902_2.csv"):
    """
    Analyzes the final solution in detail, calculating per-vehicle and per-request
    metrics, and saves everything to a comprehensive CSV file.
    """
    print(f"[Analysis] Starting detailed analysis of the best solution...")
    all_rows = []
    requests = problem_data['requests']
    vehicles = problem_data['vehicles']

    for v_idx, req_indices in enumerate(solution):
        if not req_indices:
            continue

        vehicle = vehicles[v_idx]
        route_details = build_route_and_schedule(req_indices, vehicle)

        if not route_details['passenger_details']:
            continue

        # Vehicle-level stats
        pax_served_by_vehicle = sum(requests[p['req_idx']]['pax'] for p in route_details['passenger_details'])
        sharing_efficiency = 0.0
        if route_details['total_vehicle_distance'] > 0:
            sharing_efficiency = route_details['total_passenger_distance'] / route_details['total_vehicle_distance']

        # Create a row for each passenger journey
        for p_detail in route_details['passenger_details']:
            req_idx = p_detail['req_idx']
            original_request = requests[req_idx]

            ride_time_excess = p_detail['t_ride'] - p_detail['T_ideal_ride']
            distance_excess = p_detail['l_actual'] - p_detail['S_ideal_dist']

            row = {
                'vehicle_id': v_idx,
                'request_id': original_request['id'],
                'num_passengers': original_request['pax'],
                'expected_pickup_time': original_request['e_d'].strftime('%H:%M:%S'),
                'actual_pickup_time': p_detail['pickup_time'].strftime('%H:%M:%S'),
                'actual_dropoff_time': p_detail['dropoff_time'].strftime('%H:%M:%S'),
                'wait_time_min': round(p_detail['t_wait'], 2),
                'ride_time_min_actual': round(p_detail['t_ride'], 2),
                'ride_time_min_ideal': round(p_detail['T_ideal_ride'], 2),
                'ride_time_excess_min': round(ride_time_excess, 2),
                'distance_km_actual': round(p_detail['l_actual'], 2),
                'distance_km_ideal': round(p_detail['S_ideal_dist'], 2),
                'distance_km_excess': round(distance_excess, 2),
                # Vehicle-level stats (repeated for each request served by the vehicle)
                'vehicle_total_distance_km': round(route_details['total_vehicle_distance'], 2),
                'vehicle_total_duration_min': round(route_details['total_operational_duration_min'], 2),
                'vehicle_total_requests_served': len(route_details['passenger_details']),
                'vehicle_total_pax_served': pax_served_by_vehicle,
                'vehicle_sharing_efficiency': round(sharing_efficiency, 2),
            }
            all_rows.append(row)

    if not all_rows:
        print("[Analysis] No requests were served in the final solution. CSV will be empty.")
        return

    # Save to CSV
    df = pd.DataFrame(all_rows)
    # Reorder columns for better readability
    column_order = [
        'vehicle_id', 'request_id', 'num_passengers', 
        'expected_pickup_time', 'actual_pickup_time', 'actual_dropoff_time',
        'wait_time_min', 'ride_time_min_actual', 'ride_time_min_ideal', 'ride_time_excess_min',
        'distance_km_actual', 'distance_km_ideal', 'distance_km_excess',
        'vehicle_total_distance_km', 'vehicle_total_duration_min', 'vehicle_total_requests_served',
        'vehicle_total_pax_served', 'vehicle_sharing_efficiency'
    ]
    df = df[column_order]
    df.to_csv(filename, index=False)
    print(f"[Analysis] Detailed performance report saved to '{filename}'.")


# ----------------------------------------------------------------------------
#  Visualization & CSV output helpers
# ----------------------------------------------------------------------------

def visualize_vehicle_routes(best_solution, pickup_rendezvous_points, dropoff_rendezvous_points, fname="vehicle_routes.png"):
    requests = problem_data["requests"]
    G = problem_data["grid_graph"]
    depots = problem_data["depots"]
    node_to_idx = problem_data["node_to_idx"] # Added for clarity

    plt.figure(figsize=(15, 15))
    pos = {n: n for n in G.nodes()}
    nx.draw_networkx_edges(G, pos, edge_color="lightgrey", width=0.4, alpha=0.6)
    
    # Draw all nodes from the augmented graph
    nx.draw_networkx_nodes(G, pos, node_color="lightgrey", node_size=5)

    # Draw depots
    nx.draw_networkx_nodes(G, pos, nodelist=depots, node_color="black", node_size=150, label="Depots")
    
    # --- NEW: Draw pickup rendezvous points ---
    if pickup_rendezvous_points:
        points_in_graph = [p for p in pickup_rendezvous_points if p in G.nodes()]
        if points_in_graph:
            nx.draw_networkx_nodes(G, pos, nodelist=points_in_graph, node_color='purple', 
                                   node_shape='*', node_size=250, label="Pickup Rendezvous")

    # --- NEW: Draw dropoff rendezvous points (hubs) ---
    if dropoff_rendezvous_points:
        points_in_graph = [p for p in dropoff_rendezvous_points if p in G.nodes()]
        if points_in_graph:
            nx.draw_networkx_nodes(G, pos, nodelist=points_in_graph, node_color='blue', 
                                   node_shape='d', node_size=200, label="Dropoff Hubs")

    # Draw vehicle routes with different colors for each vehicle
    colors = plt.cm.tab20(np.linspace(0, 1, len(best_solution)))
    
    for v_idx, req_list in enumerate(best_solution):
        vehicle = problem_data["vehicles"][v_idx]
        if not req_list:
            # If a vehicle serves no requests, draw a faint line from its depot to itself (or just don't draw it if preferred)
            # For now, we will draw the depot node and label it.
            # You could add a small marker for unused vehicles or just skip them.
            if vehicle["home_depot"] in pos:
                plt.text(vehicle["home_depot"][0] + 0.5, vehicle["home_depot"][1] + 0.5, f'V{v_idx}', color='darkblue', fontsize=9, ha='left', va='bottom')
            continue

        route_details = build_route_and_schedule(req_list, vehicle)
        traj = route_details['trajectory']
        edges = list(zip(traj[:-1], traj[1:]))
        
        # Draw vehicle route with a unique color
        nx.draw_networkx_edges(G, pos, edgelist=edges, edge_color=colors[v_idx], width=2.0, alpha=0.9)
        
        # Label the vehicle route at its starting point (depot or first pickup)
        if traj:
            first_node_in_traj = traj[0]
            plt.text(first_node_in_traj[0] + 0.5, first_node_in_traj[1] + 0.5, f'V{v_idx}', color=colors[v_idx], fontsize=9, ha='left', va='bottom')

    plt.legend()
    plt.title("Vehicle Routes")
    plt.xlabel("X Coordinate") # Added labels for clarity
    plt.ylabel("Y Coordinate") # Added labels for clarity
    plt.grid(True) # Added grid for better readability
    plt.axis('on') # Ensure axes are visible
    plt.tight_layout() # Adjust layout to prevent labels from overlapping
    plt.savefig(fname, dpi=300)
    plt.close()

def visualize_vehicle_routes_simplified(best_solution, fname="vehicle_routes_simplified.png"):
    """Visualize vehicle routes with different colors, showing only start and end points."""
    requests = problem_data["requests"]
    G = problem_data["grid_graph"]
    depots = problem_data["depots"]

    plt.figure(figsize=(15, 15))
    pos = {n: n for n in G.nodes()}
    nx.draw_networkx_edges(G, pos, edge_color="lightgrey", width=0.4, alpha=0.6)
    nx.draw_networkx_nodes(G, pos, node_color="lightgrey", node_size=5)

    # Draw depots
    nx.draw_networkx_nodes(G, pos, nodelist=depots, node_color="black", node_size=150, label="Depots")
    
    # Use a colormap with distinct colors for each vehicle
    colors = plt.cm.tab20(np.linspace(0, 1, len(best_solution)))
    
    for v_idx, req_list in enumerate(best_solution):
        vehicle = problem_data["vehicles"][v_idx]
        if not req_list:
            continue

        route_details = build_route_and_schedule(req_list, vehicle)
        traj = route_details['trajectory']
        if len(traj) < 2:
            continue
            
        # Only draw the start and end points
        start_point = traj[0]
        end_point = traj[-1]
        
        # Draw the direct path between start and end
        # nx.draw_networkx_edges(G, pos, edgelist=[(start_point, end_point)], 
        #                        edge_color=colors[v_idx], width=2.0, alpha=0.9)
        
        # Mark start and end points
        nx.draw_networkx_nodes(G, pos, nodelist=[start_point], 
                               node_color=colors[v_idx], node_size=100, node_shape='o')
        nx.draw_networkx_nodes(G, pos, nodelist=[end_point], 
                               node_color=colors[v_idx], node_size=100, node_shape='s')
        
        # Label the vehicle
        plt.text(start_point[0] + 0.5, start_point[1] + 0.5, f'V{v_idx}', 
                 color=colors[v_idx], fontsize=9, ha='left', va='bottom')

    plt.legend()
    plt.title("Vehicle Routes (Simplified - Start and End Points)")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.grid(True)
    plt.axis('on')
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()

def visualize_road_usage(best_solution, fname="road_usage.png"):
    """Visualize road segments with their usage frequency."""
    G = problem_data["grid_graph"]
    
    # Count usage of each edge
    edge_usage = {}
    
    for v_idx, req_list in enumerate(best_solution):
        vehicle = problem_data["vehicles"][v_idx]
        if not req_list:
            continue
            
        route_details = build_route_and_schedule(req_list, vehicle)
        traj = route_details['trajectory']
        edges = list(zip(traj[:-1], traj[1:]))
        
        for edge in edges:
            # Sort the edge nodes to ensure consistent counting regardless of direction
            sorted_edge = tuple(sorted(edge))
            edge_usage[sorted_edge] = edge_usage.get(sorted_edge, 0) + 1
    
    plt.figure(figsize=(15, 15))
    pos = {n: n for n in G.nodes()}
    
    # Draw all edges in light grey first
    nx.draw_networkx_edges(G, pos, edge_color="lightgrey", width=0.4, alpha=0.6)
    nx.draw_networkx_nodes(G, pos, node_color="lightgrey", node_size=5)
    
    # Draw depots
    depots = problem_data["depots"]
    nx.draw_networkx_nodes(G, pos, nodelist=depots, node_color="black", node_size=150, label="Depots")
    
    # Prepare edges with usage counts for visualization
    if edge_usage:
        used_edges = list(edge_usage.keys())
        edge_weights = [edge_usage[edge] for edge in used_edges]
        
        # Normalize edge weights for width and color
        max_weight = max(edge_weights) if edge_weights else 1
        min_weight = min(edge_weights) if edge_weights else 0
        norm_weights = [(w - min_weight) / (max_weight - min_weight) if max_weight > min_weight else 0.5 for w in edge_weights]
        
        # Draw edges with width and color based on usage
        for i, edge in enumerate(used_edges):
            width = 1 + 5 * norm_weights[i]  # Scale width between 1 and 6
            color_intensity = norm_weights[i]  # Use for color intensity
            nx.draw_networkx_edges(G, pos, edgelist=[edge], 
                                  width=width, 
                                  edge_color=plt.cm.hot(color_intensity), 
                                  alpha=0.8)
        
        # Add a colorbar to show the usage scale
        sm = plt.cm.ScalarMappable(cmap=plt.cm.hot, norm=plt.Normalize(min_weight, max_weight))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=plt.gca(), orientation='vertical', pad=0.01)
        cbar.set_label('Road Usage Frequency')
    
    plt.title("Road Segment Usage Frequency")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.grid(True)
    plt.axis('on')
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()

def visualize_requests(fname="passenger_requests.png"):
    requests = problem_data["requests"]
    G = problem_data["grid_graph"] # Access the grid graph for node positions

    plt.figure(figsize=(15, 15))
    pos = {n: n for n in G.nodes()} # Use actual coordinates for positioning

    nx.draw_networkx_edges(G, pos, edge_color="lightgrey", width=0.4, alpha=0.6)
    nx.draw_networkx_nodes(G, pos, node_color="lightgrey", node_size=5)

    pickup_nodes = [req["p_node"] for req in requests]
    dropoff_nodes = [req["d_node"] for req in requests]

    # Draw pickup nodes (green circles)
    nx.draw_networkx_nodes(G, pos, nodelist=pickup_nodes, node_color="green", node_size=80, alpha=0.8, label="Pickup Locations")
    # Draw dropoff nodes (red squares)
    nx.draw_networkx_nodes(G, pos, nodelist=dropoff_nodes, node_color="red", node_shape="s", node_size=80, alpha=0.8, label="Dropoff Locations")

    plt.legend()
    plt.title("Passenger Request Locations")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.grid(True)
    plt.axis('on')
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()

def visualize_single_vehicle_route(best_solution, vehicle_id_to_visualize=0, fname="vehicle_0_route.png"):
    """Visualizes the detailed route of a single vehicle, including its path and all pickups/dropoffs."""
    # 1. Get data from the global problem_data
    requests = problem_data["requests"]
    G = problem_data["grid_graph"]
    depots = problem_data["depots"]
    vehicles = problem_data["vehicles"]

    # 2. Check if the vehicle_id is valid
    if vehicle_id_to_visualize >= len(best_solution):
        print(f"[Visualize] Vehicle ID {vehicle_id_to_visualize} is out of bounds. Skipping single vehicle visualization.")
        return

    # 3. Get requests and vehicle info for the target vehicle
    req_list = best_solution[vehicle_id_to_visualize]
    vehicle = vehicles[vehicle_id_to_visualize]
    
    plt.figure(figsize=(15, 15))
    pos = {n: n for n in G.nodes()}
    
    # 4. Draw the base grid network (light grey)
    nx.draw_networkx_edges(G, pos, edge_color="lightgrey", width=0.4, alpha=0.6)
    nx.draw_networkx_nodes(G, pos, node_color="lightgrey", node_size=5)

    # 5. Draw all depots and highlight the home depot for this vehicle
    nx.draw_networkx_nodes(G, pos, nodelist=depots, node_color="black", node_size=150, label="All Depots")
    home_depot = vehicle['home_depot']
    nx.draw_networkx_nodes(G, pos, nodelist=[home_depot], node_color="darkblue", node_shape='s', node_size=250, label=f"Vehicle {vehicle_id_to_visualize} Home Depot")

    if not req_list:
        plt.title(f"Route for Vehicle {vehicle_id_to_visualize} (No requests assigned)")
        plt.legend()
        plt.savefig(fname, dpi=300)
        plt.close()
        print(f"[Visualize] Vehicle {vehicle_id_to_visualize} was not assigned any requests.")
        return

    # 6. Get the detailed route and trajectory
    route_details = build_route_and_schedule(req_list, vehicle)
    traj = route_details['trajectory']
    
    # 7. Extract node coordinates for ONLY the requests that were actually served
    served_req_indices = [p['req_idx'] for p in route_details['passenger_details']]

    # If no requests were actually served, show a map with the depot and an informative title
    if not served_req_indices:
        plt.title(f"Route for Vehicle {vehicle_id_to_visualize} (Assigned {len(req_list)}, Served 0)")
        plt.legend()
        plt.savefig(fname, dpi=300)
        plt.close()
        print(f"[Visualize] Vehicle {vehicle_id_to_visualize} was assigned {len(req_list)} requests but served none.")
        return
    
    pickup_nodes = [requests[req_idx]['p_node'] for req_idx in served_req_indices]
    dropoff_nodes = [requests[req_idx]['d_node'] for req_idx in served_req_indices]

    # 8. Draw the vehicle's actual path (trajectory)
    if traj and len(traj) > 1:
        edges = list(zip(traj[:-1], traj[1:]))
        nx.draw_networkx_edges(G, pos, edgelist=edges, edge_color="blue", width=2.5, alpha=0.8, label=f"Vehicle {vehicle_id_to_visualize} Path")
        # Add Start and End markers for the trajectory
        plt.text(traj[0][0], traj[0][1] - 0.8, 'START', color='blue', weight='bold', fontsize=12)
        plt.text(traj[-1][0], traj[-1][1] - 0.8, 'END', color='blue', weight='bold', fontsize=12)

    # 9. Draw the pickup and dropoff points with distinct markers
    nx.draw_networkx_nodes(G, pos, nodelist=pickup_nodes, node_color="green", node_size=200, label="Pickup Points")
    nx.draw_networkx_nodes(G, pos, nodelist=dropoff_nodes, node_color="red", node_shape="s", node_size=200, label="Dropoff Points")

    # 10. Add labels to each pickup and dropoff point for clarity
    for i, req_idx in enumerate(served_req_indices):
        p_node = requests[req_idx]['p_node']
        d_node = requests[req_idx]['d_node']
        plt.text(p_node[0] + 0.3, p_node[1] + 0.3, f'P{i+1}', color='darkgreen', fontsize=10, weight='bold')
        plt.text(d_node[0] + 0.3, d_node[1] + 0.3, f'D{i+1}', color='darkred', fontsize=10, weight='bold')

    # 11. Finalize and save the plot
    plt.legend()
    plt.title(f"Detailed Route for Vehicle {vehicle_id_to_visualize}")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.grid(True)
    plt.axis('on')
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()
    print(f"[Visualize] Detailed route for Vehicle {vehicle_id_to_visualize} saved to '{fname}'")

def analyze_solution_details(solution):
    """
    Analyzes a solution to extract detailed information about served passengers
    and aggregate metrics about the fleet. This is used by external scripts
    like the optimal_vehicle_finder.
    """
    all_passenger_details = []
    total_actual_vehicle_travel_distance = 0
    
    vehicles = problem_data['vehicles']
    requests = problem_data['requests']
    
    for v_idx, req_indices in enumerate(solution):
        if not req_indices:
            continue
            
        vehicle = vehicles[v_idx]
        route_details = build_route_and_schedule(req_indices, vehicle)
        
        total_actual_vehicle_travel_distance += route_details.get('total_vehicle_distance', 0)
        
        for p_detail in route_details.get('passenger_details', []):
            req_idx = p_detail['req_idx']
            request_id = requests[req_idx]['id']
            
            # Remap keys to match what optimal_vehicle_finder expects
            all_passenger_details.append({
                'request_id': request_id,
                'ideal_distance': p_detail['S_ideal_dist'],
                **p_detail  # Include other details as well
            })
            
    aggregate_metrics = {
        'total_actual_vehicle_travel_distance': total_actual_vehicle_travel_distance,
    }
    
    return all_passenger_details, aggregate_metrics

# ==============================================================================
#  Experiment runner
# ==============================================================================

def run_ga_experiment(seed: int = 42, raw_requests=None, grid_graph=None, depots=None, labels=None, n_vehicles: int = N_VEHICLES):
    print("\n--- Starting GA Experiment ---")
    print(f"[Experiment] Loading problem data with seed {seed}...")
    
    # If pre-initialized data is not provided, initialize it
    if raw_requests is None or grid_graph is None or depots is None or labels is None:
        raw_requests, grid_graph, depots, labels = initialize_demand_and_grid(seed)

    # --- NEW: Group nearby requests before solving ---
    # Pass the base grid_graph to the grouping function for snapping
    # Using time_weight=0.1 means 10 minutes of time difference is ~ 1 unit of spatial distance
    grouped_requests, pickup_rendezvous, dropoff_rendezvous = group_requests(
        raw_requests, grid_graph, 
        pickup_eps=1.0, pickup_min_samples=2, time_weight=0.2,
        dropoff_eps=0.5, dropoff_min_samples=2
    )

    # Setup vehicles and matrices with the potentially new n_vehicles
    setup_vehicles_and_matrices(grouped_requests, grid_graph, depots, labels, n_vehicles)
    
    print("[Experiment] Problem data loaded.")

    print("[Experiment] Starting Genetic Algorithm...")
    best_sol, min_z = genetic_algorithm()
    print("[Experiment] Genetic Algorithm finished.")
    
    print("[Experiment] Generating and saving detailed performance report...")
    analyze_and_save_detailed_report(best_sol)
    print("[Experiment] Detailed report saved.")

    print("[Experiment] Visualizing passenger requests...")
    visualize_requests()
    print("[Experiment] Passenger requests visualization saved.")

    print("[Experiment] Visualizing vehicle routes...")
    visualize_vehicle_routes(best_sol, pickup_rendezvous, dropoff_rendezvous)
    print("[Experiment] Vehicle routes visualization saved.")

    print("[Experiment] Visualizing simplified vehicle routes...")
    visualize_vehicle_routes_simplified(best_sol)
    print("[Experiment] Simplified vehicle routes visualization saved.")

    print("[Experiment] Visualizing road usage frequency...")
    visualize_road_usage(best_sol)
    print("[Experiment] Road usage visualization saved.")

    print("[Experiment] Visualizing detailed route for vehicle 0...")
    visualize_single_vehicle_route(best_sol, vehicle_id_to_visualize=0)
    print("[Experiment] Single vehicle route visualization saved.")

    print("[Experiment] Saving journey details CSV...")
    # This function is now replaced by analyze_and_save_detailed_report
    # save_journey_csv(details) 
    print("[Experiment] Journey details CSV saved.")

    return best_sol, min_z

# --- 新增：一个可从外部调用的函数，只运行核心GA并返回结果 ---
def solve_static_problem(static_requests, grid_graph, depots, labels, n_vehicles):
    """
    一个封装好的函数，用于解决静态VRP问题并返回最佳解决方案。
    它不进行可视化或文件保存，只返回计算结果。
    """
    print("\n--- [GA Solver] 开始为静态订单求解初始路线 ---")
    
    # 1. 使用传入的数据设置问题环境
    setup_vehicles_and_matrices(static_requests, grid_graph, depots, labels, n_vehicles)
    print("[GA Solver] 问题数据加载完毕。")

    # 2. 运行遗传算法
    print("[GA Solver] 启动遗传算法...")
    best_solution, min_cost = genetic_algorithm()
    print(f"[GA Solver] 遗传算法完成。最低成本: {min_cost:.2f}")
    
    # 3. 返回最佳路线方案
    return best_solution


def run_ga_and_save(output_path="ga_plan.pkl"):
    """
    Runs the GA to solve the static problem and saves the resulting plan to a file.
    """
    print("--- Running GA to generate and save initial plan ---")
    
    # 1. Generate initial data (requests, grid, depots)
    print("[GA] Generating initial demand and grid...")
    demand_generator = PassengerDemandGenerator(seed=config.SEED)
    grid_graph = demand_generator.G
    
    start_date = datetime.datetime(2024, 1, 1, config.SIMULATION_START_HOUR, 0, 0)
    end_date = start_date + datetime.timedelta(hours=config.SIMULATION_DURATION_HOURS)
    static_requests = demand_generator.generate_passenger_demands(
        start_date=start_date, 
        end_date=end_date,
        base_rate=config.BASE_RATE,
        peak_rate=config.PEAK_RATE,
        morning_peak_hour=config.MORNING_PEAK_HOUR,
        evening_peak_hour=config.EVENING_PEAK_HOUR,
        peak_width=config.PEAK_WIDTH,
        outskirts_pickup_ratio=config.OUTSKIRTS_PICKUP_RATIO
    )
    print(f"[GA] Generated {len(static_requests)} static requests.")

    # 2. Use K-Means for depots
    print("[GA] Using K-Means to determine depot locations...")
    pickup_coords = np.array([r["pickup_coords"] for r in static_requests])
    if pickup_coords.shape[0] < config.N_DEPOTS:
        depots = [tuple(p) for p in pickup_coords]
        labels = np.arange(len(static_requests))
    else:
        km = KMeans(n_clusters=config.N_DEPOTS, random_state=config.SEED, n_init=10).fit(pickup_coords)
        depots = []
        for center in km.cluster_centers_:
            snapped_node = min(list(grid_graph.nodes()), key=lambda n: (n[0]-center[0])**2 + (n[1]-center[1])**2)
            depots.append(snapped_node)
        labels = km.labels_
    print(f"[GA] Generated {len(depots)} depot locations.")

    # 3. Group requests
    print("[GA] Grouping nearby static requests...")
    grouped_static_requests, pickup_rendezvous, dropoff_rendezvous = group_requests(static_requests, grid_graph)
    print(f"[GA] Grouped requests into {len(grouped_static_requests)} units.")

    # 4. Solve the static problem
    initial_ga_plan = solve_static_problem(
        static_requests=grouped_static_requests,
        grid_graph=grid_graph,
        depots=depots,
        labels=labels,
        n_vehicles=config.N_VEHICLES
    )

    # --- NEW: Build and save detailed schedules for the GA plan ---
    print("[GA] Building detailed schedules for the final plan...")
    ga_schedules = {}
    vehicles = problem_data['vehicles']

    # NEW: To store individual vehicle occupancy rates for min/max calculation
    all_vehicle_occupancy_rates = []

    for v_idx, req_indices in enumerate(initial_ga_plan):
        vehicle = vehicles[v_idx]
        # An empty list of requests is valid, it means the vehicle does nothing.
        route_details = build_route_and_schedule(req_indices, vehicle)
        ga_schedules[v_idx] = route_details.get("full_schedule", [])

        # Calculate individual vehicle occupancy rate
        vehicle_dist = route_details.get('total_vehicle_distance', 0)
        vehicle_pax_dist = route_details.get('total_passenger_distance', 0)

        if vehicle_dist > 0 and vehicle['capacity'] > 0:
            occupancy_rate = vehicle_pax_dist / (vehicle_dist * vehicle['capacity'])
            all_vehicle_occupancy_rates.append(occupancy_rate)
        else:
            all_vehicle_occupancy_rates.append(0.0) # If no distance or capacity, occupancy is 0

    
    # Add schedules to problem_data before saving
    problem_data['ga_schedules'] = ga_schedules
    print("[GA] Detailed schedules built.")

    # --- NEW: Calculate and save final financial summary for GA ---
    print("[GA] Calculating final financial summary for the static plan...")
    total_ga_revenue = 0
    total_ga_distance_km = 0
    total_served_pax = 0
    total_passenger_km = 0

    for v_idx, req_indices in enumerate(initial_ga_plan):
        if not req_indices:
            continue
        route_details = build_route_and_schedule(req_indices, vehicles[v_idx])
        total_ga_distance_km += route_details.get('total_vehicle_distance', 0)
        total_passenger_km += route_details.get('total_passenger_distance', 0)
        
        for p_detail in route_details.get('passenger_details', []):
            req_idx = p_detail['req_idx']
            request = problem_data['requests'][req_idx]
            ideal_dist = p_detail.get('S_ideal_dist', 0)
            fare = calculate_tiered_fare(ideal_dist) # Assuming pricing_model is available
            total_ga_revenue += fare * request['pax']
            total_served_pax += request['pax']

    total_ga_cost = total_ga_distance_km * config.op_cost_per_km
    total_ga_profit = total_ga_revenue - total_ga_cost
    avg_occupancy = total_passenger_km / total_ga_distance_km if total_ga_distance_km > 0 else 0

    ga_summary = {
        'revenue': total_ga_revenue,
        'cost': total_ga_cost,
        'profit': total_ga_profit,
        'total_distance_km': total_ga_distance_km,
        'total_passenger_km': total_passenger_km,
        'avg_occupancy': avg_occupancy,
        'served_passengers': total_served_pax
    }

    # NEW: Add occupancy rates to ga_summary
    if all_vehicle_occupancy_rates:
        ga_summary['min_occupancy_rate'] = min(all_vehicle_occupancy_rates)
        ga_summary['max_occupancy_rate'] = max(all_vehicle_occupancy_rates)
        # Overall average occupancy is already calculated as avg_occupancy, but let's ensure consistency
        ga_summary['average_vehicle_occupancy_rate'] = np.mean(all_vehicle_occupancy_rates)
    else:
        ga_summary['min_occupancy_rate'] = 0.0
        ga_summary['max_occupancy_rate'] = 0.0
        ga_summary['average_vehicle_occupancy_rate'] = 0.0

    problem_data['ga_summary'] = ga_summary
    print("[GA] Financial summary calculated and stored.")

    # NEW: Print occupancy rates to terminal
    print(f"[GA] Average Occupancy Rate: {ga_summary['average_vehicle_occupancy_rate']:.2%}")
    print(f"[GA] Minimum Occupancy Rate: {ga_summary['min_occupancy_rate']:.2%}")
    print(f"[GA] Maximum Occupancy Rate: {ga_summary['max_occupancy_rate']:.2%}")


    # 5. Save the results
    data_to_save = {
        'ga_plan': initial_ga_plan,
        'problem_data': problem_data 
    }

    with open(output_path, 'wb') as f:
        pickle.dump(data_to_save, f)
    
    print(f"--- GA plan saved to {output_path} ---")

    # 6. Add Visualizations
    print("\n--- [GA] Generating visualizations ---")
    visualize_requests()
    visualize_vehicle_routes(initial_ga_plan, pickup_rendezvous, dropoff_rendezvous)
    visualize_vehicle_routes_simplified(initial_ga_plan)
    visualize_road_usage(initial_ga_plan)
    visualize_single_vehicle_route(initial_ga_plan, vehicle_id_to_visualize=0)
    print("--- [GA] Visualizations saved as PNG files. ---")


if __name__ == "__main__":
    # Import pricing model here for the main execution block
    from pricing_model import calculate_tiered_fare
    run_ga_and_save(config.GA_PLAN_PATH)
    print(f"Finished generating and saving GA plan.")
