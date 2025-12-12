import csv
import random
import datetime
import os
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

# Import the new grid generator from our modified file
from create_csv import create_grid_network, GRID_WIDTH, GRID_HEIGHT

class PassengerDemandGenerator:
    def __init__(self, seed=None):
        """
        Initialize the generator with a grid network and classify nodes and edges into zones.
        """
        if seed:
            random.seed(seed)
        
        print("[Demand Generator Init] Creating grid network...")
        # Create the grid network directly in memory
        self.G = create_grid_network()
        self.nodes = list(self.G.nodes())
        self.edges = list(self.G.edges())
        print(f"[Demand Generator Init] Grid network created with {len(self.nodes)} nodes and {len(self.edges)} edges.")

        print("[Demand Generator Init] Classifying nodes and edges into central and outskirts zones...")
        # --- Define and classify zones ---
        # NEW METHOD: A rectangular central zone for a more uniform "downtown" ring.
        # This models a "downtown" area more realistically.
        central_ratio = 0.4 # The central 40% of the grid is "downtown"
        
        # The grid created by `nx.grid_2d_graph` has coordinates from 0 to width-1.
        # For a 50x50 grid, coordinates are from 0 to 49. The center is at (24.5, 24.5).
        center_x = (GRID_WIDTH - 1) / 2.0
        center_y = (GRID_HEIGHT - 1) / 2.0
        
        # Calculate the half-width and half-height of the central zone
        central_half_width = ((GRID_WIDTH - 1) * central_ratio) / 2.0
        central_half_height = ((GRID_HEIGHT - 1) * central_ratio) / 2.0

        # Define the boundaries of the central business district (CBD)
        min_central_x = center_x - central_half_width
        max_central_x = center_x + central_half_width
        min_central_y = center_y - central_half_height
        max_central_y = center_y + central_half_height
        
        self.central_nodes = []
        self.outskirts_nodes = []
        node_is_central = {}
        for node in self.nodes:
            x, y = node
            if min_central_x <= x <= max_central_x and min_central_y <= y <= max_central_y:
                self.central_nodes.append(node)
                node_is_central[node] = True
            else:
                self.outskirts_nodes.append(node)
                node_is_central[node] = False
        
        self.central_edges = []
        self.outskirts_edges = []
        for u, v in self.edges:
            # An edge is central if its midpoint is in the central zone. A simpler heuristic is if both nodes are central.
            if node_is_central[u] and node_is_central[v]:
                self.central_edges.append((u,v))
            else:
                self.outskirts_edges.append((u,v))
        
        # Ensure we have nodes in both zones to avoid errors
        if not self.central_edges or not self.outskirts_edges:
            raise ValueError("Grid or radius settings resulted in one zone being empty of edges.")
        print(f"[Demand Generator Init] Nodes classified: {len(self.central_nodes)} central, {len(self.outskirts_nodes)} outskirts.")
        print(f"[Demand Generator Init] Edges classified: {len(self.central_edges)} central, {len(self.outskirts_edges)} outskirts.")

    def _gaussian(self, x, mu, sigma, amplitude):
        """Calculates the value of a Gaussian function."""
        return amplitude * np.exp(-np.power(x - mu, 2.) / (2 * np.power(sigma, 2.)))

    def _calculate_hourly_rate(self, hour, base_rate, peak_rate, morning_peak_hour, evening_peak_hour, peak_width):
        """
        Calculates the demand rate for a given hour using a double Gaussian model.
        """
        # Calculate the amplitude needed to reach the peak rate on top of the base rate
        amplitude = peak_rate - base_rate
        
        # Calculate the effect of both morning and evening peaks
        morning_effect = self._gaussian(hour, morning_peak_hour, peak_width, amplitude)
        evening_effect = self._gaussian(hour, evening_peak_hour, peak_width, amplitude)
        
        # The final rate is the base rate plus the effects of the two peaks
        return base_rate + morning_effect + evening_effect
    
    def _get_random_point_on_edge(self, edge):
        """Generates a random point on a given edge."""
        u, v = edge
        # t is a random variable between 0 and 1
        t = random.random()
        px = u[0] + t * (v[0] - u[0])
        py = u[1] + t * (v[1] - u[1])
        return (px, py)
    
    def generate_passenger_demands(self, 
                                 start_date, 
                                 end_date, 
                                 base_rate=100, 
                                 peak_rate=400, 
                                 morning_peak_hour=8.0, 
                                 evening_peak_hour=17.5,
                                 peak_width=2.0,
                                 outskirts_pickup_ratio=None):
        """
        Generates passenger demands using a smoothed, time-varying rate based on a 
        double Gaussian model, with final numbers determined by a Poisson distribution.
        
        Args:
            (...)
            outskirts_pickup_ratio (float, optional): The proportion of requests to originate 
                                                     from the outskirts. If None, uses default
                                                     time-based commute patterns. Defaults to None.
        """
        if not start_date:
            start_date = datetime.datetime.now()
        if not end_date:
            end_date = start_date + datetime.timedelta(days=1)
            
        passenger_demands = []
        demand_id_counter = 0

        current_time = start_date
        while current_time < end_date:
            # Get the current hour as a float for smoother curve calculation
            hour_of_day = current_time.hour + current_time.minute / 60.0
            
            # Calculate the average demand rate (lambda) for this specific hour
            lambda_val = self._calculate_hourly_rate(
                hour_of_day, base_rate, peak_rate, 
                morning_peak_hour, evening_peak_hour, peak_width
            )
            
            # Generate a random number of requests for this hour from the Poisson distribution
            num_requests_this_hour = np.random.poisson(lambda_val)
            print(f"[Demand Generation] Hour {hour_of_day:.2f}: Lambda={lambda_val:.2f}, Generating {num_requests_this_hour} requests.")

            for _ in range(num_requests_this_hour):
                # Generate a random timestamp within the current hour
                time_in_hour = datetime.timedelta(seconds=random.randint(0, 3599))
                timestamp = current_time.replace(minute=0, second=0, microsecond=0) + time_in_hour

                # --- Select nodes based on the urban model ---
                if outskirts_pickup_ratio is not None:
                    # Use the fixed ratio logic if provided
                    if random.random() < outskirts_pickup_ratio:
                        # Morning commute: 95% of trips are from outskirts to the CBD
                        pickup_edge = random.choice(self.outskirts_edges)
                        # 90% of these dropoffs should be in the central area
                        dropoff_edge = random.choice(self.central_edges) if random.random() < 1.0 else random.choice(self.outskirts_edges)
                    else:
                        # Reverse commute: 5% of trips are from the CBD to outskirts
                        pickup_edge = random.choice(self.central_edges)
                        # 90% of these dropoffs should be in the outskirts
                        dropoff_edge = random.choice(self.outskirts_edges) if random.random() < 1.0 else random.choice(self.central_edges)
                else:
                    # Original time-based commute logic
                    # Define peak time windows based on peak_width
                    morning_peak_start = morning_peak_hour - peak_width / 2
                    morning_peak_end = morning_peak_hour + peak_width / 2
                    evening_peak_start = evening_peak_hour - peak_width / 2
                    evening_peak_end = evening_peak_hour + peak_width / 2

                    if morning_peak_start <= hour_of_day <= morning_peak_end:
                        # Morning peak: 100% of trips are from outskirts to central
                        pickup_edge = random.choice(self.outskirts_edges)
                        dropoff_edge = random.choice(self.central_edges)
                    elif evening_peak_start <= hour_of_day <= evening_peak_end:
                        # Evening peak: Predominantly central to outskirts
                        pickup_edge = random.choice(self.central_edges) if random.random() < 0.9 else random.choice(self.outskirts_edges)
                        dropoff_edge = random.choice(self.outskirts_edges) if random.random() < 0.9 else random.choice(self.central_edges)
                    else:
                        # Off-peak: Bidirectional flow
                        if random.random() < 0.5: # 50% chance for outskirts to central
                            pickup_edge = random.choice(self.outskirts_edges)
                            dropoff_edge = random.choice(self.central_edges)
                        else: # 50% chance for central to outskirts
                            pickup_edge = random.choice(self.central_edges)
                            dropoff_edge = random.choice(self.outskirts_edges)
                
                pickup_coords = self._get_random_point_on_edge(pickup_edge)
                dropoff_coords = self._get_random_point_on_edge(dropoff_edge)

                if pickup_coords == dropoff_coords:
                    continue

                num_passengers = random.randint(1, 3)
                demand_id_counter += 1
                
                demand = {
                    'demand_id': f"D{demand_id_counter}",
                    'expected_pickup_time': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                    'pickup_node': f"({pickup_coords[0]:.2f},{pickup_coords[1]:.2f})",
                    'dropoff_node': f"({dropoff_coords[0]:.2f},{dropoff_coords[1]:.2f})",
                    'num_passengers': num_passengers,
                    'pickup_coords': pickup_coords,
                    'dropoff_coords': dropoff_coords,
                }
                passenger_demands.append(demand) # Moved inside the loop
            
            current_time += datetime.timedelta(hours=1) # Increment time by one hour after processing all requests for this hour

        return passenger_demands
    
    def save_demands_to_csv(self, demands, filename="passenger_demands.csv"):
        """Save generated demands to a clean CSV file."""
        with open(filename, 'w', newline='') as csvfile:
            fieldnames = [
                'demand_id', 'expected_pickup_time', 
                'pickup_node', 'dropoff_node',
                'num_passengers', 'estimated_travel_time_min'
            ]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for demand in demands:
                # We only need a subset of the demand dict for the CSV
                # Calculate estimated travel time if it doesn't exist
                if 'estimated_travel_time_min' not in demand:
                    # Calculate Euclidean distance as a simple estimate
                    p_x, p_y = demand['pickup_coords']
                    d_x, d_y = demand['dropoff_coords']
                    distance = ((d_x - p_x)**2 + (d_y - p_y)**2)**0.5
                    # Assume average speed of 30 km/h (0.5 km/min)
                    estimated_time = distance / 0.5
                    demand['estimated_travel_time_min'] = round(estimated_time, 1)
                
                # Create row data with only the fields needed for the CSV
                row_data = {}
                for key in fieldnames:
                    row_data[key] = demand.get(key, '')
                
                writer.writerow(row_data)
        
        print(f"Saved {len(demands)} passenger demands to {filename}")
    
    def visualize_demands(self, demands):
        """Visualize passenger demands on the grid network."""
        plt.figure(figsize=(12, 12))
        pos = {node: node for node in self.G.nodes()}
        
        # Draw the base grid network (light grey)
        nx.draw(self.G, pos, with_labels=False, node_size=5, width=0.5, node_color='lightgrey')
        
        # Draw arrows for each demand
        for demand in demands:
            p_x, p_y = demand['pickup_coords']
            d_x, d_y = demand['dropoff_coords']
            plt.arrow(
                p_x, p_y, d_x - p_x, d_y - p_y,
                head_width=0.8, head_length=1.2, fc='green', ec='green', alpha=0.6,
                length_includes_head=True
            )
        
        plt.title(f"Grid Network with {len(demands)} Passenger Demands")
        plt.xlabel("X Coordinate")
        plt.ylabel("Y Coordinate")
        plt.grid(True)
        plt.axis('on')
        plt.tight_layout()
        plt.savefig("travel_requests_map.png")
        plt.show()

if __name__ == "__main__":
    # Initialize generator (which creates the grid)
    generator = PassengerDemandGenerator(seed=42)
    
    # Generate passenger demands for the morning peak only (e.g., 7:30 AM to 9:30 AM)
    # The morning_peak_hour is 8.5 with a peak_width of 2.0, so the window is [7.5, 9.5].
    # We will generate demands for the 8th and 9th hours to capture the peak.
    start_date = datetime.datetime(2024, 1, 1, 7, 0, 0)
    end_date = datetime.datetime(2024, 1, 1, 9, 0, 0)
    
    # Generate demands using the new Gaussian model
    demands = generator.generate_passenger_demands(
        start_date=start_date, 
        end_date=end_date,
        base_rate=100,
        peak_rate=800,
        morning_peak_hour=8.0,
        evening_peak_hour=17.5,
        peak_width=2.0
    )
    
    # --- For Visualization of the demand curve ---
    hourly_counts = [0] * 24
    for d in demands:
        hour = datetime.datetime.strptime(d['expected_pickup_time'], '%Y-%m-%d %H:%M:%S').hour
        hourly_counts[hour] += 1
    
    plt.figure(figsize=(12, 6))
    plt.bar(range(24), hourly_counts, color='skyblue')
    plt.xlabel("Hour of Day")
    plt.ylabel("Number of Requests")
    plt.title("Generated Demand per Hour using Gaussian + Poisson Model")
    plt.xticks(range(24))
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig("demand_curve.png")
    print("\nSaved the demand curve visualization to 'demand_curve.png'")
    # --- End Visualization ---
    
    # Save demands to CSV
    generator.save_demands_to_csv(demands)
    
    # Print sample demands
    print(f"\nTotal demands generated: {len(demands)}")
    print("\nSample passenger demands:")
    for i in range(min(5, len(demands))):
        # Create a clean dict for printing
        printable_demand = {k: v for k, v in demands[i].items() if not k.endswith('coords')}
        print(printable_demand)
    
    # Visualize the demands on the map
    generator.visualize_demands(demands)
