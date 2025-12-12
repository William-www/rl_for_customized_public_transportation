"""
Central configuration file for the GA + RL hybrid system.
All major parameters should be defined here to ensure consistency across scripts.
"""

# ==============================================================================
#  General Simulation Parameters
# ==============================================================================
SEED = 42
N_VEHICLES = 210

# Vehicle capacity for both GA and RL (now aligned at 40)
# Both systems now use the same capacity for fair comparison
VEHICLE_CAPACITY = 40

SIMULATION_START_HOUR = 7
SIMULATION_DURATION_HOURS = 2
op_cost_per_km = 4.0 # 每公里车辆运营成本

# ==============================================================================
#  File Paths
# ==============================================================================
GA_PLAN_PATH = "ga_plan.pkl"

# ==============================================================================
#  GA Parameters (from ga_test.py)
# ==============================================================================
# --- Problem Parameters ---
LATEST_PICKUP_DELAY_MINS = 10
DEPOT_NODE = (0, 0)
MAX_VEHICLE_ROUTE_DURATION_HOURS = 3.5

# --- Demand Generation Parameters ---
BASE_RATE = 100
PEAK_RATE = 1500
MORNING_PEAK_HOUR = 8
EVENING_PEAK_HOUR = 18
PEAK_WIDTH = 2.0
OUTSKIRTS_PICKUP_RATIO = 1.0

# --- Objective Function Parameters ---
AVERAGE_SPEED_KMH = 30.0
W_EXCESS_DISTANCE = 1.0
W_WAIT = 1.0
W_RIDE = 0.6
W_LATE = 2.0
W_EMPTY = 0.6
W_SHARING_REWARD = 20
W_SKIP = 350

# --- Genetic Algorithm Parameters ---
POPULATION_SIZE = 200
N_GENERATIONS = 10
MUTATION_RATE = 0.15
TOURNAMENT_SIZE = 3
ELITISM_COUNT = 3
N_DEPOTS = 50

# ==============================================================================
#  GA Parameters (for Paper Replication)
# ==============================================================================
# These parameters are based on the paper being replicated.
# Passenger cost parameter (Value of in-vehicle time)
MU_P = 20  # ¥/h

# Operator fixed cost parameter (per vehicle per hour of operation)
MU_F = 100 # ¥/h

# Operator running cost parameter (per vehicle per hour of driving)
MU_R = 250 # ¥/vehicle-hour

# Average vehicle speed (km/h). Note: This exists as AVERAGE_SPEED_KMH.
# We will use the existing parameter for consistency.
# V = 30

# Time penalty for each passenger boarding/alighting event
T1_STOP_TIME_SECONDS = 1 # seconds

# Weights for the objective function
OMEGA_1 = 0.4 # Weight for passenger cost (Cp)
OMEGA_2 = 0.6 # Weight for operator cost (Cb)

# --- Genetic Algorithm Hyperparameters for Replication ---
REP_POPULATION_SIZE = 100
REP_N_GENERATIONS = 150
REP_CROSSOVER_RATE = 0.7
REP_MUTATION_RATE = 0.2
# Note: The paper does not specify tournament size or elitism.
# We will use the existing values (TOURNAMENT_SIZE, ELITISM_COUNT) for now.


# ==============================================================================
#  RL Parameters (from train_ppo.py)
# ==============================================================================
# --- Training Hyperparameters ---
MAX_EPISODES = 150  # Increased from 100 for stability, reduced from 200 for efficiency
MAX_TIMESTEPS = 1000 # Max steps per episode. Should be > number of dynamic requests.
UPDATE_TIMESTEP = 200
K_EPOCHS = 10
EPS_CLIP = 0.2
GAMMA = 0.99
LR = 0.0003

# --- Logging and Stopping ---
SOLVED_REWARD = 30000
LOG_INTERVAL = 10
RENDER = False

# --- RL Profit Calculation Weights ---
# These weights control how profit is calculated from components:
# profit = w_fare * fare - w_op_cost * op_cost - w_time_cost * time_cost
W_FARE = 1.0           # Weight for ticket revenue (keep at 1.0)
W_OP_COST = 1.0        # Weight for vehicle operating cost (keep at 1.0)
W_TIME_COST = 1.0      # Weight for passenger time cost (INCREASED from 0.1 for realism)
                       # 0.1 = Ignore passenger discomfort (operator-biased)
                       # 1.0 = Full economic value of passenger time (realistic)

# --- RL Reward Shaping (Additional Bonuses/Penalties) ---
# These are ADDED to the profit-based reward to encourage/discourage behaviors
# Setting all to 0.0 = Pure profit-based learning (no artificial shaping)
W_SERVICE_REWARD = 0.0      # Bonus for serving requests (disabled for pure profit)
W_ACCEPTANCE_BONUS = 0.0    # Bonus for accepting (disabled for pure profit)  
W_REJECTION_PENALTY = 0.0   # Penalty for rejecting (disabled for pure profit)

# --- RL Request Generation ---
RL_REQUEST_PEAK_RATE = 300
RL_SEED = 43 # Use a different seed for dynamic requests to ensure variability 