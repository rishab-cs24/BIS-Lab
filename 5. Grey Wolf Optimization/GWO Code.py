import numpy as np
import matplotlib.pyplot as plt

# ==========================================================
# 1. PROBLEM DEFINITION: ECONOMIC LOAD DISPATCH
# ==========================================================
# Cost function for each unit: F_i(P_i) = a_i * P_i^2 + b_i * P_i + c_i
# (Using standard coefficients where a_i is corresponding to q_i in user prompt)

# Generator characteristics: [min_power, max_power, a (quadratic), b (linear), c (constant)]
generators = [
    [50.0, 200.0, 0.008, 2.0, 25.0],   # Unit 1
    [100.0, 400.0, 0.006, 1.8, 30.0],  # Unit 2
    [100.0, 450.0, 0.005, 2.1, 40.0]   # Unit 3
]

NUM_UNITS = len(generators)
P_MIN = np.array([gen[0] for gen in generators])
P_MAX = np.array([gen[1] for gen in generators])
COEFF_A = np.array([gen[2] for gen in generators])
COEFF_B = np.array([gen[3] for gen in generators])
COEFF_C = np.array([gen[4] for gen in generators])

DEMAND = 700.0  # Required electrical demand in MW
PENALTY_COEFF = 1000.0  # Penalty factor for demand mismatch

def calculate_fuel_cost(positions):
    """Calculates total fuel cost for a given power dispatch."""
    costs = COEFF_A * (positions**2) + COEFF_B * positions + COEFF_C
    return np.sum(costs)

def fitness_function(positions):
    """
    Evaluates fitness (minimization of cost + demand constraint violation penalty).
    GWO typically minimizes; we will define fitness as negative total cost 
    or simply run a minimizing formulation for GWO.
    """
    # Clip positions to physical operational limits
    clamped_positions = np.clip(positions, P_MIN, P_MAX)
    
    # Calculate Fuel Cost
    fuel_cost = calculate_fuel_cost(clamped_positions)
    
    # Calculate constraint violation
    total_power = np.sum(clamped_positions)
    mismatch = abs(total_power - DEMAND)
    
    # Total cost with constraint penalty
    fitness_value = fuel_cost + PENALTY_COEFF * (mismatch ** 2)
    return fitness_value

# ==========================================================
# 2. GREY WOLF OPTIMIZATION PARAMETERS
# ==========================================================
N = 40                 # Number of grey wolves
MAX_ITER = 100         # Maximum iterations
dim = NUM_UNITS        # Decision variables (Power output of each generator)

np.random.seed(42)

# 1. Initialize a population of N grey wolves randomly within boundaries
wolves = np.zeros((N, dim))
for i in range(dim):
    wolves[:, i] = np.random.uniform(P_MIN[i], P_MAX[i], N)

# Initialize positions of Alpha, Beta, and Delta
alpha_pos = np.zeros(dim)
alpha_score = float('inf')

beta_pos = np.zeros(dim)
beta_score = float('inf')

delta_pos = np.zeros(dim)
delta_score = float('inf')

# 2. Evaluate initial fitness
for i in range(N):
    fit = fitness_function(wolves[i])
    
    # 3. Identify Alpha, Beta, and Delta wolves
    if fit < alpha_score:
        delta_score = beta_score
        delta_pos = beta_pos.copy()
        beta_score = alpha_score
        beta_pos = alpha_pos.copy()
        alpha_score = fit
        alpha_pos = wolves[i].copy()
    elif fit < beta_score:
        delta_score = beta_score
        delta_pos = beta_pos.copy()
        beta_score = fit
        beta_pos = wolves[i].copy()
    elif fit < delta_score:
        delta_score = fit
        delta_pos = wolves[i].copy()

history = [alpha_score]

# ==========================================================
# 3. GWO OPTIMIZATION LOOP
# ==========================================================
for iteration in range(MAX_ITER):
    # a. Update parameter a linearly from 2 to 0
    a = 2.0 - iteration * (2.0 / MAX_ITER)
    
    # b. FOR each wolf in the population
    for i in range(N):
        # Update positions using Alpha, Beta, and Delta
        X = wolves[i].copy()
        
        # X1 (Alpha-guided update)
        r1, r2 = np.random.random(dim), np.random.random(dim)
        A1 = 2 * a * r1 - a
        C1 = 2 * r2
        D_alpha = np.abs(C1 * alpha_pos - X)
        X1 = alpha_pos - A1 * D_alpha
        
        # X2 (Beta-guided update)
        r1, r2 = np.random.random(dim), np.random.random(dim)
        A2 = 2 * a * r1 - a
        C2 = 2 * r2
        D_beta = np.abs(C2 * beta_pos - X)
        X2 = beta_pos - A2 * D_beta
        
        # X3 (Delta-guided update)
        r1, r2 = np.random.random(dim), np.random.random(dim)
        A3 = 2 * a * r1 - a
        C3 = 2 * r2
        D_delta = np.abs(C3 * delta_pos - X)
        X3 = delta_pos - A3 * D_delta
        
        # iii. Update the position of the wolf (Average position)
        new_position = (X1 + X2 + X3) / 3.0
        
        # Keep within boundaries
        new_position = np.clip(new_position, P_MIN, P_MAX)
        
        # iv. Evaluate fitness of the new position
        fit = fitness_function(new_position)
        wolves[i] = new_position
        
    # c. Update Alpha, Beta, and Delta based on new fitness values
    for i in range(N):
        fit = fitness_function(wolves[i])
        
        if fit < alpha_score:
            delta_score = beta_score
            delta_pos = beta_pos.copy()
            beta_score = alpha_score
            beta_pos = alpha_pos.copy()
            alpha_score = fit
            alpha_pos = wolves[i].copy()
        elif fit < beta_score:
            delta_score = beta_score
            delta_pos = beta_pos.copy()
            beta_score = fit
            beta_pos = wolves[i].copy()
        elif fit < delta_score:
            delta_score = fit
            delta_pos = wolves[i].copy()
            
    history.append(alpha_score)

# ==========================================================
# 4. RESULTS AND VISUALIZATION
# ==========================================================
optimal_dispatch = np.clip(alpha_pos, P_MIN, P_MAX)
actual_generation = np.sum(optimal_dispatch)
final_fuel_cost = calculate_fuel_cost(optimal_dispatch)

print("========== GREY WOLF OPTIMIZATION RESULTS ==========")
print(f"Target Demand: {DEMAND} MW")
print(f"Actual Dispatched Power: {actual_generation:.3f} MW")
print(f"Demand Mismatch: {abs(actual_generation - DEMAND):.5f} MW")
print(f"Total Optimal Fuel Cost: ${final_fuel_cost:.2f}/hr\n")

for i in range(NUM_UNITS):
    print(f"Generator {i+1}:")
    print(f"  - Output: {optimal_dispatch[i]:.2f} MW  (Limits: [{P_MIN[i]}, {P_MAX[i]}])")
    print(f"  - Cost: ${COEFF_A[i]*(optimal_dispatch[i]**2) + COEFF_B[i]*optimal_dispatch[i] + COEFF_C[i]:.2f}/hr")

# Plot optimization convergence
plt.figure(figsize=(10, 5))
plt.plot(history, color='darkorange', linewidth=2)
plt.title("GWO Convergence Curve (Economic Load Dispatch)")
plt.xlabel("Iterations")
plt.ylabel("Best Fitness (Cost + Mismatch Penalty)")
plt.yscale("log")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.show()
