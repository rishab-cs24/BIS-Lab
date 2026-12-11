import numpy as np
import matplotlib.pyplot as plt

# ==========================================================
# 1. SOLAR MODEL DEFINITION (Objective Function)
# ==========================================================
# We define a standard geometric model to estimate hourly solar radiation
# on a tilted surface. Our goal is to maximize total daily solar energy.

# Constants for a representative location (e.g., Latitude 35° N)
LATITUDE = np.radians(35.0)
DECLINATION = np.radians(23.45)  # Summer solstice representation

# Design Variables: 
# beta (tilt angle): [0, 90] degrees
# delta (azimuth angle): [-90, 90] degrees (where 0 is facing directly South)

def solar_radiation_model(beta_deg, delta_deg):
    """
    Computes the daily solar energy (Wh/m^2) received by a PV panel
    with tilt angle beta and azimuth angle delta.
    """
    beta = np.radians(beta_deg)
    gamma = np.radians(delta_deg) # Azimuth
    
    # Hourly simulation from sunrise to sunset (hour angle h)
    # Solar constant I_sc approx 1367 W/m^2; Atmospheric transmittance approx 0.7
    I_sc = 1367.0
    tau = 0.7
    
    total_energy = 0.0
    # Hour angle from -6 to +6 (6 AM to 6 PM)
    for h_deg in np.arange(-90, 91, 15):
        h = np.radians(h_deg)
        
        # Solar altitude angle (alpha_s) and zenith angle (theta_z)
        sin_alpha = np.sin(DECLINATION) * np.sin(LATITUDE) + np.cos(DECLINATION) * np.cos(LATITUDE) * np.cos(h)
        if sin_alpha <= 0:
            continue  # Sun is below horizon
            
        alpha_s = np.arcsin(sin_alpha)
        theta_z = np.pi/2 - alpha_s
        
        # Solar azimuth angle (gamma_s)
        cos_gamma_s = (np.sin(DECLINATION) * np.cos(LATITUDE) - np.cos(DECLINATION) * np.sin(LATITUDE) * np.cos(h)) / np.cos(alpha_s)
        cos_gamma_s = np.clip(cos_gamma_s, -1.0, 1.0)
        gamma_s = np.sign(h) * np.arccos(cos_gamma_s)
        
        # Cosine of angle of incidence (theta) on the tilted surface
        cos_theta = (np.sin(alpha_s) * np.cos(beta) + 
                     np.cos(alpha_s) * np.sin(beta) * np.cos(gamma_s - gamma))
        
        if cos_theta > 0:
            # Direct beam radiation on tilted surface
            I_dir = I_sc * (tau ** (1.0 / np.sin(alpha_s))) * cos_theta
            total_energy += I_dir * 1.0  # 1 hour interval
            
    return total_energy

# ==========================================================
# 2. CELLULAR GENETIC ALGORITHM (cGA) PARAMETERS
# ==========================================================
# 1. Initialize a population of N cells arranged in a cellular grid (e.g., L x L)
GRID_L = 10
N_CELLS = GRID_L * GRID_L
MAX_ITER = 50
MUTATION_RATE = 0.15
MUTATION_STDEV = 5.0  # Degrees

# Limits of decision variables
BETA_MIN, BETA_MAX = 0.0, 90.0
DELTA_MIN, DELTA_MAX = -90.0, 90.0

# 2. Randomly initialize the solution of each cell [beta, delta]
np.random.seed(42)
grid_solutions = np.zeros((GRID_L, GRID_L, 2))
grid_solutions[:, :, 0] = np.random.uniform(BETA_MIN, BETA_MAX, (GRID_L, GRID_L))
grid_solutions[:, :, 1] = np.random.uniform(DELTA_MIN, DELTA_MAX, (GRID_L, GRID_L))

# 3. Evaluate the fitness of each cell
grid_fitness = np.zeros((GRID_L, GRID_L))
for r in range(GRID_L):
    for c in range(GRID_L):
        grid_fitness[r, c] = solar_radiation_model(grid_solutions[r, c, 0], grid_solutions[r, c, 1])

# 4. Define the neighborhood structure for each cell (L5 neighborhood / von Neumann)
def get_neighbors(r, c):
    """Returns the 4-cardinal neighbors using periodic boundary conditions."""
    neighbors = []
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr = (r + dr) % GRID_L
        nc = (c + dc) % GRID_L
        neighbors.append((nr, nc))
    return neighbors

# ==========================================================
# 3. cGA OPTIMIZATION LOOP
# ==========================================================
best_fitness_history = []

for iteration in range(MAX_ITER):
    new_grid_solutions = grid_solutions.copy()
    new_grid_fitness = grid_fitness.copy()
    
    # a. FOR each cell in the population (in parallel / row-by-row simulation)
    for r in range(GRID_L):
        for c in range(GRID_L):
            current_sol = grid_solutions[r, c]
            current_fit = grid_fitness[r, c]
            
            # i. Select neighboring cells
            neighs = get_neighbors(r, c)
            
            # ii. Apply genetic operators (Selection, Crossover, Mutation)
            # Selection: Tournament selection among neighbors
            competitors = [grid_solutions[nr, nc] for nr, nc in neighs]
            competitors_fit = [grid_fitness[nr, nc] for nr, nc in neighs]
            
            parent1 = competitors[np.argmax(competitors_fit)]
            parent2 = current_sol
            
            # Crossover (Arithmetic blending)
            alpha_cross = np.random.uniform(0.1, 0.9)
            child = alpha_cross * parent1 + (1 - alpha_cross) * parent2
            
            # Mutation
            if np.random.rand() < MUTATION_RATE:
                child[0] += np.random.normal(0, MUTATION_STDEV)
                child[1] += np.random.normal(0, MUTATION_STDEV)
                
            # Keep variables within limits
            child[0] = np.clip(child[0], BETA_MIN, BETA_MAX)
            child[1] = np.clip(child[1], DELTA_MIN, DELTA_MAX)
            
            # iv. Evaluate fitness of the new solution
            child_fit = solar_radiation_model(child[0], child[1])
            
            # v. Compare and vi. Replace if better
            if child_fit > current_fit:
                new_grid_solutions[r, c] = child
                new_grid_fitness[r, c] = child_fit
                
    # b. Update the population
    grid_solutions = new_grid_solutions
    grid_fitness = new_grid_fitness
    
    # c. Find the best solution in the population
    flat_idx = np.argmax(grid_fitness)
    best_r, best_c = np.unravel_index(flat_idx, grid_fitness.shape)
    best_fitness_history.append(grid_fitness[best_r, best_c])

# ==========================================================
# 4. RESULTS AND VISUALIZATION
# ==========================================================
best_sol = grid_solutions[best_r, best_c]
best_fit = grid_fitness[best_r, best_c]

print("========== CELLULAR GA OPTIMIZATION RESULTS ==========")
print(f"Optimal Panel Tilt Angle (Beta) : {best_sol[0]:.2f}°  (Limits: [0, 90])")
print(f"Optimal Panel Azimuth (Delta)    : {best_sol[1]:.2f}°  (Limits: [-90, 90])")
print(f"Maximum Daily Solar Harvested    : {best_fit:.2f} Wh/m^2\n")

# Create subplots for visualization
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# 1. Convergence curve
axes[0].plot(best_fitness_history, color='green', linewidth=2.5)
axes[0].set_title("Cellular GA Convergence")
axes[0].set_xlabel("Generations / Iterations")
axes[0].set_ylabel("Max Harvested Solar Energy (Wh/m^2)")
axes[0].grid(True, linestyle='--', alpha=0.6)

# 2. Fitness distribution over the cellular grid
im = axes[1].imshow(grid_fitness, cmap='YlOrRd', origin='lower')
axes[1].set_title("Final Grid Cell Fitness Heatmap")
fig.colorbar(im, ax=axes[1], label='Wh/m^2')
axes[1].set_xlabel("Grid Column")
axes[1].set_ylabel("Grid Row")

plt.tight_layout()
plt.show()
