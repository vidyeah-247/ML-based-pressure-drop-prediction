import numpy as np
import pandas as pd

np.random.seed(42)
n_samples = 4000

velocity = np.random.uniform(0.2, 5.0, n_samples)      # m/s
diameter = np.random.uniform(0.01, 0.1, n_samples)     # m
length = np.random.uniform(1, 50, n_samples)           # m
density = np.random.uniform(950, 1050, n_samples)      # kg/m3
viscosity = np.random.uniform(0.0008, 0.0015, n_samples)  # Pa.s

Re = (density * velocity * diameter) / viscosity

friction_factor = np.where(
    Re < 2300,
    64 / Re,
    0.3164 * Re ** (-0.25)
)

pressure_drop = friction_factor * (length / diameter) * (density * velocity**2 / 2)

data = pd.DataFrame({
    'velocity': velocity,
    'diameter': diameter,
    'length': length,
    'density': density,
    'viscosity': viscosity,
    'Reynolds_number': Re,
    'pressure_drop': pressure_drop
})

data.to_csv("data/pipe_flow_data.csv", index=False)
print("Dataset generated successfully!")