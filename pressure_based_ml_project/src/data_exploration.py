import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("data/pipe_flow_data.csv")

print(data.describe())

plt.scatter(data['velocity'], data['pressure_drop'], alpha=0.4)
plt.xlabel("Velocity (m/s)")
plt.ylabel("Pressure Drop (Pa)")
plt.title("Velocity vs Pressure Drop")
plt.grid()
plt.savefig("plots/velocity_vs_pressure_drop.png", dpi=300, bbox_inches="tight")
plt.close()