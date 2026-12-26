import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

df = pd.read_csv("./output/trajectories.csv")

fig, ax = plt.subplots(figsize=(7, 7))

ax.add_patch(Circle((0, 0), 1.0, color="black", zorder=5, label="Horizon (r = 1)"))
ax.add_patch(
    Circle((0, 0), 1.5, fill=False, edgecolor="crimson", linestyle="--",
           linewidth=1.5, zorder=6, label="Photon sphere (r = 1.5)")
)

for b, group in df.groupby("b"):
    ax.plot(group["x"], group["z"], linewidth=1.4, label=f"b = {b:g}")

ax.set_xlim(-8, 8)
ax.set_ylim(-8, 8)
ax.set_aspect("equal")
ax.set_xlabel("x  (in $r_s$)")
ax.set_ylabel("z  (in $r_s$)")
ax.set_title("Null Geodesics Around a Schwarzschild Black Hole")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper left", fontsize=8.5, ncol=2)

plt.tight_layout()
plt.savefig("./figures/blackhole_trajectories.png", dpi=200)
plt.show()