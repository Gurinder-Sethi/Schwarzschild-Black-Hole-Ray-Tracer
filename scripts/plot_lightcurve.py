import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("output/lightcurve.csv")

f_delay = df["flux_delay"] / df["flux_delay"].mean()
f_nodelay = df["flux_nodelay"] / df["flux_nodelay"].mean()

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(df["t_over_P"], f_delay, linewidth=2.0, label=f"With light-travel delay (max/min = {df['flux_delay'].max()/df['flux_delay'].min():.3f})")
ax.plot(df["t_over_P"], f_nodelay, linewidth=1.8, linestyle="--", label=f"Without delay (max/min = {df['flux_nodelay'].max()/df['flux_nodelay'].min():.3f})")

ax.set_xlabel("Orbital phase  $t / P$")
ax.set_ylabel("Normalised bolometric flux")
ax.set_title("Orbiting Hot Spot Light Curve ($r_0 = 5\\,r_s$, $e = 20^\\circ$)")
ax.set_xlim(0, 1)
ax.grid(True, alpha=0.3)
ax.legend()

plt.tight_layout()
plt.savefig("figures/lightcurve.png", dpi=200)
plt.show()
