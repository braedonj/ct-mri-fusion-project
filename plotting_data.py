import numpy as np
import matplotlib.pyplot as plt

# =========================
# Data
# =========================
variance = np.array([0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0])

mi = np.array([
    -0.070839773,
    -0.077730004,
    -0.080937417,
    -0.083259093,
    -0.090632211,
    -0.091445302,
    -0.090918315,
    -0.091199338,
    -0.087536316
])

dice_corrected = np.array([
    0.46242184,
    0.495070775,
    0.509948798,
    0.511485029,
    0.570967876,
    0.574368714,
    0.572296443,
    0.574284789,
    0.543986281
])

dice_baseline = 0.17616282

# =========================
# Plot
# =========================
fig, ax1 = plt.subplots(figsize=(8, 5))

# --- Dice (left axis) ---
ax1.plot(
    variance,
    dice_corrected,
    marker='o',
    color='tab:blue',
    label='Dice Corrected'
)

ax1.axhline(
    dice_baseline,
    linestyle='--',
    color='gray',
    label='Dice Baseline'
)

ax1.set_xlabel("Gaussian Variance")
ax1.set_ylabel("Dice")
ax1.set_title("CT–MRI Fusion Performance vs Gaussian Variance")

# --- MI (right axis) ---
ax2 = ax1.twinx()
ax2.plot(
    variance,
    mi,
    marker='s',
    color='tab:red',
    label='Mutual Information'
)
ax2.set_ylabel("Mutual Information")

# =========================
# Combined legend
# =========================
lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="best")

ax1.grid()

plt.tight_layout()
plt.savefig("results/variance_vs_metrics.png", dpi=300, bbox_inches="tight")