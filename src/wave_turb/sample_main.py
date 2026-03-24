import matplotlib.pyplot as plt
import numpy as np
from utils.project_utils import get_project_root
from wave_turb.decomp import dmd

# Loading the data
root_path = get_project_root()
data_path = f"{root_path}/data/adv_sample.npy"
data = np.load(data_path, allow_pickle=True).item()

# Applying the decomposition
out = dmd(
    u=data["velx"],
    v=data["vely"],
    w=data["velz"],
    fs=8,
    f_wave_low=0.2,
    f_wave_high=0.4,
    return_time_series=True
)

#%% Making a plot -- always specify non-default parameters
params = {
    "axes.labelsize": 16,
    "font.size": 16,
    "legend.fontsize": 12,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": "Computer Modern",
    "axes.grid": False,
}
plt.rcParams.update(params)

x = np.arange(len(out["u_turb"]))
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(x, out["u_turb"], label="Turbulent")
ax.plot(x, out["u_wave"], label="Wave", alpha=0.8)
ax.legend()
ax.set_xlabel("Sample Number")
ax.set_ylabel(f"Velocity (m/s)")
fig.autofmt_xdate()
plt.show()

