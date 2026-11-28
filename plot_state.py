import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

PNG = Path("Wksp/dnc_5/preview.png")

def state_dat():
    """Tecplot file for this case. config.json ite selects the iteration the card just wrote."""
    ite = 10
    cfg = Path("config.json")
    if cfg.is_file():
        with cfg.open() as handle:
            ite = int(json.load(handle)["ite"])
    return Path("Wksp/dnc_5") / f"state_atcenter_ite{ite}.dat"
IM, JM = 300, 150

def load_tecplot(path):
    rows = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s[0].isalpha() or s.startswith('"') or "=" in s.split()[0]:
                continue
            parts = s.replace(",", " ").split()
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                continue
    return np.asarray(rows)

def plot_fields(data, out, im=IM, jm=JM):
    x1, y1 = data[:, 0], data[:, 1]
    rho1 = data[:, 2]
    u1 = data[:, 3] / np.maximum(rho1, 1e-30)

    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True, constrained_layout=True)

    if data.shape[0] == im * jm:
        x = x1.reshape(im, jm)
        y = y1.reshape(im, jm)
        rho = rho1.reshape(im, jm)
        u = u1.reshape(im, jm)
        if abs(x[0, -1] - x[0, 0]) > abs(x[-1, 0] - x[0, 0]):
            x, y, rho, u = x.T, y.T, rho.T, u.T
        p0 = ax[0].pcolormesh(x, y, rho, shading="auto", cmap="viridis")
        p1 = ax[1].pcolormesh(x, y, u, shading="auto", cmap="RdBu_r")
        fig.colorbar(p0, ax=ax[0], label="density")
        fig.colorbar(p1, ax=ax[1], label="u")
    else:
        t0 = ax[0].tricontourf(x1, y1, rho1, levels=24, cmap="viridis")
        t1 = ax[1].tricontourf(x1, y1, u1, levels=24, cmap="RdBu_r")
        fig.colorbar(t0, ax=ax[0], label="density")
        fig.colorbar(t1, ax=ax[1], label="u")

    ax[0].set_title("Density")
    ax[1].set_title("Streamwise velocity u")
    ax[1].set_xlabel("x")
    ax[0].set_ylabel("y")
    ax[1].set_ylabel("y")
    fig.savefig(out, dpi=160)
    plt.close(fig)

if __name__ == "__main__":
    data = load_tecplot(state_dat())
    print("shape", data.shape)
    plot_fields(data, PNG)
    print("wrote", PNG)
