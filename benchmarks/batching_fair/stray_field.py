"""Stray (dipolar) field that tiled neighbours exert on a magnet (crosstalk size).

Geometry = fair_common NB31 free layer (n x n cells of 5 x 5 x 1.5 nm), tiled on
a square lattice with pitch n + gap.  All neighbours uniformly magnetised +z
(the initial state of a P_sw run).  Field evaluated at every cell of the central
magnet as a sum of cell point dipoles (cell 5 nm << distance >= 80 nm, so the
point-dipole error is < 1 %).  Reported: mean H_z over the central magnet, from
the 8 nearest neighbours and from a 15 x 15 lattice, in A/m and relative to the
thin-film effective anisotropy field H_K,eff = 2 Ku/(mu0 Ms) - Ms.

Usage: python stray_field.py  -> results/stray_field.json
"""
import json
from pathlib import Path

import numpy as np

import fair_common as fc

MU0 = 4e-7 * np.pi


def field_on_centre(n, gap, half=7):
    pitch = n + gap
    c = (np.arange(n) + 0.5) * fc.DX                      # cell centres within a magnet
    X, Y = np.meshgrid(c, c, indexing="ij")
    tgt = np.stack([X.ravel(), Y.ravel()], 1)             # central magnet cells
    mcell = fc.MS * fc.DX * fc.DY * fc.DZ                 # cell moment [A m^2]
    res = {}
    for label, rng in (("nn8", 1), ("lattice", half)):
        Hz = np.zeros(len(tgt))
        for i in range(-rng, rng + 1):
            for j in range(-rng, rng + 1):
                if i == 0 and j == 0:
                    continue
                src = tgt + np.array([i * pitch * fc.DX, j * pitch * fc.DY])
                d = tgt[:, None, :] - src[None, :, :]       # in-plane separation, z = 0
                r = np.sqrt((d ** 2).sum(-1))
                Hz += (-mcell / (4 * np.pi * r ** 3)).sum(1)  # m || z, r in plane
        res[label] = {"Hz_mean_A_per_m": float(Hz.mean()),
                      "Hz_min": float(Hz.min()), "Hz_max": float(Hz.max())}
    return res


def main():
    HK = 2 * fc.KU / (MU0 * fc.MS) - fc.MS
    out = {"H_K_eff_A_per_m": HK, "cases": []}
    for n in (16, 32, 64):
        for gmult in (1, 3):
            gap = gmult * n
            r = field_on_centre(n, gap)
            r.update(n=n, gap_cells=gap, gap_over_size=gmult,
                     ratio_lattice_to_HK=r["lattice"]["Hz_mean_A_per_m"] / HK)
            out["cases"].append(r)
            print(n, gap, r["nn8"]["Hz_mean_A_per_m"], r["lattice"]["Hz_mean_A_per_m"],
                  r["ratio_lattice_to_HK"])
    p = Path(__file__).resolve().parent / "results" / "stray_field.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
