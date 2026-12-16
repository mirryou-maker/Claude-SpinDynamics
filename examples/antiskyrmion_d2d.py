"""Anisotropic interfacial DMI: skyrmion vs antiskyrmion stability (physics check).

PMA film with AnisotropicInterfacialDMIField(Dx, Dy):
  * Dx = Dy  (isotropic interfacial DMI): BOTH seeds (skyrmion, antiskyrmion)
              relax to the Neel skyrmion (same sign of Q) -- the antiskyrmion
              seed is converted, it is not a stable object.
  * Dx = -Dy (D2d-type): BOTH seeds relax to the antiskyrmion (opposite sign
              of Q) -- the skyrmion seed is converted.

Seeds are relaxed with damped LLG (RK4, alpha=0.2, 0.5 ns); we report the final
topological charge Q (this code's sign convention: the "charge=+1, pol=-1"
Neel skyrmion has Q = -1) and E_DMI. Usage:  python examples/antiskyrmion_d2d.py [--gpu]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from micromag_locate import add_micromag_to_path
add_micromag_to_path()
import micromag as mm

GPU = "--gpu" in sys.argv
n, dx = 72, 3.5e-9
g = mm.StructuredGrid(n, n, 1, dx, dx, 1e-9)
mat = mm.Material()
mat.Ms, mat.A_exchange, mat.K_uniaxial = 6.0e5, 1.5e-11, 0.6e6
mat.easy_axis, mat.alpha = mm.Vec3(0, 0, 1), 0.2
D = 3.0e-3
R = 32e-9


def run(Dx, Dy, seed):
    m = seed(g)
    if GPU:
        demag, exch = mm.DemagFieldGPU(g), mm.ExchangeFieldGPU(g)
        aniso = mm.UniaxialAnisotropyFieldGPU(g)
        dmi = mm.AnisotropicInterfacialDMIFieldGPU(g, Dx, Dy)
        fs = mm.FieldSumGPU()
        for f in (exch, aniso, dmi):
            fs.add(f)
        integ = mm.RK4IntegratorGPU(g, 5e-13)
        integ.upload(m)
        for _ in range(1000):
            integ.step(mat, demag, fs)
        integ.download(m)
        E = sum(f.energy(m, mat) for f in (dmi,))
    else:
        heff = mm.EffectiveFieldSum()
        dmi = mm.AnisotropicInterfacialDMIField(Dx, Dy)
        for f in (mm.DemagField(g), mm.ExchangeField(mm.BoundaryCondition.Neumann),
                  mm.UniaxialAnisotropyField(), dmi):
            heff.add(f)
        mm.run(mm.RK4Integrator(dt=5e-13), m, mat, heff, t_total=0.5e-9)
        E = dmi.energy(m, mat)
    return mm.topological_charge_Q(m), E


seeds = {
    "skyrmion   (charge=+1)": lambda g: mm.neel_skyrmion(g, R, charge=+1, pol=-1),
    "antiskyrm. (charge=-1)": lambda g: mm.neel_skyrmion(g, R, charge=-1, pol=-1),
}
for label, (Dx, Dy) in (("isotropic Dx=Dy=D", (D, D)), ("D2d       Dx=-Dy=D", (D, -D))):
    print(f"--- {label}  (D = {D*1e3:.1f} mJ/m^2) ---")
    for name, seed in seeds.items():
        Q, E = run(Dx, Dy, seed)
        print(f"  seed {name}:  final Q = {Q:+.3f}   E_DMI = {E:+.3e} J")
