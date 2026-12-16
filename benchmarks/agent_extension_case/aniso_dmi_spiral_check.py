"""Independent check of AnisotropicInterfacialDMIField: relaxed cycloid period and sense.
1-D chain along x (Dx only matters) or along y (Dy only matters), no anisotropy, no demag.
Continuum ground state: cycloid with k = D/(2A), lambda = 4*pi*A/|D|; sense set by sign of D.
Seed: cycloid with 1.4x the expected period; relax with damped LLG (RK45); measure k in the interior."""
import sys, math, numpy as np
sys.path.insert(0, sys.argv[1])
import micromag as mm
A, D, Ms = 1.5e-11, 3.0e-3, 6e5
d, N = 0.5e-9, 600
lam_th = 4*math.pi*A/D
SEEDF = float(sys.argv[3]) if len(sys.argv)>3 else 1.4
def run(axis, Dx, Dy, iso=False):
    g = mm.StructuredGrid(N,1,1,d,d,d) if axis=="x" else mm.StructuredGrid(1,N,1,d,d,d)
    mat = mm.Material(); mat.Ms, mat.A_exchange, mat.K_uniaxial, mat.alpha = Ms, A, 0.0, 0.5
    m = mm.VectorField3D(g); k0 = 2*math.pi/(SEEDF*lam_th)
    for i in range(N):
        th = k0*i*d
        if axis=="x": m[i] = mm.Vec3(math.sin(th), 0, math.cos(th))
        else:         m[i] = mm.Vec3(0, math.sin(th), math.cos(th))
    heff = mm.EffectiveFieldSum()
    heff.add(mm.ExchangeField(mm.BoundaryCondition.Neumann))
    heff.add(mm.InterfacialDMIField(Dx) if iso else mm.AnisotropicInterfacialDMIField(Dx, Dy))
    mm.run(mm.RK45Integrator(), m, mat, heff, t_total=float(sys.argv[2]) if len(sys.argv)>2 else 3e-9)
    comp = 0 if axis=="x" else 1
    th = np.unwrap([math.atan2([m[i].x, m[i].y][comp], m[i].z) for i in range(N)])
    sl = np.polyfit(np.arange(N//4, 3*N//4)*d, th[N//4:3*N//4], 1)[0]
    return 2*math.pi/abs(sl), math.copysign(1, sl)
print(f"theory lambda = {lam_th*1e9:.3f} nm")
for label, axis, Dx, Dy, iso in [("iso InterfacialDMI, x", "x", D, D, True),
                                 ("aniso Dx=D, along x", "x", D, -D, False),
                                 ("aniso Dy=-D, along y","y", D, -D, False),
                                 ("aniso Dy=+D, along y","y", D, D, False),
                                 ("iso InterfacialDMI, y","y", D, D, True)]:
    lam, s = run(axis, Dx, Dy, iso)
    print(f"{label:24s} lambda = {lam*1e9:7.3f} nm ({(lam/lam_th-1)*100:+.2f}%)  sense {s:+.0f}")
