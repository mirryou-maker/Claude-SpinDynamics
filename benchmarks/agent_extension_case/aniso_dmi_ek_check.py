"""Independent check: interior energy density of imposed cycloids, exchange + (anisotropic) DMI.
Minimum over signed k should sit at tan(k d) = -D_eff d/(2A) (discrete lattice), |k| ~ |D|/(2A)."""
import sys, math, numpy as np
sys.path.insert(0, sys.argv[1]); import micromag as mm
A, D, Ms, d, N = 1.5e-11, 3.0e-3, 6e5, 0.5e-9, 400
mat = mm.Material(); mat.Ms, mat.A_exchange = Ms, A
def w_int(axis, k, dmi):
    g = mm.StructuredGrid(N,1,1,d,d,d) if axis=="x" else mm.StructuredGrid(1,N,1,d,d,d)
    m = mm.VectorField3D(g)
    for i in range(N):
        th = k*i*d
        m[i] = mm.Vec3(math.sin(th),0,math.cos(th)) if axis=="x" else mm.Vec3(0,math.sin(th),math.cos(th))
    ex = mm.ExchangeField(mm.BoundaryCondition.Neumann)
    E1, E2 = ex.energy_density(m, mat), dmi.energy_density(m, mat)
    ij = (lambda i: (i,0,0)) if axis=="x" else (lambda i: (0,i,0)); e = np.array([E1.at(*ij(i)) for i in range(N)]); q = np.array([E2.at(*ij(i)) for i in range(N)])
    s = slice(N//4, 3*N//4); return (e[s]+q[s]).mean()
kth = D/(2*A)
ks = np.linspace(-2*kth, 2*kth, 401)
for label, axis, dmi, Deff in [("iso Interfacial, x", "x", mm.InterfacialDMIField(D), D),
                               ("aniso(D,-D), x",     "x", mm.AnisotropicInterfacialDMIField(D,-D), D),
                               ("aniso(D,-D), y",     "y", mm.AnisotropicInterfacialDMIField(D,-D), -D),
                               ("aniso(D,+D), y",     "y", mm.AnisotropicInterfacialDMIField(D, D), D),
                               ("aniso(0, D), x",     "x", mm.AnisotropicInterfacialDMIField(0, D), 0)]:
    w = [w_int(axis, k, dmi) for k in ks]; kmin = ks[int(np.argmin(w))]
    kdisc = -math.atan(Deff*d/(2*A))/d
    print(f"{label:20s} k_min = {kmin:+.4e}  discrete theory {kdisc:+.4e}  (|k| continuum {kth:.4e})  w_min = {min(w):+.4e}")
