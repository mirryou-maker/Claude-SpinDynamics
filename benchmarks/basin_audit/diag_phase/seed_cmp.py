"""Compare CS phase-map seed (neel_seed_np) with mumax3 NeelSkyrmion(1,-1) seed,
then RelaxGPU each at one (ik,jd) cell with the SAME D>0 as mumax3."""
import os, sys, numpy as np
os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, sys.argv[1]); import micromag as mm
exec(open("one_cell.py").read().split("ik, jd =")[0].split("import micromag as mm")[1])  # constants + neel_seed_np
def read_ovf(path):
    with open(path, "rb") as f:
        while b"Begin: Data" not in f.readline(): pass
        np.fromfile(f, dtype="<f4", count=1)
        return np.fromfile(f, dtype="<f4", count=3*NX*NX).reshape(1, NX, NX, 3).astype(float)
cs = neel_seed_np(); mx = read_ovf("seed.out/m000000.ovf")
c = NX//2
for name, a in (("CS seed", cs), ("mx3 seed", mx)):
    print(name, "centre mz", a[0, c, c, 2].round(2), "edge mz", a[0, 0, 0, 2].round(2),
          " m at (cx+3,cy):", a[0, c, c+3].round(2), " m at (cx,cy+3):", a[0, c+3, c].round(2))
g = mm.StructuredGrid(NX, NX, 1, DX, DX, DX)
for ik, jd in [(4, 6), (1, 3), (0, 1), (6, 5)]:
    for name, a in (("CS seed", cs), ("mx3 seed", mx)):
        m0 = mm.VectorField3D(g); mm.from_numpy(m0, a)
        demag = mm.DemagFieldGPU(g); exch = mm.ExchangeFieldGPU(g)
        ani = mm.UniaxialAnisotropyFieldGPU(g); dmi = mm.InterfacialDMIFieldGPU(g, D_values[jd])
        fs = mm.FieldSumGPU(); fs.add(exch); fs.add(ani); fs.add(dmi)
        mat = mm.Material(); mat.Ms = Ms; mat.A_exchange = A; mat.K_uniaxial = K_values[ik]
        mat.easy_axis = mm.Vec3(0, 0, 1); mat.alpha = 1.0
        s = mm.RelaxGPU(g); o = mm.RelaxGPUOptions(); o.threshold = 0.05; o.max_steps = 2000000; o.check_every = 2000
        s.upload(m0); n = s.run(mat, demag, fs, o); out = mm.VectorField3D(g); s.download(out)
        print(f"ik={ik} jd={jd} {name}: seedQ={mm.topological_charge_Q(m0):+.3f} -> Q={mm.topological_charge_Q(out):+.3f} steps={n}")
