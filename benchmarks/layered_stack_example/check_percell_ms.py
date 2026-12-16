"""Check: layered CPU demag with per-cell Ms (disk-masked reference layer) equals the 0.2 nm fine-grid sub-layer average (uniform m). Prints centre Hz of the free layer."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "build", "windows-msvc", "python"))
import numpy as np, micromag as mm
dx=2e-9; n=24; MU0=4e-7*np.pi
c=(np.arange(n)+0.5)*dx-24e-9; X,Y=np.meshgrid(c,c); disk=(X**2+Y**2)<=(24e-9)**2
expand=[0]*6+[1]*5+[2]*15
def run(g, msfun, matMs):
    mat=mm.Material(); mat.Ms=matMs
    m=mm.VectorField3D(g); m.set_uniform(mm.Vec3(0,0,1))
    d=mm.DemagField(g); mf=mm.MaterialField3D(g,mat); Ms=mf.Ms_field
    for k in range(g.nz):
        for j in range(n):
            for i in range(n): Ms[i+n*(j+n*k)]=msfun(i,j,k)
    d.set_material_field(mf)
    H=mm.VectorField3D(g); H.set_uniform(mm.Vec3(0,0,0)); d.accumulate(m,mat,H); return mm.to_numpy(H)
gl=mm.StructuredGrid.layered(n,n,dx,dx,[1.2e-9,1.0e-9,3.0e-9]); gf=mm.StructuredGrid(n,n,26,dx,dx,0.2e-9)
for matMs in [1e6, 1.1e6]:
  for nm,f in [("square",lambda i,j,L: 1e6 if L==2 else 0.0),("disk",lambda i,j,L: 1e6 if (L==2 and disk[j,i]) else 0.0)]:
    hl=run(gl,f,matMs); hf=run(gf,lambda i,j,k: f(i,j,expand[k]),matMs)
    print(matMs, nm, "L", hl[0,12,12,2]*MU0*1e3, "F avg", hf[0:6,12,12,2].mean()*MU0*1e3)
