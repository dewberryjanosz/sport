import os
import sport
import jax.numpy as jnp
import matplotlib.pyplot as plt

Ns,Nz,Nm = 40,16,100
Gm1,Om,nn = 5./3.,0.8,3.
mm,lmn,lmx,par = 0,1,33,-1
oms = jnp.linspace(2.6,2.7,11)

orb = sport.osc_rot_body(Ns=Ns,Nz=Nz,Nm=Nm,poly_n=nn,G10=Gm1,Om0=Om)

for om in oms:
    orb = orb.compute_modes(sg_srch=om,mm=mm,lmin=lmn,lmax=lmx,par=par)

# re-orders modes by increasing frequency
orb = orb.sort_modes()

print('writing output')
outdir = f'n3poly_Ns{Ns}Nz{Nz}Nm{Nm}_modes/'
os.makedirs(outdir,exist_ok=True)
if orb.mode.sg.size>0:
    for i in range(orb.mode.sg.size):
        figname = outdir + f'n{nn}Om{Om}mm{mm}lmn{lmn}lmx{lmx}_mode{i}.png'
        orb.plot_mode(i,save=figname,dpi=200,sat=0.5)
    orb.write(directory=outdir)
