import os
import sport
import jax.numpy as jnp
from tof import tof_orb

Ns,Nz,Nm = 20,16,100
mm,lmn,lmx,par = 3,3,33,1
oms = jnp.linspace(1.3,1.4,11)

orb = tof_orb(Ns=Ns,Nz=Nz,Nm=Nm,toffile='./tof_data.pkl')

for om in oms:
    orb = orb.compute_modes(sg_srch=om,mm=mm,lmin=lmn,lmax=lmx,par=par)

outdir = f'./saturn_modes_Ns{Ns}Nz{Nz}Nm{Nm}/'
os.makedirs(outdir,exist_ok=True)
if orb.mode.sg.size>0:
    for i in range(orb.mode.sg.size):
        figname = outdir + f'mm{mm}lmn{lmn}lmx{lmx}_mode{i}.png'
        orb.plot_mode(i,save=figname,dpi=200,sat=0.5)
    orb.write(directory=outdir)

