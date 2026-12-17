import os
import sport
import jax.numpy as jnp
from time import perf_counter

Ns,Nz,Nm = 10,16,100
Gm1,Om,nn = 5./3,0.8,1.5
mm,lmn,lmx,par = 2,3,53,-1
om = 11.7

# subdomains clustered near surface
hsrf = jnp.r_[0,jnp.logspace(jnp.log10(1./Ns**2),0,Ns)][::-1]
orb = sport.osc_rot_body(Ns=Ns,Nz=Nz,Nm=Nm,poly_n=nn,G10=Gm1,Om0=Om,iface_hv=hsrf)

orb = orb.compute_modes(sg_srch=om,mm=mm,lmin=lmn,lmax=lmx,par=par)

print('saving output')
outdir = f'./n3poly_Om{Om:.2f}_Ns{Ns}Nz{Nz}Nm{Nm}_mm{mm}lmn{lmn}lmx{lmx}_island/'
os.makedirs(outdir,exist_ok=True)
for i in range(orb.mode.sg.size):
    figname = outdir + f'n{nn}Om{Om}mm{mm}lmn{lmn}lmx{lmx}_mode{i}.pdf'
    orb.plot_mode(i,save=figname,savedpi=200,savefmt='pdf',rasterized=True)
orb.write(directory=outdir)
