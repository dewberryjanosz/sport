import os
import sport
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import sport.plotting as splt
from sport.lmeshes import wave_lbasis
plt.rcParams.update(splt.context)

wd = 'n3poly_Ns40Nz16Nm100_modes/'
file= wd + [f for f in os.listdir(wd) if f.endswith('.hdf5')][0]
orb = sport.osc_rot_body(filename=file)
idxs= jnp.arange(1,5)
try:
    import cmocean
    import cmasher
    cmg = 'cmo.deep_r'
    cms = 'cmr.fusion'
except:
    cmg = 'inferno'
    cms = 'RdBu'

f,ax = plt.subplots(3,len(idxs),figsize=(12.8,5),
    gridspec_kw={'height_ratios': [1,20,14]},
)

for i,idx in enumerate(idxs):

    om = np.array(orb.mode.sg)[idx].real
    xi = orb.mode_displacement(idx)
    ke = orb.eqm.rho*orb.mapi.rr**2*jnp.abs(jnp.sum(jnp.conj(xi)*xi,axis=0))*om**2/2.
    kmx= jnp.amax(jnp.abs(ke))

    cbar_label ='$\\frac{1}{2}r^2\\rho_0|\\omega\\boldsymbol{\\xi}|^2$ ' \
            + f'($\\omega/\\Omega_{{\\rm dyn}}={orb.mode.sg[idx].real:.3f})$'
    ax[1,i] = splt.plot_segmesh(ax=ax[1,i],cax=ax[0,i],
        rr=orb.mapi.rr,mu=orb.lm0.mu,ff=ke,
        rasterized=True,cmap=cmg,cblab=cbar_label,
        log=1e3,vmin=kmx/1e3,vmax=kmx,
    )
    ax[1,i].set_xlim((-1.01,1.01))

    # this reiterates some axis code from splt.plot_wave_field
    lm,jj,jt = wave_lbasis(orb.Nm,orb.mode.mm[idx],
        orb.mode.lmn[idx],orb.mode.lmx[idx],orb.mode.par[idx],
    )
    Nl = jj.size
    ll = lm.ll[jj]
    ll_tiks = ['' for j in range(Nl)]
    for j in range(0,Nl,max(int(Nl/5),1)): ll_tiks[j] = f'{ll[j]}'

    aa = np.array(orb.mode.cf[idx])[:,:Nl,0]
    amx= np.amax(abs(aa))
    ax[2,i] = splt.plot_segmat(ax=ax[2,i],
        Mseg=aa.real,xseg=orb.zmi.zz,
        ytik=jnp.arange(-1,Nl),ytiklab=['',*ll_tiks],
        log=1e3,cbar=True,cmap=cms,vmin=-amx,vmax=amx,
    )
    ax[2,i].set_xlabel('$\\zeta$')
    ax[2,i].set_title('$a_\\ell(\\zeta)$')
ax[2,0].set_ylabel('$\\ell$')

plt.subplots_adjust(top=0.9,left=0.04,bottom=0.1,right=0.98,hspace=0.05,wspace=0.25)
plt.savefig(wd + 'n3poly_rosettes.pdf',format='pdf',dpi=200,bbox_inches="tight")

