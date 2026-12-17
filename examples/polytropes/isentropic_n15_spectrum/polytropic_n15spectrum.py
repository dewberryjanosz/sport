import os
import sport
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import sport.plotting as splt
plt.rcParams.update(splt.context)

Ns,Nz,Nm = 10,16,100
Gm1,Om,nn = 5./3,0.5,1.5
mm,lmn,lmx,par = 2,2,16,1

outdir = f'./n15poly_Ns{Ns}Nz{Nz}Nm{Nm}_mm{mm}lmn{lmn}lmx{lmx}par{par}_spectrum/'
os.makedirs(outdir,exist_ok=True)

try:
    file= outdir + [f for f in os.listdir(outdir) if f.endswith('.hdf5')][0]
    orb = sport.osc_rot_body(filename=file)
    assert len(orb.mode.sg)!=0,'no modes!'
    print('previously computed model/modes loaded')
except:
    print('initializing new model')
    orb = sport.osc_rot_body(Ns=Ns,Nz=Nz,Nm=Nm,poly_n=nn,G10=Gm1,Om0=Om)

    # identifying good target frequencies. In order to limit the number of spurious
    # (spectrally unresolved) modes, we compute AAA poles for random scalarized
    # resolvents computed with lmax set to lower values than the intended resolution
    srchf = orb.find_modes(mm,lmn,lmn + 2,1,rframe_interval=(-10.,10.)) # f/p-modes
    srchi = orb.find_modes(mm,lmn,lmn + 4,1,rframe_interval=(-2.*Om,2*Om)) # i-modes
    srch = np.sort(np.r_[srchf,srchi])
    np.save(outdir + 'srch_frequencies.npy',srch)

    for om in srch.real:
        orb = orb.compute_modes(sg_srch=om,mm=mm,lmin=lmn,lmax=lmx,par=par,
            iter_method='jax',Nk=10,Nr=0,
        )
    orb = orb.sort_modes()

    print('\nsaving output')
    if orb.mode.sg.size>0:
        for i in range(orb.mode.sg.size):
            figname = outdir + 'mode%.3i.png'%i
            orb.plot_mode(i,save=figname)
        orb.write(directory=outdir)

# find and plot longest wavelength retrograde i-mode
sg = np.array(orb.mode.sg)
idx = np.argmin(abs(sg + 1.13*Om))
figname = outdir + f'n{nn}Om{Om}mm{mm}lmn{lmn}lmx{lmx}'+'_mode%.3i.pdf'%idx
plt.ion()
orb.plot_mode(idx,rasterized=True)
plt.suptitle(f'$\\omega/\\Omega={sg[idx].real/Om:.3f}$')
plt.savefig(figname,dpi=200,format='pdf')
plt.close()

# plot the super-inertial f-modes and p-modes:
sg = np.array(orb.mode.sg)
idr = np.argwhere(sg<-2.*Om)[:,0][::-1]
idp = np.argwhere(sg>1.9*Om)[:,0]

plt.rcParams.update({'font.size':12})
f,ax = plt.subplots(2,idr.size,figsize=(12.8,5))
ll = np.arange(2,20,2)
for i,irp in enumerate(zip(idr,idp)):
    for j,idx in enumerate(irp):
        ff = orb.mode_scalar_field(idx,'ph')
        ff = ff * np.sign(ff[-1,orb.Nm,-1])

        mx = np.amax(abs(ff)) * 0.7
        ax[j,i] = splt.plot_segmesh(orb.mapi.rr,orb.lm0.mu,ff.real,
            ax=ax[j,i],vmin=-mx,vmax=mx,cmap='plasma',rasterized=True,
            cblab=f'$\\omega/\\Omega_{{\\rm dyn}}={sg[idx].real:.3f}$',
        )

        if j==1:
            cfsq = np.sum(np.sum(np.sum(
                np.array(orb.mode.cf[idx])**2,
            axis=0),axis=-1),axis=-1)
            ldom = ll[np.argmax(cfsq)]
            ax[j,i].text(-0.8,-1.1,s=f'Dominant $\\ell={ldom}$')
plt.tight_layout()
plt.savefig(outdir + 'fpmode_spectrum.pdf',format='pdf',dpi=200)
plt.close()
