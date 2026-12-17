import os
# os.environ["JAX_PLATFORM_NAME"] = "cpu"
from rubis_model_loader import *
plt.rcParams.update(sport.plotting.context)
try:
    import cmasher
    cmg = 'cmr.ocean'
except:
    cmg = 'YlGnBu_r'

cmc = 'ocean'

Ns,Nz,Nm,Nr,Nl = 10,16,40,501,8
Om_vals = np.linspace(0,0.5,11)
Om_vals[-2] = 0.46 # includes a neat avoided crossing
om_srch = [1.56,1.5,1.45,1.4,1.35,1.31,1.27,1.23,1.18,1.13,1.1]
orbids = (9,(1,0))

if __name__=="__main__":

    outdir = f'Ns{Ns}Nz{Nz}Nm{Nm}Nr{Nr}Nl{Nl}_fmodes/'
    os.makedirs(outdir,exist_ok=True)

    orbs = []
    fids = []
    for Om,om in zip(Om_vals,om_srch):
        print('Om=',Om)

        try:
            file= [f for f in os.listdir(outdir) if f.endswith('.hdf5') \
                    and abs(float(f.split('_Om')[1].split('_rig')[0])-Om)<1e-10][0]
            orb = sport.osc_rot_body(filename=outdir + file)
            assert orb.Ns==Ns and orb.Nz==Nz and orb.Nm==Nm and \
                    len(orb.mode.sg)!=0,'grid mismatch'
            phm = np.array(orb.mode.cf)[:,-1,0,4,-1]
            fidx= np.argmax(abs(phm))
            print('previously computed model loaded')
        except:
            print('computing new model')

            # interfaces chosen to pack a lot more into the central core (where
            # short wavelength g-modes reside) than in the outer envelope
            rds = 0.23890984374883933 # radial location of discontinuity when Om=0
            interfaces = np.r_[np.linspace(0,rds,Ns-2),np.linspace(rds,1.,4)[1:]]

            orb = rubis_cpoly_orb(Ns=Ns,Nz=Nz,Nm=Nm,Nr=Nr,Om=Om,interfaces=interfaces)
            orb = orb.compute_modes(sg_srch=om,mm=2,lmin=2,par=1,
                lmax=32 if Om==0.46 else 2+2*Nl, # more needed for avoided crossing
            )
            phm = np.array(orb.mode.cf)[:,-1,0,4,-1]
            fidx = np.argmax(abs(phm))
            orb.plot_mode(fidx,'2D','2D',save=outdir + f'mm{Om:.4f}_fmode_2D.png')
            orb.plot_mode(fidx,'1D','1D',save=outdir + f'Om{Om:.4f}_fmode_1D.png')
            orb.write(directory=outdir)

        fids.append(fidx)
        orbs.append(orb)

    oms = np.array([orb.mode.sg[i] for i,orb in zip(fids,orbs)]).real
    cfs = np.array([orb.mode.cf[i] for i,orb in zip(fids,orbs)]).real
    zzs = np.array([orb.zmi.zz for orb in orbs])

    f,ax = plt.subplots(1,3,figsize=(12.8,4),gridspec_kw={'width_ratios':(3,2,2)})
    ocol = plt.get_cmap(cmc)(np.linspace(0,0.9,len(Om_vals)))
    for i,Om in enumerate(Om_vals):
        z = orb.zmi.zz.flatten()
        c = cfs[i,:,0,2].flatten() * np.sign(cfs[i,-1,0,2,-1])
        ax[0].plot(z,c,color=ocol[i],
            label=f'$\\Omega={Om_vals[i]:.2f}$' if i%2==0 else '__nolegend__',
        )

        if i==orbids[0]:
            for j in range(2):
                xi = orbs[i].mode_displacement(orbids[1][j])
                ax[j+1] = sport.plotting.plot_segmesh(
                    rr=orbs[i].mapi.rr,mu=orbs[i].lm0.mu,ff=xi[1].real,ax=ax[j+1],cmap=cmg,
                    cblab='${\\rm Re}[\\boldsymbol{\\xi}\\cdot\\hat{\\boldsymbol{\\theta}}]$',
                    rasterized=True,sat=0.6,
                )
                ax[j+1].text(-0.35,-1.1,f'$\\omega={oms[j]:.3f}\\Omega_{{\\rm dyn}}$')
                ax[j+1].set_ylim(-1.15,1)
    ax[0].set(
        xlabel='$\\zeta$',ylabel='$c_3(\\zeta)$',xlim=(0,1),
    )
    ax[0].legend(loc='upper left')
    plt.subplots_adjust(top=0.85,bottom=0.14,left=0.06,right=1.,wspace=0)
    plt.savefig(
        './discts_polytrope_avcross.pdf',format='pdf',dpi=200,
    )
    plt.close()
