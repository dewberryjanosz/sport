import sport
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import os
from time import perf_counter
from sport.plotting import context
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.colorbar import ColorbarBase

Ns,Nz,Nm = 10,16,100
Nn,No = 9,10
cmap = 'viridis'

@jax.jit(static_argnames=('Ns','Nz','Nm'))
def polytrope_metrics(Ns,Nz,Nm,n,Om):
    orb,fl_err = sport.polytropic_orb(
        Ns=Ns,Nz=Nz,Nm=Nm,poly_n=n,Om=Om,Gm1=5./3,
    )
    v_err = orb.virial_err(method='vmap')
    r_srf = orb.mapi.rr[-1,:,-1]
    return orb,v_err,fl_err,r_srf

if __name__=="__main__":

    n_vals = np.linspace(0.5,4.5,Nn)
    Om_vals= np.linspace(0,0.99,No)
    params = [(n,Om) for n in n_vals for Om in Om_vals]
    cols = plt.get_cmap(cmap)(np.linspace(0,0.95,Nn))

    print(f'Building polytropic models with Ns*Nz={Ns*Nz}, Nt={2*Nm+1}')

    print('compiling function for building polytropic models')
    builder = polytrope_metrics.trace(Ns,Nz,Nm,1.,0.5).lower().compile()

    errors,flcvg,rsrfs,times = [],[],[],[]
    for (n,Om) in params:

        print(f'\nBuilding n={n:.1f} polytrope with Om/Om_dyn={Om:.2f}')
        tic = perf_counter()
        orb,err,fcvg,rsf = builder(n,Om)
        _ = rsf.block_until_ready()
        toc = perf_counter()
        print(f'{toc - tic:.4e}s to build, Virial error={err:.4e}')

        if fcvg[-1]>1e-13:
            print(f'flattening did not converge (conv err={fcvg[-1]})')
        errors.append(err)
        rsrfs.append(rsf)
        times.append(toc - tic)

    errs= np.array(errors).reshape((Nn,No))
    tts = np.array(times).reshape((Nn,No))
    print('avg run-time:',np.mean(tts))

    mu = np.array(orb.lm0.mu)[Nm:]
    ss = np.sqrt(1. - mu**2)
    rsrf = np.array(rsrfs).reshape((Nn,No,2*Nm+1))
    xs = rsrf[:,-1,Nm:] * ss[None,:]
    zs = rsrf[:,-1,Nm:] * mu[None,:]

    with plt.rc_context(context):
        f,ax = plt.subplots(1,3,figsize=(6.4*2,2.6))
        for i in range(Nn):
            ax[0].plot(Om_vals,abs(errs[i]),color=cols[i])
            ax[1].plot(Om_vals,abs(tts[i]),color=cols[i])
            ax[2].plot(xs[i],zs[i],color=cols[i])

        ax[0].set(
            xlabel='$\\Omega/\\Omega_{\\rm dyn}$',
            ylabel='Virial error$=|1 + (2T + U)/W|$',
            yscale='log',xlim=(0,1.),ylim=(1e-12,1e-1),
        )
        ax[1].set(
            xlabel='$\\Omega/\\Omega_{\\rm dyn}$',
            ylabel='Run-time $[s]$',
            yscale='log',xlim=(0,1.),ylim=(0.1,10.),
        )
        ax[2].set(
            xlabel='$x/R_{\\rm eq}$',
            ylabel='$z/R_{\\rm eq}$',
            xlim=(0,1.01),ylim=(0,1.01),
        )
        plt.sca(ax[2])
        plt.axis('equal')

        clab = [f'{n:.1f}' for n in n_vals]
        for i in range(0,Nn,2): clab[i] = ''
        cb = ColorbarBase(
            inset_axes(ax[2],width="70%", height="3%", loc='upper right'),
            cmap=plt.get_cmap(cmap),
            values=n_vals,
            orientation='horizontal',
            ticks=n_vals,
            label='$n$',
        )
        cb.ax.set_xticklabels(clab)
        cb.ax.tick_params(labelsize=12)

        plt.subplots_adjust(top=0.99,right=0.98,wspace=0.25)
        plt.savefig(f'rrot_poly_models_Ns{Ns}Nz{Nz}Nm{Nm}.pdf',
            bbox_inches="tight",format='pdf',
        )
        plt.close()
