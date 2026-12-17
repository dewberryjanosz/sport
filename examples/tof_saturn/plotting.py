import os
import jax
import jax.numpy as jnp
import numpy as np
import sport
import matplotlib.pyplot as plt
import sport.plotting as splt
from matplotlib.lines import Line2D
try:
    import cmocean
    cmap = 'cmo.haline'
    cmapi= 'cmo.deep_r'
except:
    cmap = 'plasma'
    cmapi = 'viridis'
cmapr = 'cividis'
plt.rcParams.update(splt.context)

sat_dirs = [
    'visctide_Ns40Nz16Nm240Nl120Nf600_nus1.000000e-07/',
    'visctide_Ns30Nz16Nm160Nl80Nf600_nus1.000000e-06/',
    'visctide_Ns30Nz16Nm200Nl30Nf500_nus1.000000e-05/',
    'visctide_Ns20Nz16Nm40Nl16Nf400_nus1.000000e-04/',
]

colors = plt.get_cmap(cmap)(np.linspace(0.05,0.95,len(sat_dirs)))

def combined_plot(idx,filename,dirs,labs,cmapr=cmapr,cmapi=cmapi,lcols=colors):

    f,ax = plt.subplots(2,3,figsize=(12.8,6.8),sharex='col',
        gridspec_kw={'width_ratios': [50,20,1]},
    )

    orbs,k22s,DDs,oms = [],[],[],[]
    for i,d in enumerate(dirs):
        orb = sport.osc_rot_body(filename=orbfiles[i])
        oms = np.load(d + 'omt.npy')
        k22 = np.load(d + 'k22.npy')
        DDs = np.load(d + 'DD.npy')
        Om = float(orb.eqm.Om[0,0,0])

        slice_idx= idx[1] if i==idx[0] else None
        plot_k22_slices(
            oms/Om,k22,orb,DDs/Om,filename=None,slice_idx=slice_idx,tide_idx=0,
            ax=ax,icol=lcols[i],rcol=lcols[i],cmapr=cmapr,cmapi=cmapi,
            varr='ph',vari='ke',
        )

    legel = [Line2D([0],[0],color=c,lw=2,label=l) for c,l in zip(lcols,labs)]
    ax[0,0].legend(handles=legel,loc='upper center',fontsize=11)

    plt.savefig(filename,format='pdf',dpi=200,bbox_inches='tight')
    plt.close()

def plot_k22_slices(om,k22,orb,DD=None,varr='ph',vari='ke',
    ax=None,filename=None,slice_idx=None,tide_idx=None,fmt='pdf',
    cmapr='cividis',cmapi='viridis',rcol='C0',icol='C1',
):

    with plt.rc_context(splt.context):

        if ax is None:
            f,ax = plt.subplots(2,3,figsize=(12.8,5),
                gridspec_kw={'width_ratios': [50,20,1]},
                sharex='col',
            )

        omt = om[:k22.size]
        ax[0,0].plot(omt,k22.real,'-',color=rcol)

        if DD is not None:
            k22d= DD * 8.*np.pi/5. / omt
            ax[1,0].plot(omt,k22d/omt,'-',color=icol)
        else:
            ax[1,0].plot(omt,k22.imag/omt,'-',color=icol)

        if slice_idx is not None and orb is not None and tide_idx is not None:
            fr,labr,vmnr,vmxr = extract_var(orb,tide_idx,varr)
            fi,labi,vmni,vmxi = extract_var(orb,tide_idx,vari)
            if vari!='ke':
                fi = fi.imag
                labi = '${\\rm Im}[$' + labi + '$]$'

            ax[0,0].plot(
                omt[slice_idx],k22[slice_idx].real,
                'o',ms=10,color=rcol,mec='k',mew=2,
            )
            if DD is not None:
                ax[1,0].plot(
                    omt[slice_idx],k22d[slice_idx]/omt[slice_idx],
                    'o',ms=10,color=icol,mec='k',mew=2,
                )
            else:
                ax[1,0].plot(
                    omt[slice_idx],k22[slice_idx].imag/omt[slice_idx],
                    'o',ms=10,color=icol,mec='k',mew=2,
                )

            ax[0,1] = splt.plot_segmesh(ax=ax[0,1],
                rr=orb.mapi.rr,mu=orb.lm0.mu,ff=fr.real,
                rasterized=True,cmap=cmapr,
                cblab='${\\rm Re}[$' + labr + '$]$',
                cax=ax[0,2],cbloc='right',cbori='vertical',
                sat=0.7,
            )
            ax[1,1] = splt.plot_segmesh(ax=ax[1,1],
                rr=orb.mapi.rr,mu=orb.lm0.mu,ff=fi,
                rasterized=True,cmap=cmapi,
                cblab=labi,cax=ax[1,2],cbloc='right',cbori='vertical',
                log=1e2 if vari=='ke' else None,vmin=vmni,vmax=vmxi,
            )

        ax[0,0].set(
            xlim=(om[0],om[-1]),
            ylim=(0.34,0.46),
            ylabel='$Re[k_{22}]$',
        )
        ax[1,0].set(
            xlim=(om[0],om[-1]),
            ylim=(2e-7,6e-2),
            xlabel='$\\omega_t/\\Omega$',
            ylabel='$Im[k_{22}]\\Omega/\\omega_t$',
            yscale='log',
        )
        plt.subplots_adjust(
            left=0.06,right=0.92,bottom=0.09,top=0.98,hspace=0.06,wspace=0,
        )

        if filename is not None:
            plt.savefig(filename,format=fmt,dpi=300)
            plt.close()

def extract_var(orb,idx,var):
    if var=='ke':
        clabel='$\\frac{1}{2}r^2\\rho_0|\\omega_t\\boldsymbol{\\xi}|^2$'
        xi = orb.tidal_displacement(idx)
        ff = jnp.sum(jnp.conj(xi)*xi,axis=0).real \
            * orb.mapi.rr**2 * orb.eqm.rho * np.abs(orb.tide.sg)[idx]**2/2.
    else:
        ff = orb.tidal_scalar_field(idx,var)
        if var=='ph':
            clabel='$\\delta\\Phi]/(GM/R_{\\rm eq})$'
        elif var=='DD':
            clabel='$\\nabla\\cdot\\boldsymbol{\\xi}]$'
        else:
            raise ValueError('unrecognized var')

    fmx = jnp.amax(abs(ff))*0.7
    vmin= fmx/1e2 if var=='ke' else -fmx
    vmax= fmx

    return ff,clabel,vmin,vmax

if __name__=="__main__":

    sat_labs = [
        f'$\\nu_s/(R_{{\\rm eq}}^2\\Omega_{{\\rm dyn}})=10^{{{int(np.log10(n))}}}$' \
        for n in [float(s.split('_nus')[1].split('/')[0]) for s in sat_dirs]
    ]

    slice_idx = (0,312)
    orbfiles = [
        sat_dirs[i] + f'tide{slice_idx[1]}.hdf5' if i==slice_idx[0] else \
        sat_dirs[i] + [f for f in os.listdir(sat_dirs[i]) if f.endswith('.hdf5')][0] \
        for i in range(len(sat_dirs))
    ]

    combined_plot(
        idx=slice_idx,
        dirs=sat_dirs,
        labs=sat_labs,
        filename='tof_saturn_tides_freq_vs_Imk22.pdf',
    )
