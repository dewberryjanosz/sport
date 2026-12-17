import numpy as np
import sport
import os
import matplotlib.pyplot as plt
import sport.plotting as splt
import cmocean
from matplotlib.lines import Line2D
plt.rcParams.update(splt.context)

fric_dir = [
    './isentide_Om0.50Ns10Nz16Nm100Nl10Nf200_gm1.000000e-01/',
    './isentide_Om0.50Ns10Nz16Nm100Nl16Nf400_gm1.000000e-02/',
    './isentide_Om0.50Ns10Nz16Nm100Nl16Nf600_gm1.000000e-03/',
]
fric_lab = [
    '$\\gamma/\\Omega_{\\rm dyn}=10^{-1}$',
    '$\\gamma/\\Omega_{\\rm dyn}=10^{-2}$',
    '$\\gamma/\\Omega_{\\rm dyn}=10^{-3}$',
]
visc_dir = [
    './isentide_Om0.50Ns10Nz16Nm100Nl8Nf400_mus1.000000e-04/',
    './isentide_Om0.50Ns20Nz16Nm100Nl10Nf500_mus1.000000e-05/',
    './isentide_Om0.50Ns30Nz16Nm100Nl16Nf600_mus1.000000e-06/',
]
visc_lab = [
    '$\\mu_s/(M\\Omega_{\\rm dyn}/R_{\\rm eq})=10^{-4}$',
    '$\\mu_s/(M\\Omega_{\\rm dyn}/R_{\\rm eq})=10^{-5}$',
    '$\\mu_s/(M\\Omega_{\\rm dyn}/R_{\\rm eq})=10^{-6}$',
]
filename = [
    'combined_isentide_k22_vs_freq_fric',
    'combined_isentide_k22_vs_freq_visc',
]
indices = [313,257]

colors = [f'C{i}' for i in range(len(fric_dir))]
Dlab = '$\\frac{8\\pi G\\mathcal{D}}{(2\\ell+1)R|A|^2\\omega_t}$'

def combined_plot(idx,filename,dirs,labs,cols=colors):

    f,ax = plt.subplots(2,3,figsize=(12.8,5),sharex='col',
        gridspec_kw={'width_ratios': [50,20,1]},
    )

    orbs,k22s,DDs,oms = [],[],[],[]
    for i,d in enumerate(dirs):
        print(d)
        orbfile= d + [f for f in os.listdir(d) if f.endswith('.hdf5')][0]
        orb = sport.osc_rot_body(filename=orbfile)
        oms = np.load(d + 'omt.npy')
        k22 = np.load(d + 'k22.npy')
        DDs = np.load(d + 'DD.npy')
        Om = float(orb.eqm.Om[0,0,0])

        slice_idx= idx if d==dirs[-1] else None
        plot_k22_slices(
            oms/Om,k22,DDs/Om,orb,filename=None,slice_idx=slice_idx,ax=ax,
            icol=colors[i],rcol=colors[i],
        )

    legel = [Line2D([0],[0],color=c,lw=2,label=l) for c,l in zip(cols,labs)]
    legel.append(Line2D([0],[0],color='k',linestyle='--',lw=2,alpha=0.5,label=Dlab))
    ax[0,0].legend(handles=legel,loc=(0.3,0.05),fontsize=11)

    plt.savefig(filename,format='pdf',dpi=200)
    plt.close()

def plot_k22_slices(om,k22,DD,orb,var='ph',
    ax=None,filename=None,slice_idx=None,fmt='pdf',
    cmapr='cividis',cmapi='plasma',rcol='C0',icol='C1',
):

    with plt.rc_context(splt.context):

        if ax is None:
            f,ax = plt.subplots(2,3,figsize=(12.8,5),
                gridspec_kw={'width_ratios': [50,20,1]},
                sharex='col',
            )

        omt = om[:k22.size]
        k22d= DD * 8.*np.pi/5. / omt
        ax[0,0].plot(omt,k22.real,'-',color=rcol,lw=3)
        ax[1,0].plot(omt,k22.imag/omt,'-',color=icol,lw=3)
        ax[1,0].plot(omt,k22d/omt,'--',color='k',lw=2,alpha=0.5)

        if slice_idx is not None:
            ax[0,0].plot(omt[slice_idx],k22[slice_idx].real,'ko')
            ax[1,0].plot(omt[slice_idx],k22[slice_idx].imag/omt[slice_idx],'ko')
            ax[1,0].plot(omt[slice_idx],k22d[slice_idx]/omt[slice_idx],'ko')

            phi = orb.tidal_scalar_field(slice_idx,var)
            ax[0,1] = splt.plot_segmesh(ax=ax[0,1],
                rr=orb.mapi.rr,mu=orb.lm0.mu,ff=phi.real,
                rasterized=True,cmap=cmapr,
                cblab='$Re[\\delta\\Phi]/(GM/R_{\\rm eq})$',
                cax=ax[0,2],cbloc='right',cbori='vertical',
            )
            ax[1,1] = splt.plot_segmesh(ax=ax[1,1],
                rr=orb.mapi.rr,mu=orb.lm0.mu,ff=phi.imag,
                rasterized=True,cmap=cmapi,
                cblab='$Im[\\delta\\Phi]/(GM/R_{\\rm eq})$',
                cax=ax[1,2],cbloc='right',cbori='vertical',
            )

        ax[0,0].set_yscale('symlog',linthresh=1e-2)
        ax[0,0].set(
            xlim=(om[0],om[-1]),
            ylim=(-4e1,2e2),
            ylabel='$Re[k_{22}]$',
        )
        ax[1,0].set(
            xlim=(om[0],om[-1]),
            ylim=(2e-7,3e1),
            xlabel='$\\omega_t/\\Omega$',
            ylabel='$Im[k_{22}]\\Omega/\\omega_t$',
            yscale='log',
        )
        plt.subplots_adjust(
            left=0.08,right=0.92,bottom=0.1,top=0.98,hspace=0.06,wspace=0,
        )

        if filename is not None:
            plt.savefig(filename,format=fmt,dpi=300)
            plt.close()

if __name__=='__main__':

    for dirs,labs,file,idx in zip(
        [fric_dir,visc_dir],[fric_lab,visc_lab],filename,indices
    ):
        file = file + f'_idx{idx}.pdf'
        combined_plot(idx=idx,dirs=dirs,labs=labs,filename=file)
