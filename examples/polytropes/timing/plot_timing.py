import os
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps as cm
from matplotlib.lines import Line2D
try:
    import cmocean
    lcm = 'cmo.dense_r'
except:
    lcm = 'plasma'
from sport.plotting import context
plt.rcParams.update(context)

dirs = [
    'a100-80g/Ns_scale_Nz16Nm100_inviscid_OMP32/',
    'a100-80g/Ns_scale_Nz16Nm100_gm1.000000e-02_OMP32/',
    'a100-80g/Ns_scale_Nz16Nm100_mus1.000000e-03_OMP32/',
]
drlabs = ['Inviscid','Frictional','Viscous']
dtfles = [
    'dt_vmap',
    'dt_scan',
    'dt_trij',
    'dt_fulj',
    # 'dt_trid',
    # 'dt_full',
]
dtlabs = [
    'SPORT (vmap)',
    'SPORT (scan)',
    'Thomas iteration',
    'LU decomposition',
    # 'Thomas iteration (numpy)',
    # 'LU decomposition (numpy)',
]
tstls = ['-','--',':','-.',(0, (1, 10)),(1,(2,10))]

f,ax = plt.subplots(5,3,figsize=(12.8,15),sharey='row',sharex=True)

for i,dd in enumerate(dirs):
    Ns,lmx = [np.load(dd+s) for s in ['Ns_vals.npy','lmaxes.npy']]
    dts = [np.load(dd+f+'.npy') for f in dtfles]
    llabs = [f'$\\ell_{{\\rm max}}={l}$' for l in lmx]
    lcols = plt.get_cmap(lcm)(np.linspace(0,.6,5)) # cm['Dark2'].colors #

    for j,dt in enumerate(dts):
        for l,ell in enumerate(lmx):
            ax[l,i].plot(
                Ns[(dt[l]>0)],
                dt[l][(dt[l]>0)],
                linestyle=tstls[j],
                color=lcols[l],
                label=dtlabs[j] if l==0 else '__nolegend__',
            )
            if i==0:
                ax[l,0].set_yscale('log')
                ax[l,0].set_ylabel('Run-time [s]')

    ax[-1,i].set_xlabel('$N_s$')
    ax[0,i].set_title(drlabs[i])
    ax[-1,i].set_xscale('log')
    ax[-1,i].set_xlim([4,64])
ax[0,0].add_artist(ax[0,0].legend(fontsize=12))
legel = [Line2D([0],[0],color=col,label=l) for col,l in zip(lcols,llabs)]
ax[-1,-1].legend(handles=legel,loc='lower right')
plt.subplots_adjust(top=0.95,bottom=0.075,left=0.1,right=0.98,wspace=0,hspace=0)
plt.savefig('Ns_lmax_timing.pdf',format='pdf',bbox_inches="tight")
plt.close()
