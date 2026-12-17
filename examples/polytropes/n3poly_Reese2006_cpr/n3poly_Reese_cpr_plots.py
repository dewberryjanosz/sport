from n3poly_Reese_cpr_dip import *
from n3poly_Reese_cpr_quad import *
import matplotlib.pyplot as plt
import numpy as np
import jax.numpy as jnp
import sport.plotting as splt
from matplotlib.gridspec import GridSpec
plt.rcParams.update(splt.context)
try:
    import cmocean
    cmd = 'cmo.deep_r'
except:
    cmd = 'plasma'

Ns,Nz,Nm = 20,16,100
cols = ['C0','C1']

dipdir = f'Ns{Ns}Nz{Nz}Nm{Nm}_dipole_modes/'
quadir = f'Ns{Ns}Nz{Nz}Nm{Nm}_quadrupole_modes/'
isldir = 'n3poly_Om0.80_Ns10Nz16Nm100_mm2lmn3lmx53_island/'
om1,om2= [np.load(d + 'oms.npy') for d in [dipdir,quadir]]
ov1,ov2= [np.load(d + 'omv.npy') for d in [dipdir,quadir]]
id1,id2= [np.load(d + 'idx.npy') for d in [dipdir,quadir]]

orb = sport.osc_rot_body(
    filename=quadir + [f for f in os.listdir(quadir) if f.endswith('.hdf5')][0],
)
orbi= sport.osc_rot_body(
    filename=isldir + [f for f in os.listdir(isldir) if f.endswith('.hdf5')][0],
)

f= plt.figure(figsize=(10,6.4),layout='constrained')

gs = GridSpec(3,2,height_ratios=(2,1,1),width_ratios=(1,1))
gs.update(top=0.95,left=0.09,right=0.99,bottom=0.1,hspace=0,wspace=0.03)
ax0= f.add_subplot(gs[0,0])
ax1= f.add_subplot(gs[1,0],sharex=ax0)
ax2= f.add_subplot(gs[2,0],sharex=ax0)
ax3= f.add_subplot(gs[:,1])
for x in [ax0,ax1]: x.tick_params(labelbottom=False)

lines1 = []
for i in range(3):
    lstyle = ['-',':','--'][i]
    l1, = ax0.plot(Oms,np.abs(om1[i]),ls=lstyle,color=cols[0])
    l2, = ax0.plot(Oms,np.abs(l1o[i]),'o',color=cols[0])
    l3, = ax0.plot(Oms,np.abs(ov1[i]),'+',color='k')
    ax1.plot(Oms,abs(om1[i] - l1o[i])/abs(l1o[i]),ls=lstyle,color=cols[0])
    ax2.plot(Oms,abs(om1[i] - ov1[i])/abs(ov1[i]),ls=lstyle,color=cols[0])
    if i==0: lines2 = [l1,l2,l3]
    lines1.append(l1)

for i in range(5):
    lstyle = ['-','-',':','--','--'][i]
    ax0.plot(Oms,np.abs(om2[i]),ls=lstyle,color=cols[1])
    ax0.plot(Oms,np.abs(l2o[i]),'o',color=cols[1])
    ax0.plot(Oms,np.abs(ov2[i]),'+',color='k')
    ax1.plot(Oms,abs(om2[i] - l2o[i])/abs(l2o[i]),ls=lstyle,color=cols[1])
    ax2.plot(Oms,abs(om2[i] - ov2[i])/abs(ov2[i]),ls=lstyle,color=cols[1])

# DD = orb.mode_scalar_field(id2[2,-1],'DD')
xi = np.array(orbi.mode_displacement(0))
om = np.array(orbi.mode.sg)[0].real
ke = jnp.sum(jnp.conj(xi)*xi,axis=0).real*orbi.eqm.rho*orbi.mapi.rr**2*om**2/2.
kmx= jnp.amax(jnp.abs(ke))
ax3 = splt.plot_segmesh(
    orbi.mapi.rr,orbi.lm0.mu,jnp.array(ke),
    ax=ax3,cmap=cmd,sat=0.2,
    cblab= '$\\frac{1}{2}r^2\\rho_0|\\omega \\boldsymbol{\\xi}|^2$',
    rasterized=True,
    log=1e3,vmin=kmx/1e3,vmax=kmx,
)
ax3.text(-0.35,-1.1,f'$\\omega={om:.3f}\\Omega_{{\\rm dyn}}$')
ax3.set_ylim(-1.15,1)

leg1 = ax0.legend(
    handles=lines1,loc='upper left',fontsize=12,
    labels=['Prograde','$m=0$','Retrograde'],
)
ax0.add_artist(leg1)
ax0.legend(
    handles=lines2,loc=(0,0.15),fontsize=12,
    labels=['SPORT','Reese (2006)','Variational'],
)
ax0.set(
    ylabel='$|\\omega|/\\Omega_{\\rm dyn}$',
)
ax1.set(
    xlim=(0,Oms[-1]),
    yscale='log',
    ylim=(3e-10,9e-4),
    ylabel='$|\\omega-\\omega_R|/|\\omega_R|$',
)
ax2.set(
    xlim=(0,Oms[-1]),
    yscale='log',
    ylim=(3e-10,9e-4),
    xlabel='$\\Omega/\\Omega_{\\rm dyn}$',
    ylabel='$|\\omega-\\omega_V|/|\\omega_V|$',
)
plt.savefig(f'Ns{Ns}Nz{Nz}Nm{Nm}_qdipole_mode_cpr.pdf',format='pdf',dpi=200)
plt.close()
