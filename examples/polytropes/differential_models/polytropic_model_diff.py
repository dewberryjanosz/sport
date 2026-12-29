import sport
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import os
import sport.plotting as splt
from time import perf_counter
from sport.plotting import context
from sport.equilibria import eqm_vars
from functools import partial
try:
    import polyrot
    cpr= True
except:
    print('skipping comparison model calculations with polyrot ' \
         +'(https://github.com/dewberryjanosz/polyrot) because ' \
         +'installation not found')
    cpr= False

Ns,Nz,Nm,n,Gm1,A = 10,16,100,1.,2.,1.
Ocs = jnp.linspace(0,1.78,50)
rhcmap = 'inferno'

def Omfun(R,Oc,A):
    return Oc / (1. + (R / A)**2)

zz = jnp.linspace(0,1.,100)
def diff_model(n,Oc,A,Ns,Nz,Nm,Gm1=Gm1):

    # Omega and Phi_rot approximators
    Om_aaa = sport.aaa.build_aaa(ff=Omfun(zz,Oc,A),zz=zz,itmax=10)

    orb,_ = sport.polytropic_orb(
        Ns=Ns,Nz=Nz,Nm=Nm,poly_n=n,G10=Gm1,Om=Om_aaa,
    )

    # total kinetic energy, internal energy, and gravitational energy
    TT = orb.total_ke()
    UU = orb.total_ie()
    phi= orb.grav_pot()
    WW = orb.total_ge(phi=phi)

    # Omega/Omega_Kep, Omega_Kep=(1/r) * dPhi/dr (!=Omega_dyn in general)
    dphi= orb.zmi.g2d(phi,axis=-1) / orb.mapi.rrz # dPhi/dr
    dphr= orb.oprx.z2dv_lat(orb.mapi.rr*orb.mapi.Ss,'II',axl=1) #dPhi_rot/dr
    Omk = jnp.sqrt(jnp.abs(dphr / dphi)[-1,orb.Nm,-1]) #Om/Om_K
    Omd = orb.eqm.Om[-1,orb.Nm,-1] # Om/Om_d

    # total angular momentum
    JJ = orb.total_am()

    # central density and pseudo-enthalpy:
    HHc= orb.eqm.HH[0,orb.Nm,0]
    rhc= orb.eqm.rho[0,orb.Nm,0]
    return TT,UU,WW,Omk,Omd,JJ,rhc,HHc,orb.mapi.rr[-1,:,-1]

statics = ('Ns','Nz','Nm')
@jax.jit(static_argnames=statics)
def scan_models(params,Ns,Nz,Nm,Gm1=Gm1):

    def body(c,x):
        n,Oc,A = x
        T,U,W,Ok,Od,J,rhc,HHc,rs = diff_model(n,Oc,A,Ns,Nz,Nm,Gm1)
        return None,(T,U,W,Ok,Od,J,rhc,HHc,rs)

    _,(T,U,W,Ok,Od,J,rhc,HHc,rs) = jax.lax.scan(body,init=None,xs=params)
    return T,U,W,Ok,Od,J,rhc,HHc,rs

if __name__=="__main__":

    print('compiling function for scanning over model params')
    params = jnp.array([(n,Oc,A) for Oc in Ocs])
    compiled_scan = scan_models.trace(params,Ns=Ns,Nz=Nz,Nm=Nm).lower().compile()

    with jax.log_compiles(True):

        print('scanning over parameters\n')
        tic = perf_counter()
        T,U,W,Ok,Od,J,rhc,HHc,rs = compiled_scan(params)
        _ = rs.block_until_ready()
        toc = perf_counter()
        print(f'time for scan over {params.shape[0]} params: {toc-tic:.4f}s\n')

    print('building model with final rotation for demo grid')
    Om = sport.aaa.build_aaa_np(ff=Omfun,DD=(0,1.),Oc=1.78,A=1.)
    orb = sport.osc_rot_body(Ns=Ns,Nz=Nz,Nm=Nm,poly_n=n,G10=Gm1,Om0=Om)

    if cpr:
        print('building comparison polytropes with polyrot')
        mds = []
        for Oc in np.linspace(0,3.5,20):
            mds.append(polyrot.polyStar(
                n=1.,Nr=60,Nm=32,No=30,
                Om=lambda R: Omfun(R,Oc=Oc,A=1.),
                plot=False,verbose=False,
            ))
        T0 = np.array([md.T  for md in mds])
        W0 = np.array([md.W  for md in mds])
        Ok0= np.array([md.Oc for md in mds])
        Od0= np.array([md.Od[-1,0] for md in mds])

    with plt.rc_context(splt.context):
        f,ax = plt.subplots(1,2,
            figsize=(12.8,4.4),
            gridspec_kw={'width_ratios': [2,3]},
        )
        if cpr: ax[0].plot(Od0,T0/abs(W0),label='polyrot')
        ax[0].plot(Od,T/jnp.abs(W),'--',label='SPORT')
        ax[0].plot(Od[-1],(T/jnp.abs(W))[-1],'ko')
        ax[0].set(
            xlabel='$\\Omega(r=R_{\\rm eq},\\theta=\\pi/2)/\\Omega_{\\rm dyn}$',
            ylabel='$T/|W|$',
        )
        ax[0].legend(fontsize=14)

        ax[1] = splt.plot_segmesh(
            ax=ax[1],rr=orb.mapi.rr,mu=orb.lm0.mu,ff=orb.eqm.rho,
            rasterized=True,cmap=rhcmap,
            cblab=eqm_vars['rho'] + '$(r,\\theta)/(M/R_{\\rm eq}^3)$',
        )
        ax[1] = splt.plot_grid(imap=orb.mapi,ax=ax[1],intr_col='C0',zstep=2,lstep=8)
        ax[1].set_xlim([-1.02,1.02])
        plt.subplots_adjust(left=0.065,bottom=0.14,top=0.96,right=0.98,wspace=0.06)
        plt.savefig(f'./drot_poly_models_Ns{Ns}Nz{Nz}Nm{Nm}_n{n}A{A}.pdf',format='pdf')
        plt.close()
