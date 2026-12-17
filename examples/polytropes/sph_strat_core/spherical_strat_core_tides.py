import os
import jax
import jax.numpy as jnp
import numpy as np
import sport
import argparse
import matplotlib.pyplot as plt
from sport.plotting import plot_segmat,plot_segmesh,context
from sport.chebyshev import glb_grid
plt.rcParams.update(context)
try:
    import cmocean
    cmp = 'cmo.thermal'
    cmk = 'cmo.deep_r'
except:
    cmp = 'inferno'
    cmk = 'viridis'

parser = argparse.ArgumentParser(description="Spherical tide args")
parser.add_argument("-s","--Ns",type=int,default=10,help="Number of subdomains")
parser.add_argument("-z","--Nz",type=int,default=16,help="Chebyshev resolution")
parser.add_argument("-m","--Nm",type=int,default=100,help="Legendre quadrature res")
parser.add_argument("-mm","--mm",type=int,default=2,help="Azimuthal wavenumber")
parser.add_argument("-lmn","--lmin",type=int,default=2,help="Min harmonic degree")
parser.add_argument("-lmx","--lmax",type=int,default=16,help="Max harmonic degree")
parser.add_argument("-pr","--par",type=int,default=1,help="Equatorial parity")
parser.add_argument("-n","--mus",type=float,default=None,help="Kinematic shear viscosity")
parser.add_argument("-g","--gm",type=float,default=None,help="Frictional damping coeff")
parser.add_argument("-o","--Om",type=float,default=0.4,help="Rigid rotation rate")
parser.add_argument("-r","--renv",type=float,default=0.6,help="Inner envelope radius")
parser.add_argument("-a","--AA",type=float,default=1.,help="Stratification amp")
parser.add_argument("-pn","--poly_n",type=float,default=1.5,help="Polytropic index")

args = parser.parse_args()
def Gamma1(r,A=args.AA,renv=args.renv,G10=1. + 1./args.poly_n):
    return np.where(r<renv,G10 + A * (1. - np.cos(2*np.pi*(r/renv - 1.))),G10)

def plot_ke(idx,orb,outdir,Om):

    xi = orb.tidal_displacement(idx)
    ke = jnp.sum(jnp.conj(xi)*xi,axis=0).real \
        * orb.mapi.rr**2 * orb.eqm.rho * np.abs(orb.tide.sg)[idx]**2/2.
    cblab='$\\frac{1}{2}r^2\\rho_0|\\omega_t\\boldsymbol{\\xi}|^2$'
    mx = jnp.amax(jnp.abs(ke))

    mm,lmn,lmx,par = [int(orb.tide.__dict__[k][idx]) for k in ['mm','lmn','lmx','par']]
    step = 1 if par==0 else 2
    Nl = int((lmx-lmn)/step) + 1
    ll = np.arange(lmn,lmx+1,step)
    ltik = ['' for j in range(Nl)]
    for j in range(0,Nl,max(int(Nl/5),1)): ltik[j] = f'{ll[j]}'
    aa = np.array(orb.tide.cf[idx])[:,:Nl,0]

    f,ax = plt.subplots(1,3,figsize=(12.8,4),gridspec_kw={'width_ratios':(35,20,1)})
    ax[0]= plot_segmat(
        Mseg=np.abs(aa),xseg=orb.zmi.zz,cmap=cmp,ax=ax[0],
        cbar=True,log=1e3,label='$|a_\\ell(\\zeta)|$',
    )
    ax[1]= plot_segmesh(
        rr=orb.mapi.rr,mu=orb.lm0.mu,ff=ke,cmap=cmk,ax=ax[1],rasterized=True,
        cbori='vertical',cbloc='right',cax=ax[2],cblab=cblab,
        log=1e2,vmin=mx*0.7/1e2,vmax=mx*0.7,
    )
    ax[0].set(
        yticks=np.arange(Nl),yticklabels=ltik,ylabel='$\\ell$',
        xlabel='$\\zeta/R_{\\rm eq}$',
    )
    ax[1].set_title(f'$\\omega_t/\\Omega={np.array(orb.tide.sg)[idx].real/Om:.3f}$')

    plt.subplots_adjust(top=0.99,bottom=0.05,left=0.05,right=0.98,wspace=0)
    plt.savefig(outdir + 'sph_strat_core_poly_ke.pdf',format='pdf',dpi=200,bbox_inches="tight")
    plt.close()

if __name__=="__main__":

    print('Starting calculations with arguments')
    for k in args.__dict__.keys(): print(k+'=',args.__dict__[k])
    Ns,Nz,Nm,poly_n = args.Ns,args.Nz,args.Nm,args.poly_n
    mm,lmin,lmax,par = args.mm,args.lmin,args.lmax,args.par
    mus,gm,Om = args.mus,args.gm,args.Om

    Nl = int((lmax - lmin)/2) + 1
    if gm is None:
        assert mus is not None,'specify gm or mus'
        outdir = f'./visctide_Ns{Ns}Nz{Nz}Nm{Nm}Nl{Nl}_mus{mus:1e}/'
    elif nus is None:
        assert gm is not None,'specify gm or mus'
        outdir = f'./frictide_Ns{Ns}Nz{Nz}Nm{Nm}Nl{Nl}_gm{gm:1e}/'

    try:
        file= [f for f in os.listdir(outdir) if f.endswith('.hdf5')][0]
        orb = sport.osc_rot_body(filename=outdir + file)
        print('previous calculation loaded')
    except:
        print('initializing new model')
        os.makedirs(outdir,exist_ok=True)

        # Gamma1 can be specified with a AAA approximator, rather than a float
        rh = np.linspace(0,1.,2000)
        Gm1_aaa = sport.aaa.build_aaa_np(ff=Gamma1(rh),zz=rh,itmax=100)

        ent_interfaces = glb_grid(2*Ns)[:Ns].at[-1].set(0)
        ent_interfaces = jnp.insert(ent_interfaces,-1,ent_interfaces[-2]/Ns)

        # spherically symmetric models are initialized as nonrotating (rotation
        # rates are then specified w/calc)
        orb = sport.osc_rot_body(Ns=Ns,Nz=Nz,Nm=Nm,poly_n=poly_n,
            iface_hv=ent_interfaces,G10=Gm1_aaa,Om0=0,bprx_itmax=50,
        )
        orb.plot_eqm(plot_type='1D',save=outdir + 'model1D.png')
        orb.plot_eqm(plot_type='2D',save=outdir + 'model2D.png')

        orb = orb.compute_tides(
            sgf=-Om,mm=mm,lmin=lmin,lmax=lmax,par=par,ltide=2,mus=mus,
            Om=Om, # specifying a cst Om will apply rigid Coriolis to spherical models
            foblate=False, # setting this to True (default False) will force oblate
        )                  # treatment of the model

        orb.write(directory=outdir)
        orb.plot_tide(0,'2D','2D',save=outdir + 'tideplot_2D.png')
        orb.plot_tide(0,'1D','1D',save=outdir + 'tideplot_1D.png')

    plot_ke(0,orb,outdir,Om)

