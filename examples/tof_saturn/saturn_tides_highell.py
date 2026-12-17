import os
import jax
import jax.numpy as jnp
import numpy as np
import sport
from tof import *
from plotting import *
from utils import *
import argparse

# Modified script for running tidal calculations with a larger number of
# spherical harmonics. Tidal flows are removed after writting to disk, to
# eliminate memory overhead of previously computed tide solutions

parser = argparse.ArgumentParser(description="Saturn tide args")
parser.add_argument("-s","--Ns",type=int,default=40,help="Number of subdomains")
parser.add_argument("-z","--Nz",type=int,default=16,help="Chebyshev resolution")
parser.add_argument("-m","--Nm",type=int,default=200,help="Legendre quadrature res")
parser.add_argument("-f","--Nf",type=int,default=600,help="Tidal frequency res")
parser.add_argument("-mm","--mm",type=int,default=2,help="Azimuthal wavenumber")
parser.add_argument("-lmn","--lmin",type=int,default=2,help="Minimum harmonic degree")
parser.add_argument("-lmx","--lmax",type=int,default=100,help="Max harmonic degree")
parser.add_argument("-pr","--par",type=int,default=1,help="Equatorial parity")
parser.add_argument("-n","--nus",type=float,default=None,help="Kinematic shear viscosity")
parser.add_argument("-g","--gm",type=float,default=None,help="Frictional damping coeff")
parser.add_argument("-p","--plot_all",type=bool,default=False,help="Plotting flag")
parser.add_argument("-i","--slice_idx",type=int,default=0,help="Plotting slice")

toffile = './tof_data.pkl'

if __name__=="__main__":

    args = parser.parse_args()
    print('Starting calculations with arguments')
    for k in args.__dict__.keys(): print(k+'=',args.__dict__[k])

    Ns,Nz,Nm,Nf,nus,gm = args.Ns,args.Nz,args.Nm,args.Nf,args.nus,args.gm
    mm,lmin,lmax,par   = args.mm,args.lmin,args.lmax,args.par
    plot_all,slice_idx = args.plot_all,args.slice_idx

    omts = 0.4*jnp.linspace(-2.,-0.01,Nf)
    Nl = int((lmax - lmin)/2) + 1

    if gm is None:
        assert nus is not None,'specify gm or nus'
        outdir = f'./visctide_Ns{Ns}Nz{Nz}Nm{Nm}Nl{Nl}Nf{Nf}_nus{nus:1e}_seq/'
    elif nus is None:
        assert gm is not None,'specify gm or nus'
        outdir = f'./frictide_Ns{Ns}Nz{Nz}Nm{Nm}Nl{Nl}Nf{Nf}_gm{gm:1e}_seq/'

    try:
        file= [f for f in os.listdir(outdir) if f.endswith('.hdf5')][0]
        omts= np.load(outdir + 'omt.npy')
        k22 = np.load(outdir + 'k22.npy')
        DD  = np.load(outdir + 'DD.npy')
        strt= k22.size
        print('previously computed calculations loaded')
        if strt<omts.size:
            print(f'starting from om_t={omts[strt]}\n')
    except:
        print('initializing new model')
        os.makedirs(outdir,exist_ok=True)
        np.save(outdir + 'omt.npy',np.array(omts).flatten())
        k22= np.array([])
        DD = np.array([])
        strt= 0

    orb = tof_orb(Ns=Ns,Nz=Nz,Nm=Nm,toffile=toffile)
    Rout = float(orb.mapx.rr[-1,orb.Nm,-1])
    mus = None if nus is None else nus * orb.eqm.rho
    lm,jj,jt = sport.wave_lbasis(Nm,mm,lmin,lmax,par)
    Om = float(orb.eqm.Om[0,0,0])
    omtOm = omts.flatten()/Om

    mem_status()
    for i,omt in enumerate(omts[strt:],start=strt):

        with jax.log_compiles(True):
            orb = orb.compute_tides(
                sgf=omt,mm=mm,lmin=lmin,lmax=lmax,par=par,ltide=2,mus=mus,gm=gm,
            )

        print('computing dissipation rates and Love numbers')
        k22 = np.r_[k22,np.array(orb.tide.cfx)[0,-1,0,-1] * Rout**3]
        np.save(outdir + 'k22.npy',np.array(k22))

        if gm is None:
            Dn = visc_dissipation(i,omt,orb,lm,jj,jt,mus)
        else:
            Dn = fric_dissipation(i,omt,orb,gm)
        DD = np.r_[DD,np.array(Dn)]
        np.save(outdir + 'DD.npy',DD)

        orb.write(filename=f'tide{i}.hdf5',directory=outdir)

        if plot_all==True or i==slice_idx:
            print(f'plotting tide (i={i})')
            save1D,save2D = [outdir + 'tide%.5i_omt%.4f'%(i,omt)+f'{k}D.png' for k in [1,2]]
            orb.plot_tide(0,'1D','1D',save=save1D)
            orb.plot_tide(0,'2D','2D',save=save2D)
            plot_k22_slices(omtOm,k22[:i+1],orb,DD[:i+1]/Om,slice_idx=0,
                filename=outdir + 'satide_idx%.5i.png'%i,fmt='png',
            )

        orb = orb.remove_tide(0)
        mem_status()
