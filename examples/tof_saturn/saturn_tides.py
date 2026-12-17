import os
import jax
import jax.numpy as jnp
import numpy as np
import sport
from tof import *
from plotting import *
from utils import *
import argparse

parser = argparse.ArgumentParser(description="Saturn tide args")
parser.add_argument("-s","--Ns",type=int,default=10,help="Number of subdomains")
parser.add_argument("-z","--Nz",type=int,default=16,help="Chebyshev resolution")
parser.add_argument("-m","--Nm",type=int,default=100,help="Legendre quadrature res")
parser.add_argument("-f","--Nf",type=int,default=100,help="Tidal frequency res")
parser.add_argument("-b","--batch_size",type=int,default=20,help="Batch size")
parser.add_argument("-mm","--mm",type=int,default=2,help="Azimuthal wavenumber")
parser.add_argument("-lmn","--lmin",type=int,default=2,help="Min harmonic degree")
parser.add_argument("-lmx","--lmax",type=int,default=16,help="Max harmonic degree")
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
    batch_size = args.batch_size

    Nbatch = int(Nf/batch_size)
    omts = 0.4*jnp.linspace(-2.,-0.01,Nf).reshape(Nbatch,batch_size)

    # make output directory:
    Nl = int((lmax - lmin)/2) + 1
    if gm is None:
        assert nus is not None,'specify gm or nus'
        outdir = f'./visctide_Ns{Ns}Nz{Nz}Nm{Nm}Nl{Nl}Nf{Nf}_nus{nus:1e}/'
    elif nus is None:
        assert gm is not None,'specify gm or nus'
        outdir = f'./frictide_Ns{Ns}Nz{Nz}Nm{Nm}Nl{Nl}Nf{Nf}_gm{gm:1e}/'

    try:
        file= [f for f in os.listdir(outdir) if f.endswith('.hdf5')][0]
        orb = sport.osc_rot_body(filename=outdir + file)
        omts= np.load(outdir + 'omt.npy')
        k22 = np.load(outdir + 'k22.npy')
        DD  = np.load(outdir + 'DD.npy')
        strt= orb.tide.sg.size
        print('previously computed model loaded')
        if strt<omts.size:
            print(f'starting from om_t={omts[strt]}\n')
        omts = omts.reshape(Nbatch,batch_size)
        strt = int(strt/batch_size)

    except:
        print('initializing new model')
        os.makedirs(outdir,exist_ok=True)
        np.save(outdir + 'omt.npy',np.array(omts).flatten())
        orb = tof_orb(Ns=Ns,Nz=Nz,Nm=Nm,toffile=toffile)
        DD = np.array([])
        strt= 0

    Rout = float(orb.mapx.rr[-1,orb.Nm,-1])
    mus = None if nus is None else nus * orb.eqm.rho
    lm,jj,jt = sport.wave_lbasis(Nm,mm,lmin,lmax,par)
    bid = jnp.arange(batch_size)
    Om = float(orb.eqm.Om[0,0,0])
    omtOm = omts.flatten()/Om

    for i,omt in enumerate(omts[strt:],start=strt):
        ib = i * batch_size

        orb = orb.compute_tides(
            sgf=omt,mm=mm,lmin=lmin,lmax=lmax,par=par,ltide=2,mus=mus,gm=gm,
        )

        print('computing dissipation rates and Love numbers')
        k22 = np.array(orb.tide.cfx[:,-1,0,-1]) * Rout**(2+1)
        np.save(outdir + 'k22.npy',np.array(k22))

        if gm is None:
            Dn = [visc_dissipation(ib+j,omt[j],orb,lm,jj,jt,mus) for j in bid]
        else:
            Dn = [fric_dissipation(ib+j,omt[j],orb,gm) for j in bid]
        DD = np.r_[DD,np.array(Dn)]
        np.save(outdir + 'DD.npy',DD)

        orb.write(directory=outdir)

        for j in bid:
            idx = ib + j

            if plot_all==True or idx == slice_idx:
                print(f'plotting tide (i={idx})')
                save1D,save2D = [
                    outdir+'tide%.5i_omt%.4f'%(idx,omt[j])+f'{k}D.png' for k in [1,2]
                ]
                orb.plot_tide(idx,'2D','2D',save=save1D)
                orb.plot_tide(idx,'1D','1D',save=save2D)
                plot_k22_slices(
                    omtOm,k22[:idx+1],orb,DD[:idx+1]/Om,slice_idx=idx,
                    filename=outdir + 'satide_idx%.5i.png'%idx,fmt='png',
                )

        mem_status()

    print('making final output plot')
    plot_k22_slices(omts.flatten()/Om,k22,orb,DD/Om,'ph',slice_idx=slice_idx,
        filename=outdir + f'Saturn_visctide_idx{slice_idx}.pdf',
    )
