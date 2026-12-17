import os
import jax
import jax.numpy as jnp
import numpy as np
import sport
import argparse
from sport.waves import shear_stress
from sport.coordinates import metric
from sport.chebyshev import glb_grid
from plotting import plot_k22_slices

parser = argparse.ArgumentParser(description="Polytropic isentide args")
parser.add_argument("-s","--Ns",type=int,default=10,help="Number of subdomains")
parser.add_argument("-z","--Nz",type=int,default=16,help="Chebyshev resolution")
parser.add_argument("-m","--Nm",type=int,default=100,help="Legendre quadrature res")
parser.add_argument("-f","--Nf",type=int,default=200,help="Tidal frequency res")
parser.add_argument("-o","--Om",type=int,default=0.5,help="Rotation rate")
parser.add_argument("-b","--batch_size",type=int,default=10,help="Batch size")
parser.add_argument("-mm","--mm",type=int,default=2,help="Azimuthal wavenumber")
parser.add_argument("-lmn","--lmin",type=int,default=2,help="Min harmonic degree")
parser.add_argument("-lmx","--lmax",type=int,default=16,help="Max harmonic degree")
parser.add_argument("-pr","--par",type=int,default=1,help="Equatorial parity")
parser.add_argument("-g","--gm",type=float,default=None,help="Frictional damping coeff")
parser.add_argument("-ms","--mus",type=float,default=None,help="Dynamic shear viscosity")
parser.add_argument("-p","--plot_all",type=bool,default=False,help="Plotting flag")
parser.add_argument("-i","--slice_idx",type=int,default=None,help="Plotting slice")

@jax.jit
def visc_dissipation(idx,om,orb,lm,jj,jt,mus):
    jis = -1.j * om * shear_stress(idx,orb.tide,orb.zmi,orb.mapi,lm,jj,jt)
    gij = metric(orb.mapi)
    sij = jnp.einsum(
        'ki...,jk...->ji...',gij,jnp.einsum('jk...,ki...->ji...',gij,jis),
    )
    S2 = jnp.sum(jnp.sum(jnp.conj(sij)*jis,axis=1),axis=0).real
    return jnp.sum(mus*S2*orb.mapi.dV)

@jax.jit
def fric_dissipation(idx,om,orb,gm):
    xi = orb.tidal_displacement(idx)
    return jnp.sum(
        jnp.abs(jnp.sum(jnp.conj(xi)*xi,axis=0))*orb.mapi.dV*orb.eqm.rho,
    ) * gm * om**2/ 2.

if __name__=="__main__":

    args = parser.parse_args()
    print('Starting calculations with arguments')
    for k in args.__dict__.keys(): print(k+'=',args.__dict__[k])

    Ns,Nz,Nm,Nf,mus,gm = args.Ns,args.Nz,args.Nm,args.Nf,args.mus,args.gm
    Om,mm,lmin,lmax,par = args.Om,args.mm,args.lmin,args.lmax,args.par
    batch_size,plot_all,slice_idx = args.batch_size,args.plot_all,args.slice_idx

    tidal_freq = jnp.linspace(-4,4,Nf)

    Nbatch = int(Nf/batch_size)
    tidal_freq = jnp.linspace(-4,4,Nf).reshape(Nbatch,batch_size)

    if slice_idx is None: slice_idx = int(Nf*3/8)

    # make output directory:
    Nl = int((lmax - lmin)/2) + 1
    if gm is None:
        assert mus is not None,'specify gm or mus'
        outdir = f'./isentide_Om{Om:.2f}Ns{Ns}Nz{Nz}Nm{Nm}Nl{Nl}Nf{Nf}_mus{mus:1e}/'
    elif mus is None:
        assert gm is not None,'specify gm or mus'
        outdir = f'./isentide_Om{Om:.2f}Ns{Ns}Nz{Nz}Nm{Nm}Nl{Nl}Nf{Nf}_gm{gm:1e}/'
    os.makedirs(outdir,exist_ok=True)
    np.save(outdir + 'omt.npy',np.array(tidal_freq).flatten())

    # initialize model, or load previously computed one:
    try:
        file= [f for f in os.listdir(outdir) if f.endswith('.hdf5')][0]
        orb = sport.osc_rot_body(filename=outdir + file)

        tidal_freq = np.load(outdir + 'omt.npy')
        k22= np.load(outdir + 'k22.npy')
        DD = np.load(outdir + 'DD.npy')
        strt= orb.tide.sg.size
        print('previously computed model loaded')

        if strt<tidal_freq.size:
            print(f'starting from om_t={tidal_freq[strt]}\n')
        tidal_freq = tidal_freq.reshape(Nbatch,batch_size)
        strt= int(strt/batch_size)

    except:
        print('initializing new model')
        # interfaces defined in terms of enthalpy values ranging from H=1 (r=0)
        # to H=0 (r=r_surf) can be specified; here, adding in an interface with
        # 0<H<<1 puts a thin outer subdomain close to the surface to better resolve
        # viscous boundary layers that can become a problem near tidal_freq~0
        ent_interfaces = glb_grid(2*Ns)[:Ns].at[-1].set(0)
        ent_interfaces = jnp.insert(ent_interfaces,-1,ent_interfaces[-2]/10.)

        orb = sport.osc_rot_body(Ns=Ns,Nz=Nz,Nm=Nm,poly_n=1.5,G10=5./3,Om0=Om,
            iface_hv=ent_interfaces,
        )
        DD = np.array([])
        strt= 0

    # needed for dissipation rate calculations
    Rout = float(orb.mapx.rr[-1,orb.Nm,-1])
    lm,jj,jt = sport.wave_lbasis(Nm,mm,lmin,lmax,par)
    bid = jnp.arange(batch_size)
    for i,omt in enumerate(tidal_freq[strt:],start=strt):
        ib = i * batch_size

        # calls to orb.compute_tides keep track of state by returning a new
        # pytree with an updated tide, rather than updating tide in-place.
        # An ORB's compute_tides class method will automatically compile the
        # main working call to solver.tide_dsolve. Alternatively, tide_dsolve
        # can be directly incorporated into other jit-compiled functions or
        # JAX transformations (e.g., grad)
        orb = orb.compute_tides(
            sgf=omt,    # tidal frequency (in rotating frame for rigid rotators)
            mm=mm,      # azimuthal wavenumber of tidal response
            lmin=lmin,  # min. harmonic degree of tidal response
            lmax=lmax,  # max. harmonic degree of tidal response
            par=par,    # equatorial parity of tide (-1=odd,+1=even,0=None)
            ltide=2,    # min degree in expansion of tidal potential
            ltmax=None, # max degree in tidal potential (default None -> ltmax=ltide)
            gm=gm,      # frictional damping applied to tide
            mus=mus,    # dynamic shear viscosity applied to tide
            verbose=True,# set to False for quiet mode
        )

        # the spherical harmonics used for oblate models are in spheroidal
        # coordinates, so Love numbers need to be evaluated with a correction
        print('computing dissipation rates and Love numbers')
        k22 = np.array(orb.tide.cfx[:,-1,0,-1]) * Rout**(2+1)
        np.save(outdir + 'k22.npy',np.array(k22))

        if gm is None:
            Dn = [visc_dissipation(ib+j,omt[j],orb,lm,jj,jt,mus) for j in bid]
        elif mus is None:
            Dn = [fric_dissipation(ib+j,omt[j],orb,gm) for j in bid]
        DD = np.r_[DD,np.array(Dn)]
        np.save(outdir + 'DD.npy',DD)

        orb.write(directory=outdir)

        for j in bid:
            idx = ib + j

            # plotting calls to matplotlib can dominate the run-time
            if plot_all==True or idx == slice_idx:
                print(f'plotting tide (i={idx})')
                save1D,save2D = [
                    outdir+'tide%.5i_omt%.4f'%(idx,omt[j])+f'{k}D.png' for k in [1,2]
                ]
                orb.plot_tide(idx,'2D','2D',save=save2D)
                orb.plot_tide(idx,'1D','1D',save=save1D)
                plot_k22_slices(
                    tidal_freq.flatten() if Om==0 else tidal_freq.flatten()/Om,
                    k22[:idx+1],DD[:idx+1]/Om,orb,'ph',slice_idx=idx,
                    filename=outdir + 'isentide_idx%.5i.png'%idx,fmt='png',
                )

    print('making final output plot')
    plot_k22_slices(
        tidal_freq.flatten() if Om==0 else tidal_freq.flatten()/Om,
        k22,DD/Om,orb,'ph',slice_idx=slice_idx,
        filename=outdir + f'isentide_idx{slice_idx}.pdf',
    )

