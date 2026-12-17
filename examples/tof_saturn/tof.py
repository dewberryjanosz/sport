import jax
import jax.numpy as jnp
import numpy as np
import pickle
import sport
from sport.lmeshes import build_lmesh
from scipy.signal import savgol_filter
from scipy.integrate import simpson

def tof_orb(Ns,Nz,Nm,toffile,sgpoly=3,GG=6.6743e-8):

    with open(toffile,'rb') as f: tof = pickle.load(f)

    # scalars:
    dm= 4*np.pi*tof['vectors']['l']**2*tof['vectors']['rho']
    M = simpson(dm,tof['vectors']['l'])
    R = tof['scalars']['req']
    Rp= tof['scalars']['rpol']/tof['scalars']['req'],
    Rm= tof['vectors']['l'][-1],
    Om= np.sqrt(tof['scalars']['q'])

    # 1D profiles on mean radii:
    ll  = tof['vectors']['l']/R
    rh1 = tof['vectors']['rho']*R**3/M
    pp1 = tof['vectors']['p']*R**4/GG/M/M
    N2  = tof['vectors']['n2']*R**3/M/GG
    Gm1 = tof['vectors']['gamma1']
    Om1 = Om * np.ones_like(rh1)

    # set gamma to Gamma_1 in regions where N^2 is supposed to equal zero:
    gm = np.gradient(np.log(pp1),np.log(rh1))
    gm[(N2==0)] = Gm1[(N2==0)]

    # smooth gamma within stratified regions:
    if sgpoly is not None:

        # convective/stratified boundaries:
        sid = np.where(N2!=0)[0]
        bdry= np.r_[0,np.where(np.diff(sid)!=1)[0],len(sid)]

        # smooth in each stratified region:
        for i,j in zip(bdry[:-1],bdry[1:]):
            idx = sid[i+1:j]
            win = int(ll[idx].size/16.)
            if not win%2: win += 1
            gm[idx] = savgol_filter(gm[idx],
                window_length=win,
                polyorder=sgpoly,
            )

        # correct minor overshoot:
        if np.all(N2>=0): gm = np.minimum(Gm1,gm)

    # shape functions -> 2D radius grid
    skeys = ['s0','s2','s4','s6','s8']
    sfuns = np.array([tof['vectors'][k] for k in skeys])

    lm0 = jax.jit(build_lmesh,static_argnames=('Nm',))(Nm,mm=0,mg=0)
    nrm = np.sqrt((2*lm0.ll + 1)/4./np.pi)[:10][::2]
    Pns = np.array(lm0.d0[:,:10])[:,::2]/nrm[None,:]
    shapes = sfuns[:,:,None] * Pns.T[:,None,:]
    rr1 = ll[:,None]*(1. + np.sum(shapes,axis=0))
    rr1 = rr1/rr1[-1,Nm]

    return sport.osc_rot_body(Ns=Ns,Nz=Nz,Nm=Nm,lm0=lm0,Om0=Om1,
        rr0=rr1,rh0=rh1,pp0=pp1,gm0=gm,G10=Gm1,NN0=np.sqrt(N2),
    )
