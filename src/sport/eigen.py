# Module: eigen
# Purpose: normal mode eigenmethods
# Copyright (C) 2026 Janosz Dewberry

# This file is part of SPORT. SPORT is free software: you can redistribute
# it and/or modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation, version 3.
# 
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
# 
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import jax.numpy as jnp
import numpy as np
from jax import vmap,lax,jit,Array,ShapeDtypeStruct,pure_callback
from jax.random import key,uniform
from jax.tree_util import Partial,register_pytree_node_class
from typing import Union,Callable
from functools import partial
from scipy.sparse.linalg import LinearOperator,eigs
from sport.coordinates import sphMap
from sport.equilibria import axiEqm
from sport.lmeshes import lmesh
from sport.zmeshes import zmesh
from sport.krylov import krylov_subspace,rayleigh_ritz,krylov_restart
from sport.solver import wave_vdsolve,lwave_uppass,lwave_matvec
from sport.aaa import aaa_wghts_np,build_aaa

###############################################################################
################################################ Krylov-based iterative methods
###############################################################################

# @jit(static_argnames=('method','scipy_callback','Nk','Nr'))
def compute_modes(
    sg_srch,
    zm: zmesh,
    xm: zmesh,
    imap: Union[sphMap,None],
    xmap: sphMap,
    eqm: axiEqm,
    lm: lmesh,
    jj: Array,
    jt: Array,
    Om: Union[jnp.float64,None]=None,
    gm: Union[jnp.float64,None]=None,
    mus: Union[jnp.float64,Array,None]=None,
    mub: Union[jnp.float64,Array,None]=None,
    method: str='lu',
    scipy_callback: bool=False,
    Nk: int=20,
    Nr: int=2,
    rtol: float=1e-8,
    v0: Union[Array,None]=None,
    **kwargs,
):
    Nl = jj.size
    Nintr= zm.Ns * 2 * Nl * 5 * zm.Nz
    Ntot = Nintr + xm.Ns * Nl * xm.Nz

    if (gm is not None or mus is not None or mub is not None) and v0 is None:
        v0 = uniform(key(3),Ntot,minval=-1.,maxval=1.) + \
            + uniform(key(7),Ntot,minval=-1.,maxval=1.) * 1.j

    # upward pass computes local solutions to homogeneous problem that
    # only need to be computed once, while also inverting or factoring
    # system matrices needed for matvec
    cfh,cfx,iMg,luMg,Rg = lwave_uppass(
        sg=sg_srch,zm=zm,xm=xm,imap=imap,xmap=xmap,eqm=eqm,
        lm=lm,jj=jj,jt=jt,Om=Om,gm=gm,mub=mub,mus=mus,method=method,
    )

    # function for (shift-inverted) calculations of particular solutions
    matvec = Partial(lwave_matvec,
        cfh=cfh,cfx=cfx,sg=sg_srch,zm=zm,xm=xm,imap=imap,xmap=xmap,eqm=eqm,
        lm=lm,jj=jj,jt=jt,Om=Om,gm=gm,mus=mus,mub=mub,iMg=iMg,luMg=luMg,Rg=Rg,
    )

    if scipy_callback==False:
        # Krylov-Schur decomposition in native JAX -> jittable and
        # differentiable, but with all the algorithmic refinement of a
        # sledgehammer
        ww,xx,res = eigx(matvec=matvec,NN=Ntot,Nk=Nk,Nr=Nr,v0=v0,**kwargs)

    else:
        # callback to scipy's eigs (jittable but still slower than both eigx
        # and compute_modes_scipy, and also not differentiable).
        shapes = (
            ShapeDtypeStruct(shape=(Nk+1,),dtype=jnp.complex128),
            ShapeDtypeStruct(shape=(Ntot,Nk+1),dtype=jnp.complex128),
        )
        ww,xx = pure_callback(
            partial(eigs_wrapper,Nk+1,Ntot),shapes,
            cfh,cfx,sg_srch,zm,xm,imap,xmap,eqm,
            lm,jj,jt,Om,gm,mus,mub,iMg,luMg,Rg,
            vmap_method="sequential",
        )
        res = jnp.zeros_like(ww)

    sg = 1./ww + sg_srch
    cfg,cgx = _unpack_efun(xx,zm,xm,jj,Nk+1)
    return sg,cfg,cgx,res

jit_lwave_matvec = jit(lwave_matvec)

def compute_modes_scipy(
    sg_srch,
    zm: zmesh,
    xm: zmesh,
    imap: Union[sphMap,None],
    xmap: sphMap,
    eqm: axiEqm,
    lm: lmesh,
    jj: Array,
    jt: Array,
    Om: Union[jnp.float64,None]=None,
    gm: Union[jnp.float64,None]=None,
    mus: Union[jnp.float64,Array,None]=None,
    mub: Union[jnp.float64,Array,None]=None,
    method: str='lu',
    Nk: int=10,
    **kwargs,
):
    Ntot = (zm.Ns*10*zm.Nz + xm.Ns*xm.Nz)*jj.size

    cfh,cfx,iMg,luMg,Rg = jit(lwave_uppass,static_argnames=('method',))(
        sg=sg_srch,zm=zm,xm=xm,imap=imap,xmap=xmap,eqm=eqm,
        lm=lm,jj=jj,jt=jt,Om=Om,gm=gm,mus=mus,mub=mub,method=method,
    )

    def jmv(xnp):
        xn = jit_lwave_matvec(
            jnp.array(xnp),cfh=cfh,cfx=cfx,sg=sg_srch,zm=zm,xm=xm,
            imap=imap,xmap=xmap,eqm=eqm,lm=lm,jj=jj,jt=jt,Om=Om,
            gm=gm,mus=mus,mub=mub,iMg=iMg,luMg=luMg,Rg=Rg,
        )
        return np.asarray(xn.block_until_ready())

    DD = LinearOperator(matvec=jmv,shape=(Ntot,Ntot))
    ww,xx = eigs(DD,k=Nk+1,which='LM',sigma=None,v0=None)

    sg = 1./jnp.array(ww) + sg_srch
    res= jnp.zeros_like(sg)

    xx = jnp.array(xx)
    cfg,cgx = jit(_unpack_efun,static_argnames=('Ne',))(xx,zm,xm,jj,Nk+1)
    return sg,cfg,cgx,res

def _unpack_efun(xx,zm,xm,jj,Ne):
    Nl = jj.size
    Ni = zm.Ns * 10 * Nl * zm.Nz
    cfg= xx[:Ni].T.reshape(Ne,zm.Ns,Nl,2,5,zm.Nz)[:,:,:,-1]
    cfg= cfg.reshape(Ne,zm.Ns,Nl,5,zm.Nz)
    cgx= xx[Ni:].T.reshape(Ne,xm.Ns,Nl,xm.Nz)
    return cfg,cgx

###############################################################################
########################################### iterative subspace-building methods
###############################################################################

# @jax.jit(static_argnames=('Nk',))
def eigx(
    matvec: Callable,
    NN: int,
    Nr: int=1,
    Nk: int=20,
    rtol: float=1e-8,
    **kwargs,
):
    V,H,f = krylov_subspace(matvec,NN,Nk=Nk,**kwargs)
    ww,yy,res = rayleigh_ritz(V,H,f)

    # Nr should be a low number, so unrolling shouldn't affect compile time much 
    for i in range(1,Nr+1):
        V,H,f,ww,yy,res = krylov_restart(
            V,H,f,ww,yy,res,NN=NN,Ns=i,Nk=Nk,matvec=matvec,
        )

    eigen_vals,yy = jnp.linalg.eig(H)
    eigen_vals = lax.select(
        jnp.abs(eigen_vals.imag)<1e-15,
        eigen_vals.real + 0.j,
        eigen_vals,
    )

    eigen_vecs = V @ yy
    return eigen_vals[:Nk+1],eigen_vecs[:,:Nk+1],res[:Nk+1]

def eigs_wrapper(nsrch,Ntot,
    cfh,cfx,sg,zm,xm,imap,xmap,eqm,lm,jj,jt,Om,gm,mus,mub,iMg,luMg,Rg,
):
    def jmv(xo):
        xn = jit_lwave_matvec(
            jnp.array(xo),cfh=cfh,cfx=cfx,sg=sg,zm=zm,xm=xm,
            imap=imap,xmap=xmap,eqm=eqm,lm=lm,jj=jj,jt=jt,
            Om=Om,gm=gm,mus=mus,mub=mub,iMg=iMg,luMg=luMg,Rg=Rg,
        )
        return np.asarray(xn.block_until_ready())

    DD = LinearOperator(matvec=jmv,shape=(Ntot,Ntot))
    ww,xx = eigs(DD,k=int(nsrch),which='LM',sigma=None,v0=None)
    return ww.astype(np.complex128),xx.astype(np.complex128)

###############################################################################
##################################################### AAA eigenvalue estimation
###############################################################################

def mode_map(
    interval: tuple,
    zm: zmesh,xm: zmesh,imap: sphMap,xmap: sphMap,eqm: axiEqm,
    lm: lmesh,jj: Array,jt: Array,
    Om: Union[jnp.float64,None]=None,
    gm: Union[jnp.float64,None]=None,
    mus: Union[jnp.float64,Array,None]=None,
    mub: Union[jnp.float64,Array,None]=None,
    Ag=None,Bg=None,Cg=None,Lg=None,Ug=None,Xg=None,
    uu: Union[Array,None]=None,vv: Union[Array,None]=None,
    u_seed: Union[int,None]=10,
    v_seed: Union[int,None]=19,
    Nf: int=10,
    itmax: int=100,
    scr_method: str='scan',
    aaa_method: str='np',
    rtol: float=1e-6,
    ctol: float=1e-6,
    ftol: float=1e-2,
    min_depth: int=2,
    max_depth: int=10,
    verbose: bool=True,
) -> np.ndarray:
    '''
    Estimates eigenvalues within a specified frequency interval, by computing
    AAA pole approximations from scalarized resolvents [1]. Calls to iter_map
    make this function difficult to jit, but the underlying work is primarily
    done by calls to a jitted scresolve

    [1] Bruno O. P., Santana M., Trefethen L. N. "Evaluation of Resonances:
    Adaptivity and AAA Rational Approximation of Randomly Scalarized Boundary
    Integral Resolvents." 2026, SIAM Journal on Scientific Computing, 48, 3
    (DOI: 10.1137/24M1690680)

    Required arguments:
        interval:       frequency interval to scan (2-tuple)
        zm:             interior zmesh for the model
        xm:             exterior zmesh for the model
        imap:           interior coordinate mapping for the model
        xmap:           exterior coordinate mapping for the model
        eqm:            equilibrium axiEqm for the model
        lm:             lmesh for the wave calculation
        jj:             spheroidal indices for the wave calculation
        jt:             toroidal indices for the wave calculation

    Optional arguments:
        uu,vv:              random arrays (size [Ns*5*len(jj)*Nz]), or Nones
        u_seed,v_seed:      seeds for uu,vv init (required if uu==None,vv==None)
        gm,mus,mub:         frictional and viscous args
        Ag,Bg,Cg,Lg,Ug,Xg:  pre-computed system matrix blocks (intended to be
                            combined with scr_method='vmap')
        Nf:                 frequency resolution for each batch of scresolves
                            (only used if aaa_method=='jax')
        itmax:              maximum number of AAA iterations at each iter level
                            (only used if aaa_method=='np')
        scr_method:         solve method used in scresolve ('vmap' or 'scan')
        aaa_method:         AAA method ('jax' for fixed grids of scalarized
                            resolvent calculations, 'np' for adaptive evals)
        rtol:               relative tolerance for AAA convergence
        ctol:               AAA tolerance for pole pruning
        ftol:               tolerance for frequency estimate proximity

    Ouput:
        oms:                array of eigenmode frequency estimates
    '''
    NN = zm.Nz * 5 * len(jj) * zm.Ns
    if uu is None:
        assert u_seed is not None,'u_seed is required if uu==None'
        uu = uniform(key(u_seed),NN,minval=-1.,maxval=1.)
    if vv is None:
        assert v_seed is not None,'v_seed is required if vv==None'
        vv = uniform(key(v_seed),NN,minval=-1.,maxval=1.)

    if aaa_method=='np':
        efunc = Partial(eigpoles_np,
            zm=zm,xm=xm,imap=imap,xmap=xmap,eqm=eqm,lm=lm,jj=jj,jt=jt,
            Om=Om,gm=gm,mus=mus,mub=mub,Ag=Ag,Bg=Bg,Cg=Cg,Lg=Lg,Ug=Ug,Xg=Xg,
            uu=uu,vv=vv,u_seed=None,v_seed=None,
            method=scr_method,rtol=rtol,ctol=ctol,itmax=itmax,
        )
    elif aaa_method=='jax':
        def efunc(sglim):
            pol,cov = eigpoles(sglim,
                zm=zm,xm=xm,imap=imap,xmap=xmap,eqm=eqm,lm=lm,jj=jj,jt=jt,
                Om=Om,gm=gm,mus=mus,mub=mub,Ag=Ag,Bg=Bg,Cg=Cg,Lg=Lg,Ug=Ug,Xg=Xg,
                uu=uu,vv=vv,u_seed=None,v_seed=None,
                method=scr_method,rtol=rtol,ctol=ctol,Nf=Nf,
            )
            pol = np.asarray(pol.block_until_ready())
            cov = np.asarray(cov.block_until_ready())
            return pol,cov

    oms = iter_map(
        interval,efunc,min_depth=min_depth,max_depth=max_depth,verbose=verbose,
    )

    # trim out nearby search frequencies (which are already sorted in iter_map)
    isolated_idx = np.where(np.diff(oms)>ftol)[0] + 1
    strt_idx = np.r_[0,isolated_idx]
    gap_sizes = np.diff(np.r_[strt_idx,len(oms)])
    oms = np.add.reduceat(oms,strt_idx)/gap_sizes
    return oms

@jit(static_argnames=('method','Nf'))
def eigpoles(sglim,zm,xm,imap,xmap,eqm,lm,jj,jt,
    Om=None,gm=None,mus=None,mub=None,
    Ag=None,Bg=None,Cg=None,Lg=None,Ug=None,Xg=None,
    uu=None,vv=None,u_seed=None,v_seed=None,
    method='scan',rtol=1e-6,ctol=1e-6,Nf=10,
):
    sgs = jnp.linspace(sglim[0],sglim[1],Nf)

    u,v,uFv = scresolve(
        sgs,zm,xm,imap,xmap,eqm,lm,jj,jt,Om,gm,mus,mub,Ag,Bg,Cg,Lg,Ug,Xg,
        uu,vv,u_seed,v_seed,method=method,
    )

    aaa = build_aaa(ff=uFv,zz=sgs,ctol=ctol,rtol=rtol,itmax=sgs.size)
    conv= (aaa.jdx[-1]==0)

    return aaa.pol,conv

def eigpoles_np(sglim,zm,xm,imap,xmap,eqm,lm,jj,jt,
    Om=None,gm=None,mus=None,mub=None,
    Ag=None,Bg=None,Cg=None,Lg=None,Ug=None,Xg=None,
    uu=None,vv=None,u_seed=None,v_seed=None,
    method='scan',rtol=1e-6,ctol=1e-6,itmax=100,
):
    def scr(sg):
        u,v,uFv = scresolve(jnp.array(sg),
            zm,xm,imap,xmap,eqm,lm,jj,jt,Om,gm,mus,mub,Ag,Bg,Cg,Lg,Ug,Xg,
            uu,vv,u_seed,v_seed,method=method,
        )
        return np.asarray(uFv.block_until_ready())

    ff,zz,_,_,_,_,pol,res,zer,mxe = aaa_wghts_np(
        ff=scr,DD=sglim,rtol=rtol,ctol=ctol,itmax=itmax,
    )
    conv = (mxe[-1]<=np.mean(abs(ff))*rtol)
    return pol,conv

@jit(static_argnames=('method',))
def scresolve(
    sgs: Union[Array,jnp.float64,float],
    zm: zmesh,xm: zmesh,imap: sphMap,xmap: sphMap,eqm: axiEqm,
    lm: lmesh,jj: Array,jt: Array,
    Om: Union[jnp.float64,None]=None,
    gm: Union[jnp.float64,None]=None,
    mus: Union[jnp.float64,Array,None]=None,
    mub: Union[jnp.float64,Array,None]=None,
    Ag=None,Bg=None,Cg=None,Lg=None,Ug=None,Xg=None,
    uu: Union[Array,None]=None,vv: Union[Array,None]=None,
    u_seed: Union[int,None]=None,v_seed: Union[int,None]=None,
    method='scan',
):
    NN = zm.Nz * 5 * len(jj) * zm.Ns
    if uu is None: uu = uniform(key(u_seed),NN,minval=-1.,maxval=1.)
    if vv is None: vv = uniform(key(v_seed),NN,minval=-1.,maxval=1.)

    sgs,cfg,cfx = wave_vdsolve(
        sgs,vv,zm,xm,imap,xmap,eqm,lm,jj,jt,Om,gm,mus,mub,
        Ag=Ag,Bg=Bg,Cg=Cg,Lg=Lg,Ug=Ug,Xg=Xg,method=method,
    )
    Fiv = cfg.reshape((sgs.size,zm.Ns*len(jj)*zm.Nz*5)).T
    return uu,vv,jnp.conj(uu) @ Fiv

def iter_map(itrvl,efunc,lm=np.array([]),depth=0,min_depth=2,max_depth=10,verbose=True):

    CC = np.linspace(itrvl[0],itrvl[1],3)
    for Ci in [CC[i:i+2] for i in range(2)]:
        if verbose: print('\nmapping eigenvalues between',Ci[0],Ci[1])

        lm = np.nan_to_num(lm)
        No = len(lm[(lm.real >= Ci[0]) * (lm.real < Ci[1])])

        lm_new,conv = efunc((Ci[0],Ci[1]))
        lm_new = lm_new[(lm_new.real >= Ci[0]) * (lm_new.real < Ci[1])]
        Nn = len(lm_new)

        if (Nn!=No and depth<max_depth) or depth<min_depth or conv==False:
            if verbose:
                print(f'diving (N_new={Nn},N_old={No},depth={depth},conv={conv})')
            lm_new = iter_map(itrvl=Ci,efunc=efunc,lm=lm_new,
                depth=depth+1,min_depth=min_depth,max_depth=max_depth,
                verbose=verbose,
            )
        lm = np.r_[lm[(lm.real < Ci[0])], lm_new, lm[(lm.real >= Ci[1])]]
    lm = lm[(lm.real>=itrvl[0]) * (lm.real <= itrvl[1])]
    lm = np.sort(lm)
    return lm

