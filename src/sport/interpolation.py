# Module: interpolation
# Purpose: 1D and 2D interpolation wrappers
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
from jax import jit,vmap
from jax.lax import switch,select
from jax.tree_util import register_pytree_node_class
from jax.random import permutation,key
from functools import partial
from .aaa import build_aaa,build_batch_aaa,aaa_wghts_np
from .fdiff import compute_dfdxn
from .barycentric import bareval

############################################################################
########################################################### 1D interpolators
############################################################################

def linterp(z0,f0,zn,left='extrapolate',right='extrapolate',**kwargs):
    '''
    quick and very dirty linear interpolation
    '''
    zz = z0.flatten()
    ff = f0.flatten()
    idx= jnp.argsort(zz)
    return jnp.interp(zn,zz[idx],ff[idx],left=left,right=right)

def finterp(z0,f0,zn,**kwargs):
    '''
    Higher order interpolation involving Lagrange basis for an arbitrary
    grid. Applies linear extrapolation beyond endpoints for stability
    '''
    zz = z0.flatten()
    ff = f0.flatten()
    zzn= zn.flatten()
    idx= jnp.argsort(zz)
    shape = zn.shape

    trp= compute_dfdxn(ff[idx],zz[idx],zzn,od=0)

    # fall back to linear interpolation for extrapolation, or at nan values
    # (which can result in particular from insufficiently dense pts in z0)
    lid= jnp.logical_or(
        jnp.logical_or(zzn>zz[idx][-1],zzn<zz[idx][0]),
        jnp.isnan(trp),
    )
    return select(lid,linterp(zz,ff,zzn),trp).reshape(shape)

def aaaterp(z0,f0,zn,rtol=1e-8,ctol=0,itmax=20,**kwargs):
    '''
    Generally quite slow, but about as accurate as the input rtol, if input
    itmax is large enough that the algorithm converges.
    '''
    return build_aaa(
        ff=f0.flatten(),zz=z0.flatten(),rtol=rtol,ctol=ctol,itmax=itmax,
    ).eval(zn)

def aaaterp_np(z0,f0,zn,rtol=1e-8,ctol=0,itmax=100,**kwargs):
    '''
    AAA interpolation using numpy, rather than JAX; much better for anything
    that might require a smaller number of iterations (and hence SVDs limited
    to the very small matrices generated in the early iterations)
    '''
    _,_,zj,wj,fj,*_ = aaa_wghts_np(ff=f0,zz=z0,rtol=rtol,ctol=ctol,itmax=itmax)
    return bareval(zj,fj,zn,wj=wj)

def blagterp(z0,f0,zn,wj=None,dxi=None,dx0=None,seed=10):
    '''
    uses barycentric Lagrange interpolation [1] to map function grid-point evals
    f0 on z0 to evaluations on zn. Falls back to linear extrapolation outside
    domain of z0

    [1] Jean-Paul Berrut & Lloyd N. Trefethen. "Barycentric Lagrange Interpolation."
    SIAM Review, 2004, 46, 501 (DOI: 10.1137/S0036144502417715)
    '''
    zz,ff,zzn = z0.flatten(),f0.flatten(),zn.flatten()
    ft = bareval(zz,ff,zn,wj,dxi,dx0,seed)
    idx= jnp.argsort(zz)
    out= jnp.logical_or(zzn>zz[idx][-1],zzn<zz[idx][0])
    return select(out,linterp(zz,ff,zzn),ft).reshape(zn.shape)

############################################################################
########################################################### 2D interpolators
############################################################################

def latiterp_lag(rsrc,fsrc,rdst,iax=(None,1,1),oax=1):
    return vmap(bareval,in_axes=iax,out_axes=oax)(rsrc,fsrc,rdst)

#@jit(static_argnames=('itmax','in_axes','out_axes'))
def latiterp(
    rsrc: 'jnp.ndarray',
    fsrc: 'jnp.ndarray',
    rdst: 'jnp.ndarray',
    in_axes: 'tuple',
    out_axes: 'int',
    itype: 'int'=1,
    rtol: 'jnp.float64'=1e-8,
    ctol: 'jnp.float64'=0,
    itmax: 'int'=30,
    **kwargs,
):
    '''
    interpolation from one (2D) radial grid to another, assuming both share
    the same lmesh of latitudinal points
    '''
    branches = [
        partial(_lin2d,in_axes,out_axes),
        partial(_fin2d,in_axes,out_axes),
        partial(_aaa2d,in_axes,out_axes,rtol,ctol,itmax),
    ]
    return switch(itype,branches,rsrc,fsrc,rdst)

def _lin2d(in_axes,out_axes,ri,fi,ro):
    return vmap(linterp,in_axes=in_axes,out_axes=out_axes)(ri,fi,ro)

def _fin2d(in_axes,out_axes,ri,fi,ro):
    return vmap(finterp,in_axes=in_axes,out_axes=out_axes)(ri,fi,ro)

def _aaa2d(in_axes,out_axes,rtol,ctol,itmax,ri,fi,ro):
    ax0,ax1,ax2 = in_axes
    aab = build_batch_aaa(
        fi,ri,batch_axes=(ax1,ax0),rtol=rtol,ctol=ctol,itmax=itmax,
    )
    return vmap(bareval,in_axes=(0,0,ax2,0),out_axes=out_axes)(
        aab.zj,aab.fj,ro,aab.wj,
    )
