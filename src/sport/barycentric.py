# Module: barycentric 
# Purpose: barycentric weight calculation and  evaluation 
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
from jax.random import key,permutation

###############################################################################
########################################################### barycentric weights
###############################################################################

def blag_wgen(xx,seed=10):
    '''
    Computes the weights wj = 1/prod_{j!=k}[x_j - x_k] used in barycentric
    Lagrange interpolation, for a general grid xx
    '''
    dx = xx[:,None] - xx[None,:]

    # multiply by interval "capacity" and shuffle order to mitigate underflow
    # or overflow for very large intervals or small separations
    CC = (jnp.amax(xx) - jnp.amin(xx))/4. 
    dx = dx[permutation(key(seed),xx.size),:]/CC

    dx = jnp.prod(jnp.where(dx==0,1.,dx),axis=0)
    return jnp.amin(jnp.abs(dx)) / dx

def blag_wglb(N,dtp=jnp.float64):
    '''
    Barycentric Lagrange weights for a Gauss-Lobatto grid
    '''
    wj = (-1.)**jnp.arange(N,dtype=dtp)
    return wj.at[0].mul(0.5).at[-1].mul(0.5)

def blag_dxi(xx,xn):
    '''
    Pre-computes and the difference between xx and a new grid xn, 1./(xx - xn)). 
    Separated from barycentric Lagrange interpolation because of independence
    of the interpolant (and hence can be pre-computed and reapplied)

    Returns both 1./(xx - xn), and a corresponding indicator array for values
    with xx==xn (which need to be corrected during barycentric evaluation). xn
    must be 1D, but xx can have an additional leading axis (as for zz grid with
    shape [Ns,Nz])
    '''
    dxn = xn[:,None] - jnp.atleast_2d(xx)
    dx0 = (dxn==0)
    return 1./jnp.where(dx0,1.,dxn), dx0

###############################################################################
#################################### barycentric evaluation and differentiation
###############################################################################

def bareval(xx,ff,xn,wj=None,dxi=None,dx0=None,seed=10):
    '''
    Given 1D evaluations of a function (ff) on a grid (xx), applies the 
    barycentric formula [1]

        rr(x) = [sum_j wj*fj/(x - xx_j)] / [sum_j wj/(x - xx_j)]

    to evaluate ff on a new grid xn. Allows for weights that are pre-computed
    (with, e.g., AAA), or automatically computed from Lagrange's formula

    [1] Jean-Paul Berrut & Lloyd N. Trefethen. "Barycentric Lagrange 
    Interpolation." SIAM Review, 2004, 46, 501 (DOI: 10.1137/S0036144502417715)
    '''
    shape = xn.shape
    xn = xn.ravel()

    # for xx.ndim==2, leading axis is interpretted as subdomain axis for a zmesh 
    if xx.ndim==2:
        if wj is None: wj = blag_wglb(xx.shape[1],dtp=xx.dtype)
        # identifies segment indices along axis 0 of xx,ff for each point in xn
        seg_idx = jnp.clip(jnp.searchsorted(xx[:,-1],xn),0,xx.shape[0]-1)
    else:
        if wj is None: wj = blag_wgen(xx,seed)
        seg_idx = None

    if dxi is None or dx0 is None: dxi,dx0 = blag_dxi(xx[seg_idx],xn)
    wdx = wj[None] * dxi

    f2d= ff[seg_idx]
    fj = jnp.sum(jnp.where(dx0,f2d,0.),axis=1) # ff @ pts where xn==xx
    rr = jnp.sum(wdx*f2d,axis=1) / jnp.sum(wdx,axis=1) # rational approx
    return jnp.where(jnp.any(dx0,axis=1),fj,rr).reshape(shape)

def barediff(xx,ff,xn,wj=None,dxi=None,dx0=None,seed=10):
    '''
    Computes the derivative of a function (ff) evaluated on a grid (xx), using
    barycentric rational approximation formulae [1] and weights that are either
    provided (from e.g., AAA) or computed automatically from Lagrange's formula

    [1] C. Schneider & W. Werner. "Some new aspects of rational interpolation."
    1986, Math. Comput. 47, 285–299 (DOI: 10.2307/2008095)
    '''
    shape = xn.shape
    xn = xn.ravel()

    if xx.ndim==2:
        if wj is None: wj = blag_wglb(xx.shape[1],dtp=xx.dtype)
        seg_idx = jnp.clip(jnp.searchsorted(xx[:,-1],xn),0,xx.shape[0]-1)
    else:
        if wj is None: wj = blag_wgen(xx,seed)
        seg_idx = None

    if dxi is None or dx0 is None: dxi,dx0 = blag_dxi(xx[seg_idx],xn)
    wdx = wj[None] * dxi

    f2d= ff[seg_idx,:]
    fj = jnp.sum(jnp.where(dx0,f2d,0.),axis=1)
    den= jnp.sum(wdx,axis=1)
    rr = jnp.sum(wdx*f2d,axis=1) / den 

    x2d = xx[seg_idx,:] 
    dx2 = x2d[:,:,None] - x2d[:,None]
    d2i = 1./jnp.where(dx2==0,1.,dx2)
    dff = jnp.sum(
        -(f2d[:,:,None] - f2d[:,None])*d2i*wj[None,None,:]/wj[None,:,None],
        axis=-1,
    )
    dfj = jnp.sum(jnp.where(dx0,dff,0.),axis=1) # deriv evals at xx
    drr = jnp.sum(wdx * dxi * (rr[:,None] - f2d),axis=1) / den 
    return jnp.where(jnp.any(dx0,axis=1),dfj,drr).reshape(shape)
