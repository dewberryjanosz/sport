# Module: projection
# Purpose: functions for projecting NCCs, and applying Kronecker products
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
from jax import vmap
from jax.lax import select
from .array_utils import block_diags

############################################################################
# Kronecker delta type projection distributors
############################################################################

def kprj(ei,vj,p4d,nv=5,nvo=None):
    '''
    builds matrix representing non-separable operator. Given an input
    projected operator array p4d of shape [Nl,Nl,Nz,Nz], distributes
    projections to the variable locations indicated by ei,vj, within sub-
    matrices associated to each li,nj pair of projected indices

    Inputs
        ei      first variable index (i.e., eith equation)
        vj      second variable index (i.e., vjth variable)
        p4d     projection of spectral operators (shape [Nl,Nl,Nz,Nz])
        nv      number of eqns/variables (0<=ei,vj,<nv)
    Outputs
        mat of shape [Nl*nv*Nz,Nl*nv*Nz] (Kronecker ordering from Nl->nv->Nz)
    '''
    tmp = vmap(
        vmap(krij,(None,None,0,None,None)),
        (None,None,1,None,None),
    )(ei,vj,p4d,nv,nvo)
    return jnp.vstack(jnp.dstack(tmp))

def kdlt(ei,vj,arr,li,nj,cl,nv=5):
    '''
    builds matrix representing separated operator, by applying arr in
    equation/variable position (ei,vj), multipled by a Kronecker delta in
    (li,nj), as well as li-indexed constants

    Inputs
        ei      first variable index (i.e., eith equation)
        vj      second variable index (i.e., vjth variable)
        arr     array multiplied by kr
        li      first projection index
        nj      second projection index
        cl      l-dependent constants
        nv      number of eqns/variables (0<=ei,vj,<nv)
    Outputs
        mat of shape [Nl*nv*Nz,Nl*nv*Nz] (Kronecker ordering from Nl->nv->Nz)

    '''
    tmp = vmap(vmap(_krln,(0,None,0,None)),(None,0,None,None))(
        li,nj,cl,krij(ei,vj,arr,nv),
    )
    return jnp.vstack(jnp.dstack(tmp))

def ikblk(i,j,f,k=0,nv=2):
    return ikrij(i,j,block_diags(f,shift=k),nvar=nv)

def _krln(l,n,c,arr):
    '''
    Kronecker delta wrt l,n, multiplied by c*arr
    '''
    return select(l==n,c*arr,jnp.zeros_like(arr))

def krij(i,j,arr,nvar=5,nvar_out=None):
    '''
    Kronecker product for solution variable placement
    '''
    if nvar_out is None: nvar_out = nvar
    return jnp.kron(jnp.zeros((nvar_out,nvar)).at[i,j].set(1.),arr)

def ikrij(i,j,arr,nvar=5,nvar_out=None):
    if nvar_out is None: nvar_out = nvar
    return jnp.kron(arr,jnp.zeros((nvar_out,nvar)).at[i,j].set(1.))

############################################################################
# products of projections with solutions (implicitly rep by spectral ops)
############################################################################

def mpncc(p3d,dm,tol=0):
    '''
    multiplies projection of an NCC by pseudospectral operator matrix, 
    after filtering out projected terms <tol

    Inputs:
        p3d     projected NCC array (shape [Nl,Nl,Nz])
        dm      spectral matrix (shape [NN,Nz])
        tol     tolerance below which NCCs are zeroed (**before** mult.)
    Ouputs:
        operator array of shape [Nl,Nl,NN,NN]
    '''
    tmp = select(abs(p3d)>tol,p3d,jnp.zeros_like(p3d))
    return tmp[...,None]*dm[None,None,:,:]

def dpncc(p3d,dm,zm,tol=0):
    '''
    returns matrices representing differentiation of product of a projected
    NCC with a pseudospectral operator applied to solution (e.g., 
    d1 @ (proj(cA2) * sol) )

    Inputs:
        p3d     projected NCC array (shape [Nl,Nl,Nz])
        dm      spectral matrix (shape [Nz,Nz])
        tol     tolerance below which NCCs are zeroed before interior mult.
    Outputs:
        operator array of shape [Nl,Nl,NN,NN]
    '''
    tmp = select(abs(p3d)>tol,p3d,jnp.zeros_like(p3d))
    return vmap(vmap(_dnce,(0,None,None)),(0,None,None))(tmp,dm,zm)

def _dnce(ff,dm,zm):
    '''
    applies spectral matrix to Chebyshev product matrix from single
    NCC projection

    Inputs:
        ff      single projection of an NCC (shape [Nz])
        dm      spectral matrix (shape [Nz,Nz])
    Outputs
        operator of shape [Nz,Nz] representing derivative of product
        of NCC with solution (vis-a-vis product of NCC w/derivative)
    '''
    return dm @ zm.g2M(ff)

############################################################################
# projections involving harmonics (y) and their theta (t) and phi (p) derivs
############################################################################

def pyy(ff,ll,nn,lm):
    '''
    Computes projection <Y_lm,f * Y_nm> for f=f(zeta,theta)
    '''
    return _pncc(ff,lm.d0[:,ll],lm.d0[:,nn],lm.mw)

def pyt(ff,ll,nn,lm):
    '''
    Computes projection <Y_lm,f * d_th Y_nm> for f=f(zeta,theta)
    '''
    return _pncc(ff,lm.d0[:,ll],lm.d1[:,nn],-lm.mw*lm.ss)

def pty(ff,ll,nn,lm):
    '''
    Computes projection <d_th Y_lm,f * Y_nm> for f=f(zeta,theta)
    '''
    # return _pncc(ff,lm.d1[:,ll],lm.d0[:,nn],-lm.mw*lm.ss)
    return jnp.swapaxes(pyt(ff,nn,ll,lm),0,1)

def pyp(ff,ll,nn,lm):
    '''
    Computes projection <Y_lm,f * D_phi Y_nm> for f=f(zeta,theta)
    '''
    return _pncc(ff,lm.d0[:,ll],lm.d0[:,nn],lm.mw*(-lm.mm/lm.ss))

def ppy(ff,ll,nn,lm):
    '''
    Computes projection i*<D_phi Y_lm,f * Y_nm> for f=f(zeta,theta)
    '''
    # return _pncc(ff,lm.d0[:,ll],lm.d0[:,nn],lm.mw*lm.mm/lm.ss)
    return -pyp(ff,ll,nn,lm)

def ptp(ff,ll,nn,lm):
    '''
    Computes projection <d_th Y_lm,f * D_phi Y_nm>
    '''
    return _pncc(ff,lm.d1[:,ll],lm.d0[:,nn],lm.mw*lm.mm)

def ppt(ff,ll,nn,lm):
    '''
    Computes projection i*<D_phi Y_lm,f * d_th Y_nm>
    '''
    # return _pncc(ff,lm.d0[:,ll],lm.d1[:,nn],-lm.mw*lm.mm)
    return -jnp.swapaxes(ptp(ff,nn,ll,lm),0,1)

def ptt(ff,ll,nn,lm):
    '''
    Computes projection <d_th Y_lm,f * d_th Y_nm>
    '''
    return _pncc(ff,lm.d1[:,ll],lm.d1[:,nn],lm.mw*lm.ss**2)

def ppp(ff,ll,nn,lm):
    '''
    Computes projection <D_phi Y_lm,f * D_phi Y_nm>
    '''
    return _pncc(ff,lm.d0[:,ll],lm.d0[:,nn],lm.mw*(lm.mm**2/lm.ss**2))

def plh(ff,ll,nn,lm):
    '''
    Computes projection <d_th Y_lm,f * d_theta Y_nm> 
                      + <D_phi Y_lm,f * D_phi Y_nm>
    '''
    return ptt(ff,ll,nn,lm) + ppp(ff,ll,nn,lm)

def pxx(ff,ll,nn,lm):
    '''
    Computes projection <D_phi Y_lm,f * d_th Y_nm>
                      - <d_th Y_lm,f * D_phi Y_nm>
    '''
    return ppt(ff,ll,nn,lm) - ptp(ff,ll,nn,lm)

def _pncc(ff,b1,b2,ww):
    '''
    Projects NCCs onto products of latitudinal basis functions.

    Inputs:
        ff      2D (theta,zeta) function to be projected (shape [Nt,Nz])
        b1      first latitudinal basis function (shape [Nt,Nl])
        b2      second latitudinal basis function set (shape [Nt,Nl])
        ww      latitudinal quadrature weights (shape [Nt]), possibly 
                including multiplication by latitudinally variable (but not
                ell-dependent) weighting function
    Outputs:
        projected array of shape [Nl,Nl,NN]
    '''
    return jnp.einsum('j,jg,jh,ji',ww,b1,b2,ff) * 2 * jnp.pi
