# Module: lmeshes
# Purpose: build lmesh pytrees (latitudinal pseudospectral grids)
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
from jax import jit,lax
from jax.tree_util import register_pytree_node_class
from .legendre import legrid,Pnm,dPnm,d2Pnm
from .array_utils import mdot

__all__ = ['lmesh','build_lmesh']

@register_pytree_node_class
class lmesh:

    def __init__(self,ll,mu,ss,mw,d0,di,die,dio,d1,d2,mm,mg,Nm,Nt):

        self.ll = ll    # degrees of polynomials
        self.mm = mm    # m-value assoc. with basis evals
        self.mg = mg    # m-value assoc. with grid pts
        self.mu = mu    # mu = cos(theta) grid
        self.ss = ss    # sin(theta) grid
        self.mw = mw    # quadrature grids
        self.d0 = d0    # zero'th order deriv
        self.di = di    # grid-pts -> coeff inversion matrix
        self.die= die   # even-parity inversion matrix
        self.dio= dio   # odd-parity inversion matrix
        self.d1 = d1    # 1st order deriv
        self.d2 = d2    # 2nd order deriv

        self.Nm = int(Nm) # index of equatorial grid-pt
        self.Nt = int(Nt) # num. degrees (and latitudinal grid pts)

    def tree_flatten(self):
        children = (
            self.ll,self.mu, self.ss,self.mw,
            self.d0,self.di,self.die,self.dio,
            self.d1,self.d2,self.mm,self.mg,
        )
        aux_data = {'Nm':self.Nm,'Nt':self.Nt}
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls,aux_data,children):
        return cls(*children, **aux_data)

    def c2g(self,cf,axis=-1):
        return mdot(self.d0,cf,axis=axis)

    def g2c(self,ff,axis=-1):
        return mdot(self.di,ff,axis=axis)

    def transfun(self,ff,mu,axis=-1):
        '''
        Transfers function evaluated on mu grid along specified axis
        to another specified mu grid
        '''
        ffl = self.g2c(ff,axis=axis)
        return mdot(Pnm(mu,self.ll,self.mm).T,ffl,axis=axis)

# @jit(static_argnames=('Nm',))
def build_lmesh(Nm,mm,mg):
    Nt = 2*Nm + 1
    mu,mw = legrid(Nt,abs(mg))
    ss = jnp.sqrt(1. - mu**2)
    ll = jnp.arange(Nt) + abs(mm)
    d0 = Pnm(mu,ll,abs(mm)).T
    di = jnp.linalg.inv(d0)
    die= jnp.linalg.inv(d0[Nm:,::2])
    dio= jnp.linalg.inv(d0[Nm+1:,1:][:,::2])
    d1 = dPnm(mu,ll,abs(mm)).T
    d2 = d2Pnm(mu,ll,abs(mm)).T
    return lmesh(ll,mu,ss,mw,d0,di,die,dio,d1,d2,mm,mg,Nm,2*Nm+1)

def ell_indices(mm,lmin,lmax,par):
    '''
    generates indices to pass to an lmesh for a spherical harmonic expansion.
    Automatically corrects lmin<|mm|, or (mm,lmin,lmax) that are inconsistent
    with provided parity

    Args:
        mm      azimuthal wavenumber
        lmin    minimum harmonic degree (static)
        lmax    maximum harmonic degree (static)
        par     equatorial parity (static; 0 = no parity, 1/-1 = even/odd)
    Returns:
        jj      indices for spheroidal harmonics in corresponding lmesh
        jt      indices for toroidal harmonics in corresponding lmesh
    '''
    lmin, lmax = (int(v) for v in ell_effective(mm, lmin, lmax, par))
    step = 1 if par==0 else 2
    jj = jnp.arange(lmin,lmax+1,step) - abs(mm)
    return jj,jj + toroidal_shift(mm,lmin,par)

def ell_effective(mm,lmin,lmax,par,xp=np):
    am   = xp.abs(mm)
    lmin = xp.maximum(lmin, am)
    bad  = ((par==-1) & ((lmin-am)%2==0)) | ((par==1) & ((lmin-am)%2!=0))
    lmin = xp.where(bad, xp.where(lmin<=am, lmin+1, lmin-1), lmin)
    lmax = xp.where((par!=0) & ((lmax-lmin)%2!=0), lmax+1, lmax)
    return lmin, lmax

def toroidal_shift(mm,lmin,par):
    # uses lax.select because this needs to be called inside jit sometimes
    return lax.select(
        par==0,0,
        lax.select(
            lmin-1<=0,1,
            lax.select(lmin - abs(mm)>0,-1,1),
        )
    )

def wave_lbasis(Nm,mm,lmin,lmax,par):
    '''
    constructs an lmesh pytree for a solution with azimuthal wavenumber
    mm, as well as corresponding harmonic degree indices.

    Args:
        mm      azimuthal wavenumber
        lmin    starting harmonic degree (>=|mm|)
        lmax    ending harmonic degree
        par     equatorial parity of the solution
    Returns:
        lmm     lmesh comprising pseudospectral grids, weights, and mats
        jj      array of indices for spheroidal harmonics in lmesh
        jt      array of indices for toroidal harmonics in lmesh
    '''
    lmm = jit(build_lmesh,static_argnames=('Nm',))(Nm,mm,0)
    jj,jt = ell_indices(mm,lmin,lmax,par)
    return lmm,jj,jt

def wave_lbasis_evals(lm,jj,jt):
    '''
    computes grid-point evals of spheroidal and toroidal basis functions
    from an lmesh and spheroidal/toroidal indices. Indices in jj and jt that
    are out of bounds for the lmesh ar filled with zeros, rather than
    clipped, to maintain consistent array shapes
    '''
    YY = lm.d0.at[:,jj].get(mode='fill',fill_value=0)

    # \partial_theta=-sinth * \partial_mu
    dY =-lm.d1.at[:,jj].get(mode='fill',fill_value=0)*lm.ss[:,None]
    dYt=-lm.d1.at[:,jt].get(mode='fill',fill_value=0)*lm.ss[:,None]

    # i*D_\phi Y_lm = i^2*m * Y_lm/sinth
    DY =-YY*lm.mm / lm.ss[:,None]
    DYt=-lm.d0.at[:,jt].get(mode='fill',fill_value=0)*lm.mm / lm.ss[:,None]
    return YY,dY,dYt,DY,DYt


