# Module: surfaces
# Purpose: extract isenthalpic surfaces (to use as internal interfaces)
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
from functools import partial
from .interpolation import latiterp
from .aaa import build_batch_aaa,aaa_eval
from .legendre import Pnm

# @jit(static_argnames=('itmax',))
def extract_surfaces(
    rm: 'zmesh',
    lm: 'lmesh',
    ff: 'jnp.ndarray',
    fc: 'jnp.ndarray | None'=None,
    itype: 'int'=0,
    rtol: 'jnp.float64'=1e-6,
    ctol: 'jnp.float64'=0,
    itmax: 'int'=60,
):
    '''
    Given a field (of shape [Ns,Nt,Nz]) evaluated on a zmesh and lmesh
    interpretted as spherical radius and colatitude, extracts isocontours 
    of ff evaluated at the Ns+1 equatorial interfaces.

    Inputs:
        rm      zmesh object with Ns domains comprising Nz Chebyshev pts
        lm      lmesh object with Nt latitudinal pts
        ff      shape [Ns,Nt,Nr] array of var from which to extract contours
        itype   index for interpolation type (0=linear, 1=finite diff, 2=AAA)
        rtol    relative tolerance (~resulting accuracy) for AAA approx
        ctol    tolerance for pole cleaning (excluded by default)
        itmax   maximum number of iterations for aaaProximator
    Output:
        rs      array of shape [Ns+1,Nm] of surface radii in the half plane
    ''' 
    if fc is None: fc = ff[:,lm.Nm,-1]

    rs = latiterp(
        rsrc=ff[:,lm.Nm:,1:],
        fsrc=rm.zz[:ff.shape[0],1:],
        rdst=fc,
        in_axes=(1,None,None),out_axes=0,
        itype=itype,rtol=rtol,ctol=ctol,itmax=itmax,
    ).T
    rs = rs.at[-1,0].set(rm.zz[ff.shape[0]-1,-1]) # needed for itype==0

    # under the assumption that the input grid is spherical, innermost
    # surface should be as well:
    rs = rs.at[0,:].set(rm.zz[0,0])
    # rs = jnp.pad(rs,pad_width=((1,0),(0,0)),constant_values=rm.zz[0,0])

    SS,Rp = diff_surf(lm,rs,stol=select(itype==2,1e-7,1e-5))

    Sx,Rpx = relax_ext_surf(lm,SS,rmax=2./Rp[-1])
    return SS,Sx,Rp,Rpx

def diff_surf(lm,rs,stol=1e-5):

    scf = lm.die @ rs.T

    jcut= jnp.amax(jnp.sum(jnp.where(abs(scf)<stol,0,1),axis=0))
    scf = scf * jnp.where(jnp.arange(lm.Nm+1)<jcut,1,0)[:,None]

    polar_Plms = Pnm(jnp.array([1.]),jnp.arange(0,lm.Nt,2),0)
    Rps = polar_Plms[:,0] @ scf

    # TODO: replace with finite differences for robustness?
    SS = jnp.array([
        (lm.d0[lm.Nm:,::2] @ scf).T,
        (lm.d1[lm.Nm:,::2] @ scf).T,
        (lm.d2[lm.Nm:,::2] @ scf).T,
    ])
    SS = jnp.r_[SS[:,:,1:][:,:,::-1].T,SS.T].T
    SS = SS.at[1,:,:lm.Nm].mul(-1.)

    # d/dmu -> d/dtheta
    SS = SS.at[2].set((lm.ss**2)[None,:] * SS[2] - lm.mu[None,:]*SS[1])
    SS = SS.at[1].set(-lm.ss[None,:] * SS[1])

    # output has subdomains on the zeroth axis
    SS = jnp.swapaxes(SS,0,1)

    # enforce input equatorial radii
    SS = SS.at[:,0,lm.Nm].set(rs[:,0])
    return SS,Rps

def relax_ext_surf(lm,SS,rmax=2.,stol=1e-7):
    rsx = jnp.zeros((4,lm.Nm+1)).at[0].set(SS[-1,0,lm.Nm:])
    rsx = rsx.at[-1,:].add(rmax)
    rsx = rsx.at[1].set(rsx[0]*0.7 + rsx[-1]*0.3)
    rsx = rsx.at[2].set(rsx[0]*0.3 + rsx[-1]*0.7)
    Sx,Rpx = diff_surf(lm,rsx,stol=stol)
    return Sx.at[0].set(SS[-1]),Rpx

