# Module: tides
# Purpose: project tidal potential onto harmonics, and compute driven waves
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
from jax import vmap,lax,Array
from typing import Union
from .solver import wave_vdsolve
from .coordinates import sphMap
from .equilibria import axiEqm
from .lmeshes import lmesh
from .zmeshes import zmesh

# @jit(static_argnames=('method',))
def compute_tides(
    sgs: Union[Array,jnp.float64,float],
    zm: zmesh,
    xm: zmesh,
    imap: Union[sphMap,None],
    xmap: sphMap,
    eqm: axiEqm,
    lm: lmesh,
    jj: Array,
    jt: Array,
    jtide: Array,
    Om: Union[jnp.float64,None],
    gm: Union[jnp.float64,None]=None,
    mus: Union[jnp.float64,Array,None]=None,
    mub: Union[jnp.float64,Array,None]=None,
    Ag=None,Bg=None,Cg=None,Lg=None,Ug=None,Xg=None,
    fp: Union[Array,None]=None,
    method='scan',
) -> (Array,Array,Array):

    if fp is None: fp = proj_ftide(imap,lm,jj,jtide)

    sgs,cfg,cfx = wave_vdsolve(
        sgs,fp,zm,xm,imap,xmap,eqm,lm,jj,jt,
        Om,gm,mus,mub,Ag,Bg,Cg,Lg,Ug,Xg,method,
    )
    cfg = cfg.reshape(sgs.size,zm.Ns,len(jj),5,zm.Nz)

    return sgs,cfg,cfx

def proj_ftide(imap,lm,jj,jtide):
    ft = vmap(_loc_proj_ftide,(0,None,None,None))(imap,lm,jj,jtide)
    return lax.pad(
        operand=ft,
        padding_value=lax.dtype(ft).type(0),
        padding_config=((0,0,0),(0,0,0),(0,3,0),(0,0,0)),
    )

def _loc_proj_ftide(imap,lm,jj,jtide):

    lt = lm.ll[jtide]

    lr1= lt[None,:,None] * imap.rr[:,None,:]**(lt[None,:,None] - 1.)
    lrz= lr1*imap.rrz[:,None,:]
    lrt= lr1*imap.rrt[:,None,:]
    rrl= imap.rr[:,None,:]**lt[None,:,None]

    return jnp.swapaxes(
        jnp.array([
            pyy_t(lrz,jj,jtide,lm),
            pty_t(lrt,jj,jtide,lm) + plh_t(rrl,jj,jtide,lm),
        ]),0,1,
    )

def pyy_t(ff,ll,nn,lm):
    return _projt(ff,lm.d0[:,ll],lm.d0[:,nn],lm.mw)

def pty_t(ff,ll,nn,lm):
    return _projt(ff,lm.d1[:,ll],lm.d0[:,nn],-lm.mw*lm.ss)

def ptt_t(ff,ll,nn,lm):
    return _projt(ff,lm.d1[:,ll],lm.d1[:,nn],lm.mw*lm.ss**2)

def ppp_t(ff,ll,nn,lm):
    return _projt(ff,lm.d0[:,ll],lm.d0[:,nn],lm.mw*(lm.mm**2/lm.ss**2))

def plh_t(ff,ll,nn,lm):
    return ptt_t(ff,ll,nn,lm) + ppp_t(ff,ll,nn,lm)

def _projt(fl,b1,b2,ww):
    return jnp.einsum('j,jg,jh,jhi',ww,b1,b2,fl) * 2 * jnp.pi
