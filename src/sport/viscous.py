# Module: viscous
# Purpose: viscous stress and force operators and projection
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
from jax.lax import scan,select
from jax.tree_util import tree_map
from sport.operators import *
from sport.interpolation import linterp

############################################################################
##################################################### viscous force operator
############################################################################

def proj_fvs(zm,imap,eqm,lm,jj,jt,mus):

    gg = metric_op(imap)
    gi = imetric_op(imap)
    dg = dmetric_op(imap)
    d0 = d0_op(zm,imap,lm,jj,jt)
    d1 = d1_op(zm,imap,lm,jj,jt,d0)
    jsi= strain_op_synthesis(gg,gi,dg,d0,d1,None)
    jis= jnp.einsum('ik...,jk...->ji...',gi,jsi)

    # NCCs: IBP gets rid of theta derivatives of mu_s (but not rho!)
    nus = nu_from_mu(zm,eqm,mus)
    nusm = nus[None,:,None,:,None]

    dlJ_dz,dlJ_dt,_ = grad_ln_J(imap)
    dmurh_dz = dmurh(zm,eqm,mus)
    Jmz = jnp.where(eqm.rho==0,0,nus*dlJ_dz + dmurh_dz)
    Jrt = jnp.where(eqm.rho==0,0,nus*(dlJ_dt + eqm.drt))

    # strain-rate operator is directly differentiated in zeta and phi dirs
    dzsi_dz= jnp.einsum('ij,...jk->...ik',zm.d1,jsi[0])
    dpsi_dp= 1.j * lm.mm * jsi[2]

    jks_dgjk = jnp.einsum('jk...,ijk...->i...',jis,dg)
    zsi_Jmz = jsi[0]*Jmz[None,None,:,None,:,None]
    tsi_Jrt = jsi[1]*Jrt[None,None,:,None,:,None]

    # projection incorporates second theta derivatives implicitly (direct
    # second derivatives eliminated through integration by parts):
    YY,dY,dYt,DY,DYt = wave_lbasis_evals(lm,jj,jt)
    Yt = lm.d0[:,jt]
    ww = lm.mw*2*jnp.pi
    cth= (lm.mu/lm.ss)[None,:,None,None,None]
    lp1= lm.ll[jj]*(lm.ll[jj] + 1)
    lt1= lm.ll[jt]*(lm.ll[jt] + 1)

    # quasi-radial projections:
    proj_fz = jnp.einsum('j,ji,aj...->ai...',ww,YY,
        nusm*(dzsi_dz[0] + dpsi_dp[0] - 0.5*jks_dgjk[0] - cth*jsi[1,0]) \
        + zsi_Jmz[0] + tsi_Jrt[0]
    ) \
    - jnp.einsum('j,ji,aj...->ai...',ww,dY,nusm*jsi[1,0])

    # spheroidal projections:
    proj_fts = jnp.einsum('j,ji,aj...->ai...',ww,dY,
        nusm*(dzsi_dz[1] + dpsi_dp[1] - 0.5*jks_dgjk[1]) \
        + zsi_Jmz[1] + tsi_Jrt[1]
    ) \
    + jnp.einsum('j,ji,aj...->ai...',ww,YY*lp1[None,:],nusm*jsi[1,1]) \
    - jnp.einsum('j,ji,aj...->ai...',ww*lm.mm**2/lm.ss**2,YY,nusm*jsi[1,1])

    proj_fps = jnp.einsum('j,ji,aj...->ai...',ww/lm.ss,1.j*DY,
        nusm*(dzsi_dz[2] + dpsi_dp[2] + cth*jsi[1,2]) \
        + zsi_Jmz[2] + tsi_Jrt[2]
    ) \
    + jnp.einsum('j,ji,aj...->ai...',ww*1.j*lm.mm/lm.ss**2,dY,nusm*jsi[1,2])

    # toroidal projections
    proj_ftt = jnp.einsum('j,ji,aj...->ai...',ww,1.j*DYt,
        nusm*(dzsi_dz[1] + dpsi_dp[1] - 0.5*jks_dgjk[1]) \
        + zsi_Jmz[1] + tsi_Jrt[1]
    ) \
    + jnp.einsum('j,ji,aj...->ai...',ww*1.j*lm.mm/lm.ss,dYt,nusm*jsi[1,1])

    proj_fpt = jnp.einsum('j,ji,aj...->ai...',ww/lm.ss,dYt,
        nusm*(dzsi_dz[2] + dpsi_dp[2] + cth*jsi[1,2]) \
        + zsi_Jmz[2] + tsi_Jrt[2]
    ) \
    + jnp.einsum('j,ji,aj...->ai...',ww/lm.ss,Yt*lt1[None,:],nusm*jsi[1,2]) \
    - jnp.einsum('j,ji,aj...->ai...',ww*lm.mm**2/lm.ss**3,Yt,nusm*jsi[1,2])

    proj_fvs = jnp.array([
        -1.j*proj_fz,
        -1.j*(proj_fts + proj_fps),
              proj_ftt - proj_fpt,
    ])

    # boundary condition operator projections (TODO: project only the needed
    # rows...)
    musm = mus[None,:,None,:,None]
    proj_zzS = jnp.einsum('j,ji,aj...->ai...',ww,YY,musm*jis[0,0])
    proj_spS = jnp.einsum('j,ji,aj...->ai...',ww,dY,musm*jis[0,1]) \
          +1.j*jnp.einsum('j,ji,aj...->ai...',ww*lm.ss,DY,musm*jis[0,2])
    proj_trS =-jnp.einsum('j,ji,aj...->ai...',ww,DYt,musm*jis[0,1]) \
          -1.j*jnp.einsum('j,ji,aj...->ai...',ww*lm.ss,dYt,musm*jis[0,2])

    return proj_fvs, proj_zzS, proj_spS, proj_trS

def nu_from_mu(zm,eqm,mu):
    '''
    given an input dynamic viscosity mu, computes nu=mu/rho. Packaged into a
    separate function to allow for modified handling of rho=0 singularities
    (which should be overwritten with boundary/interface conditions)
    '''
    return jnp.where(eqm.rho==0,0,mu/eqm.rho)

def dmurh(zm,eqm,mu):
    dmu = jnp.einsum('ij,...j->...i',zm.d1,zm.g2c(mu,axis=-1))
    dmu = jnp.where(jnp.abs(dmu)<1e-11,0,dmu)
    dmurh = jnp.where(eqm.rho==0,0,dmu/eqm.rho)
    return dmurh

def proj_jiS(zm,imap,eqm,lm,jj,jt,mus):
    '''
    builds and pre-projects operators for transforming displacement spectral
    coefficients to (projected) shear stress components
    '''
    gg = metric_op(imap)
    gi = imetric_op(imap)
    dg = dmetric_op(imap)
    d0 = d0_op(zm,imap,lm,jj,jt)
    d1 = d1_op(zm,imap,lm,jj,jt,d0)
    jsi= strain_op_synthesis(gg,gi,dg,d0,d1,None)
    jis= jnp.einsum('ik...,jkm...->jim...',gi,jsi)

    YY,dY,dYt,iDY,iDYt = wave_lbasis_evals(lm,jj,jt)
    Yt = lm.d0[:,jt]
    ww = lm.mw*2*jnp.pi

    proj_mzzS = jnp.einsum('j,ji,aj...->ai...',ww,YY,jis[0,0])
    proj_mspS = jnp.einsum('j,ji,aj...->ai...',ww,dY,jis[0,1]) \
               +jnp.einsum('j,ji,aj...->ai...',ww*lm.ss,1.j*iDY,jis[0,2])
    proj_mtrS =-jnp.einsum('j,ji,aj...->ai...',ww,iDYt,jis[0,1]) \
               -1.j*jnp.einsum('j,ji,aj...->ai...',ww*lm.ss,dYt,jis[0,2])
    return proj_zzS, proj_spS, proj_trS

############################################################################
######################################## spectral coeffs -> grid-point evals
############################################################################

def glob_total_stress(om,cf,zm,imap,eqm,lm,jj,jt,mus,muc):
    # not for the faint of VRAM
    iax = (None,0,0,0,0,None,None,None,0,0)
    return vmap(_total_stress,in_axes=iax)(om,cf,zm,imap,eqm,lm,jj,jt,mus,muc)

def glob_total_stress_scan(om,cf,zm,imap,eqm,lm,jj,jt,mus,muc):
    def body(c,i):
        return None,loc_total_stress(i,om,cf,zm,imap,eqm,lm,jj,jt,mus,muc)
    _,jiT = scan(body,init=None,xs=jnp.arange(zm.Ns))
    return jnp.moveaxis(jiT,0,2)

def glob_strain_scan(cf,zm,imap,lm,jj,jt):
    def body(c,i):
        return None,loc_strain_con(i,cf,zm,imap,lm,jj,jt)
    _,jiS = scan(body,init=None,xs=jnp.arange(zm.Ns))
    return jnp.moveaxis(jiS,0,2)

#################################

def loc_proj_total_stress(i,om,cf,zm,imap,eqm,lm,jj,jt,mus,muc):
    cf_i,mv_i,mc_i = cf[i], mus[i], muc[i]
    zm_i = tree_map(lambda x: x[i],zm)
    map_i= tree_map(lambda x: x[i],imap)
    eqm_i= tree_map(lambda x: x[i],eqm)
    return _proj_total_stress(om,cf_i,zm_i,map_i,eqm_i,lm,jj,jt,mv_i,mc_i)

def loc_total_stress(i,om,cf,zm,imap,eqm,lm,jj,jt,mus,muc):
    cf_i,mv_i,mc_i = cf[i], mus[i], muc[i]
    zm_i = tree_map(lambda x: x[i],zm)
    map_i= tree_map(lambda x: x[i],imap)
    eqm_i= tree_map(lambda x: x[i],eqm)
    return _total_stress(om,cf_i,zm_i,map_i,eqm_i,lm,jj,jt,mv_i,mc_i)

def loc_strain_con(i,cf,zm,imap,lm,jj,jt):
    cf_i = cf[i].reshape(len(jj),5,zm.Nz)[:,:3]
    zm_i = tree_map(lambda x: x[i],zm)
    map_i= tree_map(lambda x: x[i],imap)
    return _strain_con(cf_i,zm_i,map_i,lm,jj,jt)

#################################

def _proj_total_stress(om,cf,zm,imap,eqm,lm,jj,jt,mus,muc):

    # input mapping imap==None triggers spherically symmetric formulae
    if imap is None:
        cf = cf.reshape(len(jj),5,zm.Nz)
        aa,bb,cc = cf[:,0],cf[:,1],cf[:,2]
        rinv= jnp.where(zm.zz==0,0,1./zm.zz)[None,:]
        lp1 = lm.ll[jj]*(lm.ll[jj]+1)
        lt1 = lm.ll[jt]*(lm.ll[jt]+1)

        proj_zzT = (eqm.Gm1*eqm.pp - 1.j*om*muc)[lm.Nm][None,:] * zm.c2g(cf[:,3]) \
            - 2.j*om*mus[lm.Nm][None,:]*jnp.einsum('ij,aj->ai',zm.d1,aa)
        proj_spT =-1.j*om*mus[lm.Nm][None,:]*lp1[:,None] * (
            zm.c2g(aa)*rinv**2 \
            + jnp.einsum('ij,aj->ai',zm.d1,bb)*rinv \
            - zm.c2g(bb)*rinv**2
        )
        proj_trT =-1.j*om*mus[lm.Nm][None,:]*lt1[:,None] * (
            jnp.einsum('ij,aj->ai',zm.d1,cc)*rinv \
            - zm.c2g(cc)*rinv**2
        )

    else:
        jiT = _total_stress(om,cf,zm,imap,eqm,lm,jj,jt,mus,muc)

        YY,dY,dYt,iDY,iDYt = wave_lbasis_evals(lm,jj,jt)
        Yt = lm.d0[:,jt]
        ww = lm.mw*2*jnp.pi

        proj_zzT = jnp.einsum('j,ji,j...->i...',ww,YY,jiT[0,0])
        proj_spT = jnp.einsum('j,ji,j...->i...',ww,dY,jiT[0,1]) \
              +1.j*jnp.einsum('j,ji,j...->i...',ww*lm.ss,iDY,jiT[0,2])
        proj_trT =-jnp.einsum('j,ji,j...->i...',ww,iDYt,jiT[0,1]) \
              -1.j*jnp.einsum('j,ji,j...->i...',ww*lm.ss,dYt,jiT[0,2])

    return proj_zzT,proj_spT,proj_trT

def _total_stress(om,cf,zm,imap,eqm,lm,jj,jt,mus,muc):
    cf = cf.reshape(len(jj),5,zm.Nz)
    DD = lm.d0[:,jj] @ zm.c2g(cf[:,3])
    jis= _strain_con(cf[:,:3],zm,imap,lm,jj,jt)
    jig= metric_inverse(imap)
    return (eqm.Gm1*eqm.pp*DD)[None,None,...]*jig \
           - 1.j * om * mus[None,None,...]*jis \
           - 1.j * om * (muc*DD)[None,None,...]*jig

def _strain_mixed(abc,zm,imap,lm,jj,jt):
    jsi_mats = vmap(op_to_mat)(mixed_strain_op(zm,imap,lm,jj,jt))
    jsi_grid = vmap(jnp.dot,in_axes=(0,None))(jsi_mats,abc.flatten())
    return jnp.swapaxes(jsi_grid.reshape(3,imap.Nt,3,imap.Nz),1,2)

def _strain_paired(abc,zm,imap,lm,jj,jt):
    jsi = _strain_mixed(abc,zm,imap,lm,jj,jt)
    jis = jnp.einsum('ik...,jk...->ji...',metric_inverse(imap),jsi)
    sji = jnp.einsum('jk...,ki...->ji...',metric(imap),jsi)
    return sji,jis

def _strain_con(abc,zm,imap,lm,jj,jt):
    jsi = _strain_mixed(abc,zm,imap,lm,jj,jt)
    return jnp.einsum('ik...,jk...->ji...',metric_inverse(imap),jsi)

def _strain_cov(abc,zm,imap,lm,jj,jt):
    jsi = _strain_mixed(abc,zm,imap,lm,jj,jt)
    return jnp.einsum('jk...,ki...->ji...',metric(imap),jsi)

