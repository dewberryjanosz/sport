# Module: operators
# Purpose: pre-projectable operators (for matrix building or direct application)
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
from jax.lax import scan
from jax.tree_util import tree_map
from sport.coordinates import metric,metric_inverse,metric_deriv,grad_ln_J
from sport.projection import kprj
from sport.lmeshes import wave_lbasis_evals

def op_to_mat(op,nv=None,nvo=None):
    '''
    Maps operator (shape [Neq,Nvar,Nt or Nl,Nl,Nz,Nz]) to a kronecker
    product matrix of shape [(Nt or Nl)*Neq*Nz, Nl*Nvar*Nz]
    '''
    ni,nj,Nt,Nl,Nz,Nz = op.shape
    if nv is None: nv = nj
    if nvo is None: nvo = ni

    def body(c,ij):
        i,j = ij
        return c + kprj(i,j,op[i,j],nv=nv,nvo=nvo),None

    ijs = jnp.array([(i,j) for i in range(ni) for j in range(nj)])

    imat= jnp.zeros((Nt*nvo*Nz,Nl*nv*Nz),dtype=op.dtype)
    return scan(body,init=imat,xs=ijs)[0]

############################################################################
######################################## metric tensor and inverse operators
############################################################################

def metric_op(imap):
    '''
    computes and reshapes metric tensor to have shape [3,3,Nt,1,Nz,None],
    and makes complex-valued
    '''
    gij = metric(imap)
    return jnp.expand_dims(jnp.expand_dims(gij,axis=-2),-1) + 0.j

def imetric_op(imap):
    '''
    computes and reshapes metric inverse to have shape [3,3,Nt,1,Nz,None],
    and makes complex-valued
    '''
    ijg = metric_inverse(imap)
    return jnp.expand_dims(jnp.expand_dims(ijg,axis=-2),-1) + 0.j

def dmetric_op(imap):
    '''
    computes and reshapes metric tensor derivatives to have shape
    [3,3,3,Nt,1,Nz,None], and makes complex-valued
    '''
    dlgij = metric_deriv(imap)
    return jnp.expand_dims(jnp.expand_dims(dlgij,axis=-2),-1) + 0.j

############################################################################
##################################### base identity and derivative operators
############################################################################

def d0_op(zm,imap,lm,jj,jt):
    '''
    returns local "identity" operator for spectral cf vec  [a_n, b_n, c_n]
    (shape [3,3,Nt,Nl,Nz,Nz])

    Example: for local imap,zm,abc=[a_n,b_n,c_n] (shape [Nl,3,Nz])

        d0  = d0_op(zm,imap,lm,jj,jt)
        d0_mat = op_to_mat(d0)
        xi_con = (d0_mat @ abc.flatten()).reshape(lm.Nt,3,zm.Nz)
        xi_sph = jnp.array([
            imap.rrz*xi_con[:,0] + imap.rrt*xi_con[:,1],
            imap.rr*xi_con[:,1],
            imap.rr*imap.Ss*xi_con[:,2],
        ])

    gives machine precision match to output of _displacement(wave,zm,imap).
    '''
    YY,dY,dYt,DY,DYt = wave_lbasis_evals(lm,jj,jt)

    rrz = jnp.expand_dims(imap.rrz,axis=1)

    irz = jnp.expand_dims(jnp.where(imap.rr==0,0,1./imap.rr/imap.rrz),axis=1)
    irzs = irz / jnp.expand_dims(imap.Ss,axis=1)

    d0z = YY[:,:,None] / rrz
    zer = jnp.zeros_like(d0z)

    d0 = jnp.array([
        [d0z,                     zer,                      zer],
        [zer,      dY[:,:,None] * irz,     -DYt[:,:,None] * irz],
        [zer,-1.j*DY[:,:,None] * irzs, 1.j*dYt[:,:,None] * irzs],
    ])
    return d0[...,None] * zm.d0[None,None,None,None,:,:]

def d1_op(zm,imap,lm,jj,jt,d0):
    '''
    returns array (shape[3,3,3,Nt,Nl,Nz,Nz]) of local 1st deriv operators
    (derivs arranged along axis 0) for spectral cf vec [a_n, b_n, c_n]^T

    Example: for local imap,zm,abc=[a_n,b_n,c_n] (shape [Nl,3,Nz])

        d0 = d0_op(zm,imap,lm,jj,jt)
        d1 = d1_op(zm,imap,lm,jj,jt,d0)
        xi_z = (op_to_mat(d1[0]) @ abc.flatten()).reshape(lm.Nt,3,zm.Nz)
        xi_t = (op_to_mat(d1[1]) @ abc.flatten()).reshape(lm.Nt,3,zm.Nz)
        xi_p = (op_to_mat(d1[2]) @ abc.flatten()).reshape(lm.Nt,3,zm.Nz)

    gives close agreement with

        xi = _displacement(wave,zm,imap)
        rinv = jnp.where(imap.rr==0,0,1./imap.rr)
        xi_con = jnp.array([
             xi[0]/imap.rrz - xi[1]*imap.rrt/imap.rrz*rinv,
             xi[1]*rinv,
             xi[2]*rinv/imap.Ss,
        ])

        xi_z_cpr = jnp.gradient(xi_con,zm.zz,axis=-1)# mdot(zm.d1,xi_con,axis=-1)
        xi_t_cpr = jnp.gradient(xi_con,jnp.arccos(lm.mu),axis=-2)
        xi_p_cpr = xi_con * 1.j* lm.mm
    '''
    YY,dY,dYt,DY,DYt = wave_lbasis_evals(lm,jj,jt)

    # use analytic formulae for theta derivs:
    ll,lt = lm.ll[jj], lm.ll[jt]
    d2Y= ((lm.mm**2/lm.ss**2)[:,None] - (ll*(ll + 1))[None,:])*YY \
        + lm.mu[:,None] * lm.d1[:,jj]
    d2t= ((lm.mm**2/lm.ss**2)[:,None] - (lt*(lt + 1))[None,:])*lm.d0[:,jt] \
        + lm.mu[:,None] * lm.d1[:,jt]

    # d/dtheta (i*D_\phi Y_lm)
    dDY= lm.mm*(lm.d1[:,jj] + (lm.mu/lm.ss**2)[:,None]*lm.d0[:,jj])
    dDt= lm.mm*(lm.d1[:,jt] + (lm.mu/lm.ss**2)[:,None]*lm.d0[:,jt])

    rrtz= jnp.expand_dims(imap.rrtz,axis=1)
    rrzz= jnp.expand_dims(imap.rrzz,axis=1)
    rrz = jnp.expand_dims(imap.rrz,axis=1)
    rr  = jnp.expand_dims(imap.rr,axis=1)
    irz = jnp.expand_dims(jnp.where(imap.rr==0,0,1./imap.rr/imap.rrz),axis=1)
    # r_theta/r!=0 where r==0, but that would leave nonzero factors in rows
    # that should be zeroed out for other terms
    rtir = jnp.expand_dims(jnp.where(imap.rr==0,0,imap.rrt/imap.rr),axis=1)
    cth  = jnp.expand_dims(imap.Mu/imap.Ss,axis=1)
    irzs = irz / jnp.expand_dims(imap.Ss,axis=1)

    # product and chain rule -> theta derivs of rr,rrz,ss
    at = dY[:,:,None] / rrz - YY[:,:,None] * rrtz / rrz / rrz
    btt= (d2Y[:,:,None] - dY[ :,:,None] * (rtir + rrtz/rrz)) * irz
    ctt=-(dDt[:,:,None] - DYt[:,:,None] * (rtir + rrtz/rrz)) * irz
    btp=-1.j*(dDY[:,:,None] - DY[ :,:,None] * (rtir + rrtz/rrz + cth)) * irzs
    ctp= 1.j*(d2t[:,:,None] - dYt[:,:,None] * (rtir + rrtz/rrz + cth)) * irzs

    # use analytic product rule expansions for d/dz(1/r/r_z) to avoid r=0
    # problems with factors of 1/r
    az = YY[:,:,None,None] * (
        (1./rrz)[:,:,:,None]*zm.d1[None,None,:,:] \
        - (rrzz/rrz**2)[:,:,:,None]*zm.d0[None,None,:,:] \
    )
    dfirz = irz[:,:,:,None] * (zm.d1[None,None,:,:] \
        - irz[:,:,:,None]*(rrz**2 + rr*rrzz)[:,:,:,None]*zm.d0[None,None,:,:] \
    )
    bzt= dY[:,:,None,None] * dfirz
    czt=-DYt[:,:,None,None] * dfirz
    bzp=-1.j*DY[:,:,None,None] * dfirz / imap.Ss[:,:,None,None]
    czp= 1.j*dYt[:,:,None,None] * dfirz / imap.Ss[:,:,None,None]

    zer= jnp.zeros_like(az)
    dz = jnp.array([
        [az,zer,zer],[zer,bzt,czt],[zer,bzp,czp],
    ])

    zer= jnp.zeros_like(at)
    dt = jnp.array([
        [at, zer,zer],[zer,btt,ctt],[zer,btp,ctp],
    ])[...,None] * zm.d0[None,None,None,None,:,:]

    dp = 1.j * lm.mm * d0
    return jnp.array([dz,dt,dp])

def div_op(imap,d0,d1):
    '''
    returns local divergence operator for spectral cf vec  [a_n, b_n, c_n]
    (shape [1,3,Nt,Nl,Nz,Nz])

    Example: for local imap,d0,d1,abc=[a_n,b_n,c_n] (shape [Nl,3,Nz])

        div= div_op(imap,d0,d1)
        DD = (op_to_mat(div) @ abc.flatten()).reshape(imap.Nt,imap.Nz)

    gives close agreement with output of _scalar_field(wave,DD_cf,zm)
    '''
    dlJ = grad_ln_J(imap)
    div = jnp.einsum('kkm...->m...',d1) \
        + jnp.einsum('km...,k...->m...',d0,dlJ[:,:,None,:,None])
    return jnp.expand_dims(div,axis=0)

############################################################################
#################################################### stress tensor operators
############################################################################

def mixed_strain_op(zm,imap,lm,jj,jt):
    '''
    builds operators for mapping displacement coeff vector [a_n,b_n,c_n] to
    mixed co/contravariant components of the strain-rate

        {s^j}_i = nab^j xi_i + nab_i xi^j

    Example: for local zm,imap,gg,gi,dg,d0,d1,abc corresponding to gridpt
    xi_con, xi_z,xi_t,xi_p (see examples from d0_op and d1_op)

        jsi = mixed_stress_op(zm,imap,lm,jj,jt)
        jsi_mats= vmap(op_to_mat)(jsi)
        zsi = (jsi_mats[0] @ abc.flatten()).reshape(imap.Nt,3,imap.Nz)

    gives array with zsi[:,0,:] matching closely to

        rr,rrt,rrz = imap.rr,imap.rrt,imap.rrz
        rrzz,rrtz,rrtt = imap.rrzz,imap.rrtz,imap.rrtt
        rtri2=-imap.gtz*imap.rrz
        rtri = rtri2*imap.rr
        Ss = imap.Ss
        zsz_cpr = (2. + rtri**2) * xi_z[:,0] \
                - rtri2*rrz*xi_t[:,0] \
                + (
                    2*rrzz/rrz \
                    + rtri**2*rrzz/rrz \
                    - rtri2*rrtz \
                )*xi_con[:,0] \
                + rrt/rrz*(1. + rtri**2) * xi_z[:,1] \
                - rtri**2*xi_t[:,1] \
                + (
                    2*rrz*rrtz/rrz**2 \
                    + rtri**2*rrtz/rrz \
                    - rtri2*rrtt \
                ) * xi_con[:,1]

    and zsi[:,2,:] matching to

        zsp_cpr = xi_p[:,0] \
                + rr**2*imap.Ss**2*(imap.gzz*xi_z[:,2] + imap.gtz*xi_t[:,2])

    In the spherical limit, jsi can be compared against

        jsi_sph = jnp.array([
            [
                2*xi_z[:,0],
                xi_t[:,0] + rr**2*xi_z[:,1],
                xi_p[:,0] + (rr*Ss)**2 * xi_z[:,2],
            ],
            [
                rinv**2*xi_t[0] + xi_z[1],
                2*(xi_t[1] + rinv*xi_con[0]),
                Ss**2*xi_t[2] + xi_p[1],
            ],
            [
                (rinv/Ss)**2 * xi_p[0] + xi_z[2],
                xi_t[2] + xi_p[1] / Ss**2,
                2*(xi_p[2] + rinv*xi_con[0] + (Cc/Ss)*xi_con[1]),
            ],
        ])
    '''
    gg = metric_op(imap)
    gi = imetric_op(imap)
    dg = dmetric_op(imap)
    d0 = d0_op(zm,imap,lm,jj,jt)
    d1 = d1_op(zm,imap,lm,jj,jt,d0)
    # div= div_op(imap,d0,d1)
    return strain_op_synthesis(gg,gi,dg,d0,d1,None)

def strain_op_synthesis(gg,gi,dg,d0,d1,div):
    gik_jlg_dlxk = jnp.einsum('ik...,jl...,lkm...->jim...',gg,gi,d1)
    jlg_dkgil_xk = jnp.einsum('jl...,kil...,km...->jim...',gi,dg,d0)
    jsi = jnp.einsum('ijm...->jim...',d1) + gik_jlg_dlxk + jlg_dkgil_xk
    # # the following would add compressible part -2./3*div xi:
    # div_krji = jnp.zeros_like(jlg_dkgil_xk)
    # for i in range(3): div_krji = div_krji.at[i,i].set(div[0])
    # jsi = jsi - (2./3)*div_krji
    return jsi
