# Module: coordinates
# Purpose: coordinate mapping pytrees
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
from jax.tree_util import register_pytree_node_class

# reference LaTeX snippets for plotting
map_vars = {
    'Zz'  :'$\\zeta$',
    'Mu'  :'$\\cos\\theta$',
    'Ss'  :'$\\sin\\theta$',
    'rr'  :'$r(\\zeta,\\theta)$',
    'rrz' :'$\\partial_\\zeta r$',
    'rrt' :'$\\partial_\\theta r$',
    'rrzz':'$\\partial_{\\zeta\\zeta}r$',
    'rrtt':'$\\partial_{\\theta\\theta}r$',
    'rrtz':'$\\partial_{\\theta\\zeta}r$',
    'zri' :'$\\zeta/r$',
    'gzz' :'$g^{\\zeta\\zeta}$',
    'gtz' :'$g^{\\zeta\\theta}=\\partial_\\theta r/(r^2\\partial_\\zeta r)$',
    'r2gz':'$r^2g^{\\zeta\\zeta}$',
    'r2Pz':'$r^2\\mathcal{P}_\\zeta$',
}

@register_pytree_node_class
class sphMap:
    '''
    pytree container for fields describing mapping from spheroidal coords
    to spherical radii (arrays of shape [Ns,Nt,Nz]). Defined separately from
    axiEqm pytrees so that external vacuum coords can be handled identically
    '''
    def __init__(self,
        Zz,Mu,Ss,rr,rrz,rrt,rrzz,rrtt,rrtz,zri,gzz,gtz,r2gz,r2Pz,dV,Ns,Nt,Nm,Nz,
    ):

        self.Zz = Zz
        self.Mu = Mu
        self.Ss = Ss
        self.rr = rr
        self.rrt = rrt
        self.rrz = rrz
        self.rrzz= rrzz
        self.rrtt= rrtt
        self.rrtz= rrtz
        self.zri = zri
        self.gzz = gzz
        self.gtz = gtz
        self.r2gz= r2gz
        self.r2Pz= r2Pz
        self.dV = dV

        self.Ns = int(Ns)
        self.Nt = int(Nt)
        self.Nm = int(Nm)
        self.Nz = int(Nz)

    def tree_flatten(self):

        children = (
            self.Zz,self.Mu,self.Ss,
            self.rr,self.rrz, self.rrt,self.rrzz,self.rrtt,self.rrtz,
            self.zri,self.gzz,self.gtz,self.r2gz,self.r2Pz,self.dV,
        )
        aux_data = {'Ns':self.Ns,'Nt':self.Nt,'Nm':self.Nm,'Nz':self.Nz}
        return (children,aux_data)

    @classmethod
    def tree_unflatten(cls,aux_data,children):
        return cls(*children, **aux_data)

def build_sphMap(zm,lm,SS,DP,Rp):

    Zz = jnp.expand_dims(zm.zz,axis=1)
    Mu = jnp.expand_dims(lm.mu[None,:]*jnp.ones((zm.Ns,lm.Nt)),axis=-1)
    Ss = jnp.expand_dims(lm.ss[None,:]*jnp.ones((zm.Ns,lm.Nt)),axis=-1)

    rr,rrz,rrt,rrzz,rrtt,rrtz = oblate_map(zm,SS,DP,Rp)

    incl0 = (zm.zz[0,0]==0)
    zri= Zz/rr
    zri= select(incl0,zri.at[0,:,0].set(1./rrz[0,:,0]),zri)
    gtz=-rrt/rr/rr/rrz
    gtz= select(incl0,gtz.at[0,:,0].set(0),gtz)
    gzz= 1./rrz**2 - gtz*rrt/rrz

    r2gz = (rr**2 + rrt**2)/rrz**2
    r2Pz = (
        2*rr*rrz**2 \
      + 2*rrt*rrz*rrtz \
      - rrzz*(rr**2 + rrt**2) \
      - rrz**2*rrtt \
      - rrt*rrz**2*Mu/Ss \
    )/rrz**3

    dV = 2*jnp.pi * rr**2 * rrz * zm.zw[:,None,:] * lm.mw[None,:,None]

    return sphMap(
        Zz,Mu,Ss,rr,rrz,rrt,rrzz,rrtt,rrtz,zri,gzz,gtz,r2gz,r2Pz,dV,
        zm.Ns,lm.Nt,lm.Nm,zm.Nz,
    )

def oblate_map(zm,SS,DP,Rp):
    '''
    Inputs:
        zmesh   cmesh (w/Ns,Nz) instance representing the zeta coords
        SS      subdomain surfaces and their derivatives (shape [Ns+1,3,Nm])
        DP      change in polar radius in each subdomain (shape [Ns])
        Rp      global polar radius (float)
    Outputs:
        ri,riz,rit,rizz,ritt,ritz arrays of shape [Ns,Nm,NN]
    '''
    return vmap(_map_x2r,(0,0,0,0,None))(zm.xx,SS[:-1],SS[1:],DP,Rp)

def _map_x2r(x,Si,So,DP,Rp):
    '''
    maps x\\in[1,-1] to spherical radius r(x,theta) and its first and
    second derivatives within subdomain bounded by surfaces Si and So

    Inputs:
        x       dummy coordinate \\in[1,-1] (array of shape [Nz])
        Si      inner boundary surface + 2 derivs (array of shape [3,Nm])
        So      outer boundary surface + 2 derivs (array of shape [3,Nm])
        DP      increase in polar radius from inner to outer bdry (float)
        Rp      global polar radius (float)
    Outputs:
        ri      r(zeta,theta) mapping (array of shape [Nm,NN])
        riz     dr/dzeta (array of shape [Nm,NN])
        rit     dr/dtheta (array of shape [Nm,NN])
        rizz    d^2r/dzeta^2 (array of shape [Nm,NN])
        ritt    d^2r/dzeta^2 (array of shape [Nm,NN])
        ritz    d^2r/(dzeta dtheta) (array of shape [Nm,NN])
    '''
    DS = So - Si
    FF = _F(x)
    Fp = _Fp(x)
    Fpp= _Fpp(x)

    ri = Si[0,:,None] + 0.5 * (1. - x)[None,:] * DP \
       + FF[None,:] * (DS - DP)[0,:,None]

    riz= Rp * (1. - 2. * Fp[None,:] * (DS/DP - 1.)[0,:,None])
    rit= Si[1,:,None] + FF[None,:] * DS[1,:,None]

    rizz = (4. * Fpp * Rp**2 / DP**2)[None,:] * (DS - DP)[0,:,None]
    ritt = Si[2,:,None] + FF[None,:] * DS[2,:,None]
    ritz = (-2. * Fp * Rp / DP)[None,:] * DS[1,:,None]

    return ri,riz,rit,rizz,ritt,ritz

def _F(x):
    return (1. - x)**3 * (8. + 9.*x + 3*x**2) / 16.

def _Fp(x):
    return -(15./16) * (x**2 - 1.)**2

def _Fpp(x):
    return (15./4.) * x * (1. - x**2)

############################################################################
######################################### metric and its inverse/derivatives
############################################################################

def metric(cmap: sphMap):
    '''
    returns array comprising metric tensor components (shape [3,3,Ns,Nt,Nz]
    or [3,3,Nt,Nz] for a tree_mapped sphMap)
    )
    '''
    rr,rrz,rrt = cmap.rr,cmap.rrz,cmap.rrt
    zer = jnp.zeros_like(rr)
    return jnp.array([
        [rrz**2,  rrz*rrt,          zer],
        [rrz*rrt, rr**2 + rrt**2,   zer],
        [zer,     zer, rr**2*cmap.Ss**2],
    ])

def metric_inverse(cmap: sphMap):
    '''
    returns array comprising metric inverse components (shape [3,3,Ns,Nt,Nz]
    or [3,3,Nt,Nz] for a tree_mapped sphMap)
    '''
    zer = jnp.zeros_like(cmap.rr)
    rinv= jnp.where(cmap.rr==0,0,1./cmap.rr)
    return jnp.array([
        [cmap.gzz, cmap.gtz,           zer],
        [cmap.gtz, rinv**2,            zer],
        [zer,      zer, rinv**2/cmap.Ss**2],
    ])

def metric_deriv(cmap: sphMap):
    '''
    returns array comprising metric tensor component derivatives (shape
    [3,3,3,Ns,Nt,Nz] or [3,3,3,Nt,Nz] for a tree_mapped sphMap, with the
    first axis corresponding to partial derivatives)
    '''
    rr,rrz,rrt = cmap.rr,cmap.rrz,cmap.rrt
    rrzz,rrtt,rrtz = cmap.rrzz,cmap.rrtt,cmap.rrtz
    Ss,Mu = cmap.Ss,cmap.Mu
    zer = jnp.zeros_like(rr)

    gijz = jnp.array([
        [2*rrz*rrzz,          rrzz*rrt + rrz*rrtz,   zer],
        [rrzz*rrt + rrz*rrtz, 2*rr*rrz + 2*rrt*rrtz, zer],
        [zer,                 zer,        2*rr*rrz*Ss*Ss],
    ])
    gijt = jnp.array([
        [2*rrz*rrtz,          rrtz*rrt + rrz*rrtt,      zer],
        [rrtz*rrt + rrz*rrtt, 2*rr*rrt + 2*rrt*rrtt,    zer],
        [zer,                 zer, 2*rr*Ss*(rrt*Ss + rr*Mu)],
    ])
    return jnp.array([gijz,gijt,jnp.zeros_like(gijz)])

def metric_invder(cmap: sphMap):
    '''
    returns array comprising metric inverse derivs (shape [3,3,Ns,Nt,Nz]
    or [3,3,Nt,Nz] for a tree_mapped sphMap)
    '''
    zer = jnp.zeros_like(cmap.rr)
    rinv= jnp.where(cmap.rr==0,0,1./cmap.rr)
    rr,rrz,rrt = cmap.rr,cmap.rrz,cmap.rrt
    rrzz,rrtt,rrtz = cmap.rrzz,cmap.rrtt,cmap.rrtz
    Ss,Mu = cmap.Ss,cmap.Mu
    zer = jnp.zeros_like(rr)

    zzgz =-2.*rrzz/rrz**3 + 2.*rrt*rrtz*rinv**2/rrz**2 \
          -2.*rrt**2*(rrzz*rr + rrz**2)*rinv**3/rrz**3
    ztgz =-rrtz*rinv**2/rrz + 2*rrt*rinv**3 + rrt*rrzz*rinv**2/rrz**2
    ttgz =-2.*rrz*rinv**3
    ppgz =-2.*rrz*rinv**3/Ss**2
    ijgz = jnp.array([
        [zzgz,ztgz,zer ],
        [ztgz,ttgz,zer ],
        [zer, zer, ppgz],
    ])

    zzgt =-2.*rrtz/rrz**3 + 2.*rrt*rrtt*rinv**2/rrz**2 \
          -2.*rrt**2*(rrtz*rr + rrz*rrt)*rinv**3/rrz**3
    ztgt =-rrtt*rinv**2/rrz + 2*rrt**2*rinv**3/rrz + rrt*rrtz*rinv**2/rrz**2
    ttgt =-2.*rrt*rinv**3
    ppgt =-2.*(rrt*Ss + rr*Mu)*rinv**3/Ss**3
    ijgt= jnp.array([
        [zzgt,ztgt,zer ],
        [ztgt,ttgt,zer ],
        [zer, zer, ppgt],
    ])
    return jnp.array([ijgz,ijgt,jnp.zeros_like(ijgz)])

def jacobian(cmap: sphMap):
    return cmap.rr**2 * cmap.rrz * cmap.Ss

def grad_ln_J(cmap: sphMap):
    return jnp.array([
        jnp.where(cmap.rr==0,0,2*cmap.rrz/cmap.rr) + cmap.rrzz/cmap.rrz,
        cmap.rrtz/cmap.rrz - 2*cmap.gtz*cmap.rr*cmap.rrz + cmap.Mu/cmap.Ss,
        jnp.zeros_like(cmap.rr),
    ])
