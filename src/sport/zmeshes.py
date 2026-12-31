# Module: zmeshes
# Purpose: Chebyshev and Gauss-Lobatto Cardinal zmesh pytrees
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
from jax.lax import select
from jax.tree_util import register_pytree_node_class
from .chebyshev import *
from .array_utils import mdot,meshg
from .barycentric import bareval

def linear_map(xx,xw,zll):
    '''
    provides a linear mapping from base mesh xx and quadrature weights xw
    to a sequence of z-domains specified by zll
    '''
    zp = vmap(lambda x,zl: (zl[-1]-zl[0]) / (x[-1]-x[0]),(None,0))(xx,zll)
    zz = vmap(lambda x,zl,zpp: zl[0]+(x-x[0])*zpp,(None,0,0))(xx,zll,zp)
    zw =-xw[None,:]*zp[:,None]
    return zz,zp,jnp.zeros_like(zp),zw

class zmesh:
    '''
    pytree-registered class for managing domain-decomposed pseudospectral
    grids in one dimension.
    '''
    def __init__(self,nn,xx,xw,zll,zz,zp,zpp,zw,d0,d1,d2,Ns,Nz):

        self.nn = nn  # polynomial degrees (shape [Nz])
        self.xx = xx  # glb grid-pts (shape [Nz])
        self.xw = xw  # Clenshaw-Curtis quadrature weights (shape [Nz])
        self.zll= zll # local z-limits (shape [Ns,2])
        self.zz = zz  # global z-grid (shape [Ns,Nz])
        self.zp = zp  # dz/dx for map x -> z (shape [Ns] or [Ns,Nz])
        self.zpp= zpp # d^2z/dx^2 for maxp x -> z (zpp.shape==zp.shape)
        self.zw = zw  # mapped quadrature weights (shape [Ns,Nz])
        self.d0 = d0  # zero'th order deriv mat (shape [Ns,Nz,Nz])
        self.d1 = d1  # mapped 1st deriv mats (shape [Ns,Nz,Nz])
        self.d2 = d2  # mapped 2nd deriv mats (shape [Ns,Nz,Nz])

        self.Ns = int(Ns)  # number of subdomains
        self.Nz = int(Nz)  # grid-size adopted in every subdomain

    # inherited pytree-registration and structure methods:

    def __init_subclass__(cls,**kwargs):
        super().__init_subclass__(**kwargs)
        register_pytree_node_class(cls)

    def tree_flatten(self):
        children = (
            self.nn, self.xx, self.xw,
            self.zll,self.zz, self.zp, self.zpp,self.zw,
            self.d0, self.d1, self.d2,
        )
        aux_data = {'Nz' :self.Nz,'Ns' :self.Ns}
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls,aux_data,children):
        return cls(*children, **aux_data)

    # subclass-specific methods for actually doing things:

    def c2g(self,cf,axis=-1):
        '''
        maps coefficients to grid-point evaluations along an arbitrary axis
        '''
        pass

    def c2d(self,cf,axis=-1):
        '''
        maps coefficients to first derivative along an arbitrary axis
        '''
        pass

    def c2M(self,cf):
        '''
        maps coefficients in a 1D array to a coefficient multiplication mat
        '''
        pass

    def g2c(self,ff,axis=-1):
        '''
        maps grid-point evaluations to coefficients along an arbitrary axis
        '''
        pass

    def g2d(self,ff,axis=-1):
        '''
        maps grid-point evals to first derivatives along an arbitrary axis
        '''
        pass

    def g2M(self,ff):
        '''
        maps grid-point evals in 1D array to coeff multiplication mat
        '''
        pass

    @jit
    def blterp(self,ff,zn,wj=None,dzi=None,dz0=None):
        '''
        uses barycentric Lagrange interpolation to map function zmesh evals
        of a function (ff of shape [Ns,Nz]) to evaluations on an arbitrary set  
        of points zn within the zmesh domain
        '''
        return bareval(self.zz,ff,zn,wj,dzi,dz0)

def build_zmesh(
    Nz: 'int',
    interfaces: 'ArrayLike',
    d0fun: 'Callable',
    d1fun: 'Callable',
    d2fun: 'Callable',
    mesh_type: 'zmesh',
    zsrf: 'float | None'=None,
    mapping: 'Callable'=linear_map,
):

    # base grid:
    nn = jnp.arange(Nz)
    xx = glb_grid(Nz)
    xw = glb_wght(Nz)

    # remapped grid:
    Ns = len(interfaces) - 1
    zbd = jnp.array(interfaces)
    zb0 = jnp.where(zbd==0,1,0)
    zll = jnp.r_[zbd[:-1].reshape([1,Ns]),zbd[1:].reshape([1,Ns])].T
    zz,zp,zpp,zw = mapping(xx,xw,zll)

    # even small departures from surface values can mess up BC implementations
    zz = zz.at[0,0].set(interfaces[0])
    zz = zz.at[-1,-1].set(interfaces[-1])

    # spectral mats. vmapping over 1D arrays would be a tiny bit faster, 
    # but this approach allows for either Cardinals --or-- Chebyshevs
    X,N = meshg(xx,nn)
    d0 = d0fun(X,N)
    t1 = d1fun(X,N)
    t2 = d2fun(X,N)

    # transposes and projection chosen to allow for non-linear mapping
    # with zp.shape==[Ns,Nz] rather than just [Ns]
    d1 = (t1[None,:,:].T/zp.T).T
    d2 = (t2[None,:,:].T/(zp**2).T).T - (t1[None,:,:].T*(zpp/zp**3).T).T

    # tiled Ns times along a new leading axis to enable vmap
    d0 = d0[None,:,:] * jnp.ones((Ns,Nz,Nz))
    nn = nn[None,:] * jnp.ones((Ns,Nz))
    xx = xx[None,:] * jnp.ones((Ns,Nz))
    xw = xw[None,:] * jnp.ones((Ns,Nz))

    return mesh_type(nn,xx,xw,zll,zz,zp,zpp,zw,d0,d1,d2,Ns,Nz)

class glbChebZmesh(zmesh):

    def c2g(self,cf,axis=-1):
        '''
        maps Chebyshev coeffs to grid-point evaluations along arbitrary axis
        '''
        return gpt_dct(cf,axis=axis)

    def c2d(self,cf,axis=-1,axdd=0):
        '''
        maps Chebyshev coeffs to first derivatives along an arbitrary axis,
        assuming that cf.shape[axdd]==self.Ns
        '''
        # transposes are performed outside of mdot so that axis=-1 --or--
        # axis>0 inputs can be accommodated (otherwise the final input to
        # vmap would be ambiguous; axis-1 for axis>0/axis for axis=-1).
        # The swapaxes in mdot should then be compiled away to no-ops
        cft = jnp.swapaxes(cf,axis,-1)
        return jnp.swapaxes(
            vmap(mdot,in_axes=(0,axdd,None),out_axes=axdd)(self.d1,cft,-1),
            axis,-1,
        )

    def c2M(self,cf):
        '''
        maps coefficients in a 1D array to a coefficient multiplication mat
        '''
        return MC(cf)

    def g2c(self,ff,axis=-1):
        '''
        maps grid-point evaluations to coefficients along an arbitrary axis
        '''
        return ccf_dct(ff,axis=axis)

    def g2d(self,ff,axis=-1):
        '''
        maps grid-point evals to first derivatives along an arbitrary axis
        '''
        return self.c2d(ccf_dct(ff,axis=axis),axis=axis)

    def g2M(self,ff):
        '''
        maps grid-point evals in 1D array to coeff multiplication mat
        '''
        return MC(ccf_dct(ff))

# @jax.jit(static_argnames=('Nz','mapping'))
def build_chebyshev_zmesh(
    interfaces: 'ArrayLike',
    Nz: 'int',
    mapping: 'Callable'=linear_map,
) -> glbChebZmesh:

    return build_zmesh(
        Nz=Nz,
        interfaces=interfaces,
        d0fun=Tn,
        d1fun=dTn,
        d2fun=d2Tn,
        mapping=mapping,
        mesh_type=glbChebZmesh,
    )

class glbCardZmesh(zmesh):

    def c2g(self,cf,axis=-1):
        '''
        Cardinal grid-pt evaluations **are** the coefficients, so this 
        function just returns its input
        '''
        return cf

    def c2d(self,cf,axis=-1,axdd=0):
        '''
        maps Cardinal coeffs (= grid pt evals) to first derivatives along 
        an arbitrary axis, assuming that cf.shape[0]==self.Ns
        '''
        cft = jnp.swapaxes(cf,axis,-1)
        return jnp.swapaxes(
            vmap(mdot,in_axes=(0,axdd,None),out_axes=axdd)(self.d1,cft,-1),
            axis,-1,
        )

    def c2M(self,cf):
        '''
        Since grid-pt evals = coeffs for Cardinal functions, the mult. mat
        is just a diagonal matrix
        '''
        return jnp.diag(cf)

    def g2c(self,ff,axis=-1):
        '''
        Cardinal grid-pt evaluations **are** the coefficients, so this 
        function just returns its input
        '''
        return ff

    def g2d(self,ff,axis=-1):
        '''
        maps grid-point evals to first derivatives along an arbitrary axis
        '''
        return self.c2d(ff,axis=axis)

    def g2M(self,ff):
        '''
        Since grid-pt evals = coeffs for Cardinal functions, the mult. mat
        is just a diagonal matrix
        '''
        return jnp.diag(ff)

# @jax.jit(static_argnames=('Nz','mapping'))
def build_cardinal_zmesh(
    interfaces: 'ArrayLike',
    Nz: 'int',
    mapping: 'Callable'=linear_map,
) -> glbCardZmesh:

    return build_zmesh(
        Nz=Nz,
        interfaces=interfaces,
        d0fun=Cn,
        d1fun=dCn,
        d2fun=d2Cn,
        mapping=mapping,
        mesh_type=glbCardZmesh,
    )
