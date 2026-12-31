# Module: chebyshev
# Purpose: chebyshev and cardinal functions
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
import warnings
from jax.lax import select
from jax import vmap
from jax.scipy.linalg import toeplitz,hankel
from .array_utils import axslice,adot

#############################################################################
# Gauss-Lobatto grid-points, quadrature, and Lagrange interpolation weights
#############################################################################

def glb_grid(N):
    return jnp.cos(jnp.pi*jnp.arange(N)/(N-1))

def single_cc_wght(N,j):
    tj = jnp.pi*j/(N-1)
    mm = jnp.arange(1,N-1)
    return  jnp.sum(
        jnp.sin(mm*tj) * (1. - jnp.cos(mm*jnp.pi))/mm
    ) * jnp.sin(tj)*2/(N-1)
 
def glb_wght(N):
    return vmap(single_cc_wght,(None,0))(N,jnp.arange(N)).at[-1].set(0)

#############################################################################
# grid-point <-> Chebyshev coefficient transforms
#############################################################################

def ccf_dct(ff,axis=-1):

    fflip = jnp.flip(ff[axslice(ff,axis,slice(1,-1))],axis=axis)
    cf = jnp.fft.fft(jnp.concatenate((ff,fflip),axis=axis),axis=axis)

    # for transforms on a GLB grid, coeffs should only be complex-valued if
    # the input grid-pt evals ff are:
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=jnp.ComplexWarning)
        cf = jnp.array(cf,dtype=ff.dtype)

    N = ff.shape[axis]
    cf= cf[axslice(cf,axis,slice(0,N))]/(N-1)
    cf= cf.at[axslice(cf,axis,slice(0,1))].divide(2)
    cf= cf.at[axslice(cf,axis,slice(-1,None))].divide(2)
    return cf

def gpt_dct(cf,axis=-1):

    N = cf.shape[axis]
    cc= cf[axslice(cf,axis,slice(0,N))]*(N-1)
    cc= cc.at[axslice(cc,axis,slice(0,1))].multiply(2)
    cc= cc.at[axslice(cc,axis,slice(-1,None))].multiply(2)  

    cflip = jnp.flip(cc[axslice(cc,axis,slice(1,-1))],axis=axis)
    ff = jnp.fft.ifft(jnp.concatenate((cc,cflip),axis=axis),axis=axis)

    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=jnp.ComplexWarning)
        ff = jnp.array(ff,dtype=cf.dtype)

    return ff[axslice(ff,axis,slice(0,N))]

def cv_body(n,ff,nn,N,axis=-1):
    '''
    computes nth Chebyshev coeff from evaluations on a Gauss-Lobatto
    grid, oriented along a specified axis
    '''
    ww = jnp.cos(jnp.pi*n*nn/(N-1)).at[jnp.array([0,-1])].divide(2)
    prod = adot(ww,ff,axis=axis)
    return select((n==0) | (n==N-1),prod/(N-1),prod*2/(N-1))

def ccf_vmap(ff,axis=-1):
    '''
    computes Chebyshev coeffs from evaluation on a GLB grid, by explicitly
    vmapping over DCT-I weights. Similar runtime to ccf_dct, but seems to 
    be a bit less accurate.
    '''
    N = ff.shape[axis]
    nn = jnp.arange(N)
    return vmap(
        cv_body,(0,None,None,None,None),out_axes=axis,
    )(nn,ff,nn,N,axis)

#############################################################################
# Chebyshev coeff -> multiplication matrices
############################################################################# 

def MC(cf):
    return 0.5*(
        toeplitz(cf) \
      + cf[0]*jnp.eye(cf.size) \
      + hankel(cf).at[0,:].set(0) \
    )

#############################################################################
# Chebyshev polynomials
#############################################################################

def Tn(x,n):
    '''
    Arguments:
        x       grid-pt(s) in range [-1,1]
        n       polynomial degree(s)
    Returns:
        Chebyshev of degree(s) eval. at grid-pt(s) x
    '''
    return jnp.cos(n*jnp.arccos(x))

def dTn(x,n):
    t = jnp.arccos(x)
    return select(
        abs(x)<1.,
        n*jnp.sin(n*t)/jnp.sin(t),
        jnp.sign(x)**(n+1)*(n*n),
    )

def d2Tn(x,n):
    t = jnp.arccos(x)
    ss= jnp.sin(t)
    return select(
        abs(x)<1.,
        -n*n*jnp.cos(n*t)/ss/ss + n*jnp.sin(n*t)*x/ss/ss/ss,
        jnp.sign(x)**(n+2)*n*n*(n*n - 1.)/3.,
    )

#############################################################################
# Gauss-Lobatto Cardinal functions:
#############################################################################

def Cn(x,n):
    return jnp.eye(x.shape[0])

def dCn(x,n):

    N = n.shape[0]-1

    i,j = n,n.T
    xi,xj = x,x.T

    pj = select(
        (n==0) + (n==N),
        jnp.ones_like(x)*2,
        jnp.ones_like(x),
    )
    pi = pj.T

    edge = jnp.ones_like(n)*(1. + 2*N**2)/6.

    Cnx = select(
        (i==j),
        select(
            (i==0) + (i==N),
            select((i==0),edge,-edge),
            -xj/2./(1. - xj**2),
        ),
        (-1.)**(i+j)*pi/pj/(xi-xj),
    )

    # reset diagonals with negative sum trick:
    diagonals = jnp.diag(
        -jnp.sum(jnp.tril(Cnx,k=-1),axis=1) \
        -jnp.sum(jnp.triu(Cnx,k= 1),axis=1)
    )
    return select(i==j,diagonals,Cnx)

def d2Cn(x,n):
    Cnx = dCn(x,n)
    return Cnx @ Cnx

