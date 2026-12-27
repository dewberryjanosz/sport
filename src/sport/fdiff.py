# Module: fdiff
# Purpose: finite difference functions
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
from jax.lax import scan,dynamic_slice_in_dim
from sport.array_utils import adot

# @jit(static_argnames=('acc','od'))
def compute_dfdx(ff,xx,od=1,acc=4):
    '''
    Approximates the derivative of a function evaluated at specified grid
    points using finite differences

    Inputs:
        ff      array of function evaluations
        xx      array of grid points
        od      derivative order
        acc     desired accuracy (acc -> acc + 1-point stencil)
    Outputs
        df      array of derivative evaluations
    '''

    N = xx.size
    acc = acc + acc%2
    dli = int(acc/2)

    # lower accuracy calculations at the inner & outermost dli points are
    # excluded from vmap because they involve dynamically sized arrays; the 
    # un-rolled for-loops shouldn't affect compile time too much for acc 
    # relatively small.
    df = jnp.zeros((0,),dtype=ff.dtype)
    for i in range(dli+1):
        df = jnp.r_[df,_compute_wgt(xx[:i+dli+1],xx[i],od)[od] @ ff[:i+dli+1]]

    idx = jnp.arange(-dli,dli+1)
    mapfun = lambda i: _compute_wgt(xx[i+idx],xx[i],od)[od] @ ff[i+idx]
    df = jnp.r_[df,vmap(mapfun)(jnp.arange(dli+1,N-dli))]

    for i in range(N-dli,N):
        df = jnp.r_[df,_compute_wgt(xx[i-dli:],xx[i],od)[od] @ ff[i-dli:]]

    return df

# @jit(static_argnames=('acc','od'))
def compute_dfdxn(ff,xx,xn,od=1,acc=4):

    N = xx.size
    acc = acc + acc%2
    dli = int(acc/2)

    idx = jnp.arange(-dli,dli+1)
    def mapfun(x):
        i = jnp.argmin(abs(xx - x))
        i = jnp.maximum(i,dli)
        i = jnp.minimum(i,N-dli-1)
        return _compute_wgt(xx[i+idx],x,od)[od]  @ ff[i+idx]

    return vmap(mapfun)(xn)

def fd_wght(xx,od=1,acc=4):
    '''
    Computes Fornberg finite difference weights for a specified grid.
    '''
    N = xx.size
    acc = acc + acc%2
    dli = int(acc/2)

    ww = jnp.zeros((0,acc+1))
    for i in range(dli+1):
        ww = jnp.r_[ww,
            jnp.pad(
                _compute_wgt(xx[:i+dli+1],xx[i],od)[od],
                pad_width=(dli-i,0),
            )[None,:],
        ]

    idx = jnp.arange(-dli,dli+1)
    mapfun = lambda i: _compute_wgt(xx[i+idx],xx[i],od)[od]
    ww = jnp.r_[ww,vmap(mapfun)(jnp.arange(dli+1,N-dli))]

    for i in range(N-dli,N):
        ww = jnp.r_[ww,
            jnp.pad(
                _compute_wgt(xx[i-dli:],xx[i],od)[od],
                pad_width=(0,dli - (N - i - 1)),
            )[None,:],
        ]

    return ww,dli

def fd_mat(xx,od=1,acc=4):
    ww,dli = fd_wght(xx,od,acc)

    dm = jnp.diag(ww[:,dli])
    N = ww.shape[0]
    for i in range(1,dli+1):
        dm += jnp.diag(ww[i:,dli-i],k=-i) + jnp.diag(ww[:N-i,dli+i],k=i)
    return dm

def _compute_wgt(xx,x0,M):
    '''
    Generates differentiation weights for up to Mth order derivatives,
    using Fornberg's algorithm [1]

    [1] Fornberg 1988 (Mathematics of Computation, vol 51, num. 181)
    '''
    N = len(xx) - 1
    dd= jnp.zeros((M+1,N+1,N+1),dtype=xx.dtype)
    dd= dd.at[0,0,0].set(1.)
    c1= 1

    # The for-loops will be unrolled with jit compilation, but the
    # compilation times are relatively short for len(xx)<=8.
    # Overall performance isn't great (slower than numba), though,
    # so a possible TODO would be to see if these can be replaced
    # with a jax.lax.scan
    for n in range(1,N+1):
        c2=1
        for nu in range(n):
            c3=xx[n] - xx[nu]
            c2=c2*c3
            for m in range(0,min(n,M)+1):
                dd = dd.at[m,n,nu].set(
                    ((xx[n] - x0)*dd[m,n-1,nu] - m*dd[m-1,n-1,nu])/c3,
                )
        for m in range(0,min(n,M)+1):
            dd = dd.at[m,n,n].set(
                (c1/c2) * (m*dd[m-1,n-1,n-1] - (xx[n-1] - x0)*dd[m,n-1,n-1])
            )
        c1 = c2
    return dd[:,-1]
