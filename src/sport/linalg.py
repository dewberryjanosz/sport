# Module: linalg
# Purpose: linear algebra subroutines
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
import scipy.linalg as scil
from jax import vmap,jit,Array
from jax.lax import scan,select
from jax.scipy.linalg import lu_solve,lu_factor
from typing import Union
from sport.array_utils import block_diags

def constitrid(D,L,U):
    '''
    Constitutes a full block-tridiagonal matrix from its diagonal (D), lower
    (L), and upper (U) blocks
    '''
    return block_diags(D) + block_diags(L,shift=-1) + block_diags(U,shift=1)

def tridiag_solve(
    D: Array,
    b: Array,
    L: Union[Array,None]=None,
    U: Union[Array,None]=None,
):
    '''
    Uses Thomas iteration to solve the block tri-diagonal system

        [D0  U0  0   .   .     .     0   ]
        [L0  D1  U1  0   .     .     0   ]
        [0   L1  D3  U2  0     .     0   ]
        [.   0   L2  .               .   ].X = b
        [.   .   0       .     UM-2  0   ]
        [.   .   .       LM-2  DM-1  UM-1]
        [0   0   0   .   0     LM-1  DM  ]

    Inputs
        D       Diagonal blocks (array of shape [M,N,N])
        b       RHS vector (array of shape [M,N] or [M*N])
        L       Optional lower diagonal blocks (array of shape [M-1,N,N])
        U       Optional upper diagonal blocks (array of shape [M-1,N,N])
    Returns
        xx      solution vector (array of shape [M,N])
    '''
    M,N,_= D.shape
    b = b.reshape(M,N)

    # non-tridiagonal case:
    if M==1: return jnp.linalg.solve(D[0],b[0])

    # de/partially coupled cases:
    if (L is None) and (U is None):
        return vmap(jnp.linalg.solve)(D,b)
    elif (U is not None) and (L is None):
        L = jnp.zeros_like(U)
    elif (L is not None) and (U is None):
        U = jnp.zeros_like(L)

    def fwd_sweep_body(carry,i):
        last_bet,last_gam = carry
        LU = lu_factor(D[i] - L[i-1] @ last_gam)

        # final matrix in gamma isn't used in backward sweep
        gamma= select(i<M-1,lu_solve(LU,U[i]),jnp.zeros_like(last_gam))
        beta = lu_solve(LU,b[i] - L[i-1] @ last_bet)
        return (beta,gamma),(beta,gamma)

    fwd_init = (jnp.zeros((N,),dtype=D.dtype),jnp.zeros((N,N),dtype=D.dtype))
    _,(bet,gam) = scan(fwd_sweep_body,init=fwd_init,xs=jnp.arange(M))

    def bwd_sweep_body(last_xx,i):
        xx = bet[i] - gam[i] @ last_xx
        return xx,xx

    _,xx = scan(bwd_sweep_body,init=bet[-1],xs=jnp.arange(M-2,-1,-1))
    return jnp.r_[xx[::-1],bet[-1][None,:]]

def tridiag_solve_np(
    D: np.ndarray,
    b: np.ndarray,
    L: Union[np.ndarray,None]=None,
    U: Union[np.ndarray,None]=None,
):
    '''
    pure-numpy implementation of tridiag_solve
    '''
    M,N,_= D.shape
    b = b.reshape(M,N)

    if M==1: return np.linalg.solve(D[0],b[0])

    if (L is None) and (U is None):
        return np.array([np.linalg.solve(DD,bb) for DD,bb in zip(D,b)])
    elif (U is not None) and (L is None):
        L = np.zeros_like(U)
    elif (L is not None) and (U is None):
        U = np.zeros_like(L)

    bet,gam = [],[]
    for i in range(M):
        last_gam = np.zeros((N,N),dtype=D.dtype) if i==0 else gam[-1]
        last_bet = np.zeros((N,),dtype=D.dtype) if i==0 else bet[-1]
        LU = scil.lu_factor(D[i] - L[i-1] @ last_gam)
        gam.append(scil.lu_solve(LU,U[i]) if i<M-1 else np.zeros_like(gam[-1]))
        bet.append(scil.lu_solve(LU,b[i] - L[i-1] @ last_bet))

    xx = [bet[-1],]
    for i in range(M-2,-1,-1):
        xx.append(bet[i] - gam[i] @ xx[-1])

    return np.array(xx)[::-1]
