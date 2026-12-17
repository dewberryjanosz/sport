# Module: krylov
# Purpose: build krylov subspaces for eigenvalue/mode calculations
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

import jax
import jax.numpy as jnp
from jax.random import key,uniform
from jax.lax import scan,select,dynamic_slice_in_dim
from jax.tree_util import register_pytree_node_class,Partial
from functools import partial
from typing import Union,Callable
from sport.schur import givens_sort
from sport.array_utils import cast_dtype

krylov_statics = ('Nk',)
def krylov_subspace(
    matvec: Callable,
    NN: int,
    v0: Union[jax.Array,None]=None,
    h0: jax.Array=jnp.empty((1,1)),
    Nk: int=10,
    gs_iter: int=2,
    ktol: float=1e-8,
    seed: int=0,
):
    '''
    Constructs or extends a Krylov subspace for a matrix operator

    Args:
        matvec  jax.tree_util.Partial'd Callable function that computes a
                matrix vector dot product (or shift-inverted solve)
        NN      size of vector in/output from matvec
        v0      starting vector or subspace (array of shape [NN,m<=NN])
                If left as None, a random vector of shape [NN] is used
        h0      upper Hessenberg matrix associated with the starting subspace
        Nk      the number of columns by which the subspace is to be extended
        gs_iter integer specifying how many rounds of Gram-Schmidt 
                orthogonalization to go through for each new column
        ktol    tolerance for column norms. Subspace columns with norms <=ktol
                will be omitted
        seed    random seed used to generate v0, if no starting subspace is 
                provided
    Returns:
        V       array (of shape [matvec.N,v0.shape[1]+Nk]) with orthonormal cols
        H       upper Hessenberg matrix
        f       residual vector for the decomposition
    '''
    if v0 is None: v0 = uniform(key(seed),NN,minval=-1.,maxval=1.)

    # determine (possible re-)starting point and normalize first vector
    tmp = jnp.expand_dims(v0,-1) # expand accommodates input v0.ndim=1 or 2
    tmp = tmp / jnp.linalg.norm(tmp[:,0])
    Nr,Nc = tmp.shape[:2]
    start = Nc - 1

    # set init, making room to expand the subspace
    v_init = jnp.squeeze(tmp[:,-1])
    padding= jnp.zeros((Nr,Nk),dtype=v0.dtype)
    V_init = jnp.hstack((tmp.reshape((Nr,Nc)),padding))

    # expand the subspace
    scanfun = partial(
        _krylov_scan,matvec=matvec,itmax=gs_iter,ktol=ktol,
    )
    xs = jnp.arange(Nk)+start
    (V,_),(hh,nrms) = scan(scanfun,init=(V_init,v_init),xs=xs)

    # final vector
    ff = matvec(V[:,-1])
    ff,hf = gram_schmidt(V,ff,itmax=gs_iter)

    # Hessenberg matrix
    H = jnp.zeros((Nc+Nk,Nc+Nk),dtype=v0.dtype)
    H = H.at[:-Nk,:-Nk].set(h0)
    H = H.at[:,-Nk-1:-1].set(hh.T)
    H = H.at[-Nk-1:,-Nk-1:].set(H[-Nk-1:,-Nk-1:] + jnp.diag(nrms,-1))
    H = H.at[:,-1].set(hf)
    return V, H, ff

def _krylov_scan(carry,k,matvec,itmax,ktol):

    V,v_old = carry
    v_new = matvec(v_old)
    v_new,hh = gram_schmidt(V,v_new,itmax=itmax)

    # select would "freeze" with zero-vectors once ktol is reached
    nrm = jnp.linalg.norm(v_new)
    # v_new = select(nrm>ktol,v_new/nrm,jnp.zeros_like(v_new))
    v_new = v_new/nrm

    V = V.at[:,k+1].set(v_new)
    return (V,v_new), (hh,nrm)

def gram_schmidt(QQ: jax.Array,qq: jax.Array,itmax: int=2):
    '''
    Orthogonalizes a vector (qq) against the columns of a matrix (QQ).

    Args:
        QQ      matrix of shape [M,N], assumed to have orthogonal cols
        qq      vector of shape [M] to be orthogonalized against QQ
        itmax   integer specifying how many times to (re-)orthorgonalize
    Returns:
        qn      orthgonalized vector
        rr      vector of coeffs describing overlap of original w/QQ
    '''
    (QQ,qn),rr = scan(_gscan_vec,init=(QQ,qq),length=itmax)
    return qn,jnp.sum(rr,axis=0)

def _gscan_vec(carry,x):
    QQ,qq = carry
    rr = jnp.conj(QQ).T @ qq
    return (QQ,qq - QQ @ rr),rr

def gram_schmidt_serial(QQ,qq,itmax=2):
    qq,hh = scan(_gscan,init=qq,xs=QQ.T)
    for i in range(itmax-1):
        qq,h_new = scan(_gscan,init=qq,xs=QQ.T)
        hh = hh + h_new
    return qq,hh

def _gscan(qj,qi):
    hi = jnp.vdot(qi,qj)
    return qj - hi*qi, hi

def rayleigh_ritz(V,H,f):
    ww,yy= jnp.linalg.eig(H)
    beta = jnp.linalg.norm(f)
    resid = beta * jnp.abs(yy[-1])
    return ww,yy,resid

def krylov_restart(V,H,f,ww,yy,res,NN,Ns,Nk,matvec):
    '''
    Reduce a Krylov decomposition to Schur form, reorders and truncates
    the Krylov-Schur decomposition to include only the Ns Ritz pairs with
    the lowest residuals, and then re-extends the subspace back out to Nk.
    '''
    # backwards Schur decomp (JAX's Schur decomposition is CPU-only, but we
    # already have the eigenvectors from the Rayleigh-Ritz calculation)
    Q = cast_dtype(jnp.linalg.qr(yy)[0],H)
    T = jnp.conj(Q).T @ H @ Q

    # reorder w/increasing residual
    order = jnp.argsort(jnp.abs(res))
    Q,T,locs = givens_sort(Q,T,order)

    # chop chop
    Vw= dynamic_slice_in_dim(V @ Q,start_index=0,slice_size=Ns,axis=1)
    Tw= dynamic_slice_in_dim(T,start_index=0,slice_size=Ns,axis=1)
    Tw= dynamic_slice_in_dim(Tw,start_index=0,slice_size=Ns,axis=0)

    # re-extend the subspace:
    V,H,f = krylov_subspace(matvec,NN,v0=Vw,h0=Tw,Nk=Nk)

    # recompute the eigenvectors:
    ww,yy,new_res = rayleigh_ritz(V,H,f)
    return V,H,f,ww,yy,new_res

