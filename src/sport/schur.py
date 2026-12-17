# Module: schur
# Purpose: functions for computing the Schur decomposition of a Hessenberg
#          matrix. Not performant (only the givens rotations are used in SPORT)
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
from jax.lax import scan,select,cond,dynamic_slice,dynamic_slice_in_dim
from functools import partial
from typing import Union

eps = jnp.finfo(jnp.complex128).eps
tiny= jnp.finfo(jnp.complex128).tiny

def schur_callback(H):
    N = H.shape[0]
    dtype = H.dtype
    shape = jax.ShapeDtypeStruct((N,N),dtype)
    return jax.pure_callback(jax.lax.linalg.schur,(shape,shape),H)

def evalschur(H):
    ww,vv = jnp.linalg.eig(H)
    Q,_ = jnp.linalg.qr(vv)
    T = jnp.conj(Q).T @ H @ Q
    return Q,T

def hesschur(H: jax.Array):
    '''
    Computes a Schur decomposition H = Q^H @ T @ Q for an input Hessenberg
    matrix H using an implicitly shifted QR algorithm [1,2]. Slower than
    the pure callback to JAX's (CPU-only) Schur decomp, but differentiable

    Args:
        H       complex-valued matrix in Hessenberg form
    Returns
        Q       orthogonal matrix built from excessive applications of
                successive Givens rotations
        T       upper triangular matrix w/eigenvalues of H on its diagonal
        err     norm of the subdiagonals of T

    [1] J. G. F. Francis. 1961, The Computer Journal, 4, 265–271,
    https://doi.org/10.1093/comjnl/4.3.265
    [2] J. G. F. Francis. 1962, The Computer Journal, 4, 332–345,
    https://doi.org/10.1093/comjnl/4.4.332
    '''
    N = H.shape[0]
    I = jnp.eye(N,dtype=jnp.complex128)

    def body(carry,x):

        err = carry[-1]

        def decoy(carry):
            return carry,err

        def true_body(carry):
            (Q,T,top,bot,itr),err = _hesschur_scan(carry[:-1],None)
            return (Q,T,top,bot,itr,err),err

        return cond(err > eps,true_body,decoy,carry)

    (Q,T,top,bot,itr,_),err = scan(body,init=(I,H,0,N-1,0,100.),length=10*N)
    return Q,T,err

def _hesschur_scan(carry,x):
    Q,H,top,bot,itr = carry
    H,top,bot,itr = _convergence_check(H,top,bot,itr)
    mu = _implicit_shift(H,top,bot,itr)
    Qn,Hn = _qr_loop(Q,H,mu,top,bot)
    err = jnp.linalg.norm(jnp.diagonal(Hn,offset=-1))
    return (Qn,Hn,top,bot,itr),err

def _convergence_check(H,top,bot,itr,eps=eps,tiny=tiny):

    N = H.shape[0]
    diags = jnp.diagonal(H)
    diag_scale= jnp.abs(diags[:-1]) + jnp.abs(diags[1:])

    # un-converged indices in sub-diagonal are set to 2*N so that
    # they are OOB dropped when calling H = H.at[c,c-1].set(0)
    subdiags = jnp.diagonal(H,offset=-1)
    converged = jnp.where(
        jnp.abs(subdiags)<=jnp.maximum(eps * diag_scale,tiny),
        jnp.arange(1,N),
        jnp.ones(N-1,dtype=jnp.int64)*2*N,
    )
    new_H = H.at[converged,converged-1].set(0. + 0.j)

    # new bot always set as the lowest entry that is not yet converged
    lowest_uncv = jnp.argmax(jnp.where(converged==2*N,jnp.arange(N-1),-1))+1
    new_bot = jnp.maximum(lowest_uncv,1)

    # new top is set to highest entry (lowest index) that is converged, *if*
    # we are deflating and highest_conv is interior to the active block.
    highest_conv = jnp.argmin(converged) + 1
    deflating = jnp.logical_and(highest_conv < bot,jnp.any(converged<2*N))
    new_top = select(
        deflating,
        select(highest_conv - 1==new_bot,top,highest_conv),
        top,
    )
    new_top = jnp.minimum(new_top,N-2)

    same_bounds = jnp.logical_and(new_bot==bot,new_top==top)
    new_itr = select(same_bounds,itr+1,0)

    return new_H, new_top, new_bot, new_itr

def _implicit_shift(H,top,bot,itr):

    subH = dynamic_slice_in_dim(
        dynamic_slice_in_dim(
            H,bot-1,2,0,
        ),bot-1,2,1,
    )

    mu = _closest_eval(subH)

    abberant = select(
        itr%20==10,
        H[top+1,top+1] + 0.75 * jnp.abs(H[top+1,top]),
        H[bot,bot] + 0.75 * jnp.abs(H[bot,bot-1]),
    )
    mu = select(jnp.logical_and(itr%10==0,itr>0),abberant,mu)
    return mu

def _closest_eval(M):
    a,b = M[0]
    c,d = M[1]
    trc = a + d
    det = a*d - b*c
    sqrtd = jnp.sqrt(trc**2 - 4*det)
    ev1 = (trc - sqrtd) / 2.
    ev2 = (trc + sqrtd) / 2.
    return select(jnp.abs(d - ev1) < jnp.abs(d - ev2), ev1, ev2)

def _qr_loop(Q,H,mu,top,bot):

    N = H.shape[0]
    c0,s0 = givens_coeff(H.at[top,top].subtract(mu),top,top)

    def body(carry,i):

        def decoy(carry,i):
            return carry,None

        def true_body(carry,i):
            Q,H,cc,ss = carry

            Hn = givens_left(H,i,cc,ss,jnp.maximum(i-1,top),N)
            Hn = givens_right(Hn,i,cc,ss,0,jnp.minimum(i+3,bot+1))
            Qn = givens_right(Q,i,cc,ss,0,N)

            # coeffs for the next iteration (not this one)
            ccn,ssn = givens_coeff(Hn,i+1,i)
            return (Qn,Hn,ccn,ssn),None

        active_check = jnp.logical_and(i<bot,i>=top)
        return cond(active_check,true_body,decoy,carry,i)

    (Qn,Hn,_,_),_ = scan(body,init=(Q,H,c0,s0),xs=jnp.arange(N-1))
    return Qn,Hn

############################################################################
########################################################### Givens rotations
############################################################################

def givens_coeff(A,i,j):
    '''
    Computes the coefficients required to apply a Givens rotation [1] that
    zeros out the (i+1,i) entry in the in input (complex-valued) matrix. the
    the rotation matrix associated with the output coeffs cth,sth is

       [[cth,            sth],
        [-jnp.conj(sth), cth]]

    Args:
        A       [M,N]-shaped array, dtype=jnp.complex128
        i       starting row for size 2 column slice
        j       column of slice
    Returns:
        cth     diagonal coeff for rotation (jnp.float64)
        sth     off-diagonal coeff for rotation (jnp.complex128)

    [1] https://en.wikipedia.org/wiki/Givens_rotation
    '''
    x1,x2 = dynamic_slice(A[:,j],start_indices=(i,),slice_sizes=(2,))

    rr = jnp.sqrt(jnp.abs(x1)**2 + jnp.abs(x2)**2)
    cth= select(
        x2==0.+0.j, 1.+0.j,
        select(x1==0.+0.j, 0.+0.j,x1/rr),
    )
    sth= select(
        x2==0.+0.j, 0.+0.j,
        select(x1==0.+0.j, jnp.sign(jnp.conj(x2)),x2/rr),
    )
    return cth,sth

def givens_sort(Q,T,origins):
    '''
    Iteratively applies Givens rotations for adjacent swaps to sort entries
    along the diagonal of an upper diagonal matrix
    '''
    N = T.shape[0]
    locs = jnp.arange(N) # locs[orig] gives current loc, while origins[i] gives original loc

    def body(carry,i):
        Q,T,locs = carry

        orig_idx = origins[i] # original location on diagonal of T
        iloc = locs[orig_idx] # current location on diagonal of T
        Qn,Tn,dloc = _givens_move_left(Q,T,iloc,i)

        nloc = locs.at[orig_idx].set(dloc)
        nloc = select(
            jnp.arange(N)<=iloc,
            select(
                (dloc<=nloc) * (jnp.arange(N)<orig_idx),
                nloc + 1,
                nloc,
            ),
            locs,
        )
        return (Qn,Tn,nloc),None

    (Qn,Tn,locs),_ = scan(body,init=(Q,T,locs),xs=jnp.arange(N))
    return Qn,Tn,locs

def _givens_move_left(Q,T,isrc,idst):

    def body(carry,i):
        def decoy(c):
            return c
        def true(c):
            Q,T,loc = c
            Qn,Tn = givens_swap_adjacent(Q,T,loc-1)
            return (Qn,Tn,loc-1)
        return cond(carry[-1]>idst,true,decoy,carry),None

    (Qn,Tn,loc),_ = scan(body,init=(Q,T,isrc),length=T.shape[0])
    return Qn,Tn,loc

def givens_swap_adjacent(Q,T,i):
    '''
    Applies Givens rotations to swap adjacent diagonal entries in an upper
    diagonal matrix, accumulating the rotations in orthogonal matrix Q
    '''
    diags = jnp.diagonal(T)
    d1,d2 = dynamic_slice(diags,start_indices=(i,),slice_sizes=(2,))
    ud = jnp.diagonal(T,offset=1)[i]

    dd = d1 - d2
    tt = dd / ud
    dnm= jnp.sqrt(1. + jnp.abs(tt)**2)
    alt= 1./jnp.sqrt(2.)
    cth= jnp.conj(jnp.where(jnp.abs(dd)<tiny,alt,1./dnm))
    sth= -jnp.where(jnp.abs(dd)<tiny,alt,tt/dnm)

    N = T.shape[0]
    Tn = givens_left(T,i,cth,sth,0,N)
    Tn = givens_right(Tn,i,cth,sth,0,N)
    Tn = Tn.at[i+1,i].set(0.)

    Qn = givens_right(Q,i,cth,sth,0,N)
    return Qn,Tn

def givens_left(A,i,cth,sth,cstrt,cstop):
    '''
    Applies Givens rotation on the left, allowing for the identification of
    excluded columns for the purpose of deflation
    '''
    # TODO: improve speed by avoiding memcpy's here (somehow)?
    M = A.shape[1]
    cols = jnp.arange(M)
    oob = jnp.logical_or(cols<cstrt,cols>=cstop)

    GA = A.at[i].set(
        select(oob,A[i],jnp.conj(cth) * A[i] + jnp.conj(sth) * A[i+1]),
    )
    return GA.at[i+1].set(
        select(oob,A[i+1],-sth * A[i] + cth * A[i+1]),
    )

def givens_right(A,i,cth,sth,rstrt,rstop):
    '''
    Applies Givens rotation on the right, allowing for the identification of
    excluded rows for the purpose of deflation
    '''
    N = A.shape[0]
    rows = jnp.arange(N)
    oob = jnp.logical_or(rows<rstrt,rows>=rstop)

    AGs = A.at[:,i].set(
        select(oob,A[:,i],cth * A[:,i] + sth * A[:,i+1]),
    )
    return AGs.at[:,i+1].set(
        select(
            oob,A[:,i+1],-jnp.conj(sth) * A[:,i] + jnp.conj(cth) * A[:,i+1],
        ),
    )

# test of un-shifted QR iteration (very slow)

def hesschur_unshifted(H: jax.Array):
    '''
    Computes a Schur decomposition H = Q^H @ T @ Q for an input Hessenberg
    matrix H using the QR algorithm [1] with Givens rotation [2].

    Args:
        H       complex-valued matrix in Hessenberg form
    Returns
        Q       orthogonal matrix built from excessive applications of
                successive Givens rotations
        T       upper triangular matrix w/eigenvalues of H on its diagonal

    [1] https://en.wikipedia.org/wiki/QR_algorithm
    [2] https://en.wikipedia.org/wiki/Givens_rotation
    '''
    N = H.shape[0]
    itrs = 2*N**2
    T_body = partial(_hesschur_scan,N=N)
    T,(err,cth,sth) = scan(T_body,init=H,length=itrs)

    def Q_body(Q,i):
        return Q_mult_left(Q,cth[i],sth[i]),None
    II= jnp.eye(N,dtype=jnp.complex128)
    Q,_ = scan(Q_body,II,xs=jnp.arange(itrs))
    return Q,T,err

def _hesschur_unshifted_scan(H,x,N):
    '''
    Inner loop of hesschur. Computes a QR decomposition of input Hessenberg
    matrix H by applying Givens rotations to zero out the sub-diagonal, then
    re-applies the Givens rotations on the right to produce another Hessenberg
    that is similar to the input one, but has slightly smaller amplitude
    sub-diagonal entries.
    '''
    def fwd_body(H,i):
        cc,ss = givens_coeff(H,i,i)
        return givens_left(H,i,cc,ss),(cc,ss)
    xs = jnp.arange(N-1)
    R,(cth,sth) = scan(fwd_body,init=H,xs=xs)

    def bwd_body(H,i):
        return givens_right(H,i,cth[i],sth[i]),None
    Hn,_ = scan(bwd_body,init=R,xs=xs)
    err= jnp.linalg.norm(jnp.diagonal(Hn,offset=-1))
    return Hn,(err,cth,sth)

def Q_mult_left(A,cth,sth):
    def body(a,i):
        return givens_left(a,i,cth[i],sth[i]),None
    return scan(body,A,xs=jnp.arange(A.shape[0]-1))[0]
