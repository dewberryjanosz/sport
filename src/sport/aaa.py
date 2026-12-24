# Module: aaa
# Purpose: AAA functional approximation
# Copyright (C) 2026 Janosz Dewberry
#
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
#
###############################################################################
# The routines in this module adapt logic used in the chebfun codebase
# (https://github.com/chebfun/chebfun). The chebfun license is included below:
#
# Copyright (c) 2017, The Chancellor, Masters and Scholars of the University
# of Oxford, and the Chebfun Developers. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#     * Redistributions of source code must retain the above copyright
#       notice, this list of conditions and the following disclaimer.
#     * Redistributions in binary form must reproduce the above copyright
#       notice, this list of conditions and the following disclaimer in the
#       documentation and/or other materials provided with the distribution.
#     * Neither the name of the University of Oxford nor the names of its 
#       contributors may be used to endorse or promote products derived from 
#       this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR 
# ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
# (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
# ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import jax.numpy as jnp
import numpy as np
import warnings
from jax import jit,vmap,ShapeDtypeStruct,pure_callback,devices
from jax.lax import cond,scan,select
from jax.lax.linalg import svd,SvdAlgorithm
from jax.tree_util import register_pytree_node_class
from jax.random import PRNGKey,normal
from jax.scipy.linalg import solve_triangular
from functools import partial
from scipy.linalg import eigvals as eigvals_scipy,null_space

@register_pytree_node_class
class aaaProx:
    '''
    global aaa function approximator
    '''
    def __init__(self,zz,ff,zj,wj,fj,dfj,pol,res,zer,mxe,jdx):

        self.zz = zz
        self.ff = ff
        self.zj = zj
        self.wj = wj
        self.fj = fj
        self.dfj= dfj
        self.pol= pol
        self.res= res
        self.zer= zer
        self.mxe= mxe
        self.jdx= jdx

    def __init_subclass__(cls,**kwargs):
        super().__init_subclass__(**kwargs)
        register_pytree_node_class(cls)

    def tree_flatten(self):
        children = (
            self.zz,self.ff,self.zj,self.wj,self.fj,self.dfj,
            self.pol,self.res,self.zer,self.mxe,self.jdx,
        )
        return (children,{})

    @classmethod
    def tree_unflatten(cls,aux_data,children):
        return cls(*children, **aux_data)

    def eval(self,zn):
        return aaa_eval(self.zj,self.wj,self.fj,zn,self.jdx)

    def diff(self,zn):
        return aaa_diff(self.zj,self.wj,self.fj,self.dfj,zn,self.jdx)

    def batch_eval(self,zn,axis,out_axis=0):
        return vmap(aaa_eval,in_axes=(0,0,0,axis,0),out_axes=out_axis)(
            self.zj,self.wj,self.fj,zn,self.jdx,
        )

    def batch_diff(self,zn,axis,out_axis=0):
        return vmap(aaa_diff,in_axes=(0,0,0,0,axis,0),out_axes=out_axis)(
            self.zj,self.wj,self.fj,self.dfj,zn,self.jdx
        )

class maprox(aaaProx):
    '''
    extension of aaaProx for multiple var data ('f0') approximated off of
    the same input grid ('z0'), and specified by axes stored in 'vax'. Build
    functions should use build_batch_aaa, and additionally specify z0,f0,
    vax,mdat
    '''
    def __init__(self,zz,ff,zj,wj,fj,dfj,pol,res,zer,mxe,jdx,z0,f0,cst,vax):
        super().__init__(zz,ff,zj,wj,fj,dfj,pol,res,zer,mxe,jdx)
        self.z0 = z0
        self.f0 = f0
        self.cst = cst
        self.vax = vax

    def tree_flatten(self):
        children,_ = super().tree_flatten()
        children = (*children,self.z0,self.f0,self.cst)
        aux_data = {'vax':self.vax}
        return (children,aux_data)

    def z2v(self,z,var):
        axv = self.vax[var]
        return aaa_eval(
            zj = self.zj[axv],
            wj = self.wj[axv],
            fj = self.fj[axv],
            jdx= self.jdx[axv],
            zn = z,
        ).reshape(z.shape)

    def z2dv(self,z,var):
        axv = self.vax[var]
        return aaa_diff(
            zj = self.zj[axv],
            wj = self.wj[axv],
            fj = self.fj[axv],
            dfj= self.dfj[axv],
            jdx= self.jdx[axv],
            zn = z,
        ).reshape(z.shape)

    def z2v_lat(self,z,var,axl):
        return vmap(self.z2v,in_axes=(axl,None),out_axes=axl)(z,var)

    def z2dv_lat(self,z,var,axl):
        return vmap(self.z2dv,in_axes=(axl,None),out_axes=axl)(z,var)

def aaa_eval(zj,wj,fj,zn,jdx):

    znf= zn.flatten()
    dz = znf[:,None] - zj[None,:]
    CC = jnp.where(dz==0,0,1./dz) # overlaps corrected below
    nn = CC @ (wj * fj)
    dd = CC @ wj
    rr = nn/dd

    # oob dropping to the rescue
    bi,ai = jnp.where(
        (dz * jnp.where(jdx,1.,jnp.nan)[None,:])==0,
        size=dz.size,fill_value=2*dz.size,
    )
    return rr.at[bi].set(fj[ai]).reshape(zn.shape)

def aaa_eval_np(zj,wj,fj,zn):

    znf = zn.flatten()
    ai,bi = np.intersect1d(zj,znf,return_indices=True)[-2:]
    ci = np.delete(np.arange(znf.size),bi)

    dz = (znf[ci][:,None] - zj[None,:])
    warnings.simplefilter('ignore')
    CC = np.where(dz==0,0,1./dz)
    warnings.simplefilter('default')
    nn = CC @ (wj * fj)
    dd = CC @ wj

    rr = np.zeros_like(znf)
    rr[ci] = nn/dd
    rr[bi] = fj[ai]

    return rr.reshape(zn.shape)

def aaa_diff(zj,wj,fj,dfj,zn,jdx):

    znf= zn.flatten()
    dz = znf[:,None] - zj[None,:] 
    CC = jnp.where(dz==0,0,1./dz)
    nn = CC @ (wj * fj)
    dd = CC @ wj
    rr = nn/dd
    rp =((rr[:,None] - fj[None,:])*CC**2) @ wj / dd

    bi,ai = jnp.where(
        (dz * jnp.where(jdx,1.,jnp.nan)[None,:])==0,
        size=dz.size,fill_value=2*dz.size,
    )
    return rp.at[bi].set(dfj[ai]).reshape(zn.shape)

############################################################################
# native JAX functions for building aaa pytrees
############################################################################

# @jit(static_argnames=('itmax',))
def build_aaa(
    ff: 'jnp.ndarray',
    zz: 'jnp.ndarray',
    rtol: 'jnp.float64'=1e-13,
    ctol: 'jnp.float64'=1e-13,
    itmax: 'jnp.int64'=20,
    **kwargs,
) -> aaaProx:

    ff = ff.flatten()
    zz = zz.flatten()
    itmax = min(zz.size,itmax)

    zj,wj,fj,mxe,itr,ii,jj,jdx = _scan_aaa_wghts(ff,zz,rtol,itmax)
    # zj,wj,fj,mxe,itr,ii,jj,jdx = _compute_aaa_wghts(ff,zz,rtol,itmax)

    zj,wj,fj,ii,jj,jdx,pol,res,zer = _cleanup(zj,wj,fj,zz,ff,ii,jj,jdx,ctol,itmax) 

    dfj =-(fj[:,None] - fj[None,:])*wj[None,:]/(zj[:,None] - zj[None,:])/wj[:,None]
    dfj = jnp.nan_to_num(dfj,posinf=0,neginf=0,nan=0)
    dfj = jnp.sum(dfj,axis=1)

    return aaaProx(zz,ff,zj,wj,fj,dfj,pol,res,zer,mxe,jdx)

# @jit(static_argnames=('itmax','batch_axes'))
def build_batch_aaa(
    ffb: 'jnp.ndarray',
    zzb: 'jnp.ndarray',
    batch_axes: 'tuple',
    rtol: 'jnp.float64'=1e-13,
    ctol: 'jnp.float64'=1e-13,
    itmax: 'jnp.int64'=20,
    **kwargs,
) -> aaaProx:

    return vmap(
        partial(build_aaa,rtol=rtol,ctol=ctol,itmax=itmax),
        in_axes=batch_axes,
    )(ffb,zzb)

############################################################################
# native JAX weight calculations:
############################################################################

def _scan_aaa_wghts(ff,zz,rtol=1e-13,itmax=100):

    Ns = zz.size

    # carried quantities:
    atol = jnp.mean(abs(ff))*rtol
    ii = jnp.arange(Ns)
    jj = jnp.ones(itmax,dtype=jnp.int64) * 2 * Ns # all oob for .at calls
    zj = jnp.zeros(itmax,dtype=ff.dtype)
    wj = jnp.zeros(itmax,dtype=ff.dtype)
    fj = jnp.zeros(itmax,dtype=ff.dtype)
    init = (0,zj,wj,fj,ii,jj,zz,ff,ff)

    def body(carry,x):

        mxe = jnp.amax(jnp.abs(carry[-1]))
        active_check = (mxe>atol)

        return cond(active_check,_scan_wght_body,_decoy,carry),mxe

    (itr,zj,wj,fj,ii,jj,zz,ff,res),mxe = scan(body,init,xs=None,length=itmax)
    jdx = jnp.where(jnp.arange(itmax)>=itr,0,1).at[0].set(1)
    return zj,wj,fj,mxe,itr,ii,jj,jdx

def _decoy(carry):
    return carry

def _scan_wght_body(carry):

    itr,zj,wj,fj,ii,jj,zz,ff,res  = carry

    # changing a mask dynamically between loops is incompatible with jit,
    # so here the entries in res that have already been added are just
    # zeroed out; the remaining out of bounds entries in jn have no effect
    jn = ii[jnp.argmax(abs(res.at[jj].set(0)))]

    zj = zj.at[itr].set(zz[jn])
    fj = fj.at[itr].set(ff[jn])
    jj = jj.at[itr].set(jn)
    ii = ii.at[jn].set(2*ii.size)

    # we can't make dynamically shaped Cauchy and Loewner matrices inside
    # a call to jax.lax.scan, but we can make padded (out to itmax)
    # versions with the same singular values and vectors
    rows = jnp.where(ii<ii.size,1,0)
    cols = jnp.where(jj<ii.size,1,0)
    CC = rows[:,None] * cols[None,:] \
        *jnp.nan_to_num(
            1./(zz[:,None] - zj[None,:]),
            posinf=0,neginf=0,
    )
    AA = jnp.array(CC * (ff[:,None] - fj[None,:]),dtype=ff.dtype)

    # _compute_wj uses a direct SVD that is reliable but slow (it
    # sure would be nice if JAX supported subset_by_index on CPU and
    # GPU, as well as TPU...). Inverse power iteration can be faster
    # (particularly for larger values of itmax), but is less reliable 
    wj = select(
        jnp.all(AA==0),
        wj.at[itr].set(1.),
        _compute_wj(AA),# _power_wj(AA,active=cols),
    )

    nn = CC @ (wj * fj)
    dd = CC @ wj # these will equal zero at pts already chosen
    rr = jnp.where(jnp.isinf(dd) + (dd==0),ff,nn/dd)
    res= ff - rr
    return (itr+1,zj,wj,fj,ii,jj,zz,ff,res)

def _compute_wj(A):

    # default jnp.linalg.svd can fail on CPU backend from ill-conditioned A
    _,s,V = svd(A,full_matrices=False,compute_uv=True,algorithm=SvdAlgorithm.QR)
    
    # apply any row/column masks in A to s and V (necessary for algorithm=QR) 
    rmask = jnp.any(A!=0,axis=1)
    cmask = jnp.any(A!=0,axis=0)
    V = jnp.where(cmask[None,:],V,0.)
    rank = jnp.minimum(jnp.sum(rmask),jnp.sum(cmask))
    s = jnp.where(jnp.arange(s.shape[0])<rank,s,0.)

    # let the jnp.where contortions commence. 
    smin= jnp.amin(jnp.where(s==0,jnp.inf,s))
    sfilter = jnp.where(s==smin,1,0)
    Nm = jnp.sum(sfilter)
    sfilter = jnp.tile(sfilter,s.size).reshape(V.shape).T
    return jnp.sum(jnp.where(sfilter,jnp.conj(V),0),axis=0)/jnp.sqrt(Nm)

def _power_wj(A,active,n_iter=4,key=PRNGKey(0)):

    _,R = jnp.linalg.qr(A)

    # add decoy eigenvalues equal to 1 on the inactive diagonals
    R = R + jnp.diag(jnp.where(active==1,0,1))

    def powerstep(w,_):
        # solve (R^T R) w_new = w in steps to avoid squaring condition num.
        tmp = solve_triangular(R,w,lower=False,trans='T')
        w = solve_triangular(R,tmp,lower=False) * active
        return w / jnp.linalg.norm(w),None

    w0 = normal(key,(R.shape[1],),dtype=A.dtype) * active
    w0 = w0/jnp.linalg.norm(w0)
    return -scan(powerstep,w0,None,length=n_iter)[0]

def _compute_aaa_wghts(ff,zz,rtol=1e-13,itmax=20):
    '''
    Test approach using standard Python for-loops, rather than jax.lax.scan,
    so that early Loewner matrices don't need to be padded. Marginally 
    faster runtimes, but the compile times are interminable. 
    '''
    Ns = zz.size

    # carried quantities:
    atol = jnp.mean(abs(ff))*rtol
    ii = jnp.arange(Ns)
    jj = jnp.ones(itmax,dtype=jnp.int64) * 2 * Ns # all oob for .at calls
    zj = jnp.zeros(itmax,dtype=ff.dtype)
    wj = jnp.zeros(itmax,dtype=ff.dtype)
    fj = jnp.zeros(itmax,dtype=ff.dtype)
    res= ff
    mxe= jnp.zeros(itmax,dtype=ff.dtype)
    carry = (0,zj,wj,fj,ii,jj,zz,ff,ff,mxe)

    for i in range(itmax):

        active_check = jnp.logical_or(i==0,carry[-1][i-1]>atol)
        active_fun = partial(_for_wght_body,itr=i,itmax=itmax)
        carry = cond(active_check,active_fun,_decoy,carry)

    (itr,zj,wj,fj,ii,jj,zz,ff,res,mxe) = carry
    jdx = jnp.where(jnp.arange(itmax)>=itr,0,1)
    return zj,wj,fj,mxe,itr,ii,jj,jdx

def _for_wght_body(carry,itr,itmax):

    ic,zj,wj,fj,ii,jj,zz,ff,res,mxe = carry
    jn = ii[jnp.argmax(abs(res.at[jj].set(0)))]

    zj = zj.at[itr].set(zz[jn])
    fj = fj.at[itr].set(ff[jn])
    jj = jj.at[itr].set(jn)
    ii = ii.at[jn].set(2*ii.size)

    rows = jnp.where(ii<ii.size,1,0)
    CC = rows[:,None] * jnp.nan_to_num(
            1./(zz[:,None] - zj[None,:itr+1]),posinf=0,neginf=0,
    )
    AA = jnp.array(CC * (ff[:,None] - fj[None,:itr+1]))
    wj = jnp.pad(_compute_wj(AA),pad_width=((0,itmax-itr-1)))
    # wj = jnp.pad(_power_wj(AA,jnp.ones(itr)),pad_width=((0,itmax-itr-1)))

    nn = CC @ (wj * fj)[:itr+1]
    dd = CC @ wj[:itr+1] 
    rr = jnp.where(jnp.isinf(dd) + (dd==0),ff,nn/dd)
    res= ff - rr
    mxe= mxe.at[itr].set(jnp.amax(jnp.abs(res)))
    return (ic+1,zj,wj,fj,ii,jj,zz,ff,res,mxe)

############################################################################
# native JAX weight cleanup and pole/residue/zero calculation
############################################################################

def _cleanup(zj,wj,fj,zz,ff,ii,jj,jdx,tol=1e-13,itmax=100):

    # dummies passed for pol,res,zer to avoid unneeded calculations
    tmp = jnp.zeros(itmax+1,dtype=jnp.complex128)
    tmpf= jnp.zeros(itmax+1,dtype=jnp.int64)
    idx = jnp.arange(zz.size)
    init= (0,tmpf,jdx,tmp,tmp,tmp,zz,ff,zj,wj,fj,ii,jj)
    Ns = zz.size

    def body(carry,x):

        itr,zr,jdx = carry[:3]
        active_check = jnp.logical_or(
            itr==0,jnp.logical_and(jnp.sum(jdx)>0,jnp.sum(zr)>0),
        )

        def decoy(carry):
            return carry

        def true(carry):
            itr,zr,jdx,pol,res,zer,zz,ff,zj,wj,fj,ii,jj = carry 

            pol,res,zer = _polres(zj,wj,fj,jdx)
            fa = jnp.where(ii<zz.size,ff,0)
            lfa= jnp.nan_to_num(jnp.log(abs(fa)),posinf=0,neginf=0,nan=0)
            mF = jnp.exp(jnp.sum(lfa)/jnp.count_nonzero(lfa))
            dZ = jnp.min(jnp.abs(pol[:,None] - zz[None,:]),axis=1)
            zr = jnp.where(abs(jnp.nan_to_num(res,nan=0))/dZ<tol * mF,1,0)
            zr = jnp.where(jnp.abs(pol)>1e5,0,zr) # leave the infinite poles

            # find indices of support pts closest to bad poles, and put 
            # 2*itmax (out of bounds) everywhere else
            active_zj = jnp.where(jdx,zj,jnp.inf)
            pole_dist = jnp.argmin(abs(pol[:,None] - active_zj[None,:]),axis=1)
            bad_jdx_loc = jnp.where(zr,pole_dist,itmax*2)

            # -> update mask for columns in the Loewner matrix, and indicator
            jj = jj.at[bad_jdx_loc].set(2*zz.size)
            jdx = jdx.at[bad_jdx_loc].set(0)

            # (corresponding rows from zz/ff should already be excluded by ii,
            # since they were added during the initial weight calculation)
            rows = jnp.where(ii<zz.size,1,0)
            cols = jnp.where(jj<zz.size,1,0)
            CC = rows[:,None] * cols[None,:] \
                *jnp.nan_to_num(1./(zz[:,None] - zj[None,:]))
            AA = jnp.array(CC * (ff[:,None] - fj[None,:]))

            wj = select(
                jnp.all(AA==0),
                wj.at[itr].set(1.),
                _compute_wj(AA),#_power_wj(AA,active=cols),#
            )
            return (itr+1,zr,jdx,pol,res,zer,zz,ff,zj,wj,fj,ii,jj)

        return cond(active_check,true,decoy,carry),None

    final,_ = scan(body,init,xs=None,length=itmax)
    itr,zr,jdx,pol,res,zer,zz,ff,zj,wj,fj,ii,jj = final
    return zj,wj,fj,ii,jj,jdx,pol,res,zer

def _polres(zj,wj,fj,idx):

    # seeded with huge negative eigenvalues to be easily identified after:
    P = jnp.diag(jnp.r_[[0],jnp.where(idx,zj,-1e30)])
    P = P.at[0,1:].set(wj)
    P = P.at[1:,0].set(jnp.where(idx,1,0))
    B = jnp.diag(jnp.r_[[0],jnp.ones_like(zj)])
    poles = _reig(P)#,B)

    resid = jnp.sum((wj*fj)[:,None]/(poles[None,:] - zj[:,None]),axis=0) \
          / jnp.sum(wj[:,None]/(poles[None,:] - zj[:,None])**2,axis=0)

    P = P.at[0,1:].set(wj*fj)
    zeros = _reig(P)#,B)
    return poles,resid,zeros

def _ieig(A):
    '''
    An attempt to get around JAX's lack of a native generalized eigenvalue
    solver. Works in some cases, but struggles when ML is poorly conditioned
    (which appears to be the case for converged aaa weights)
    '''
    V = jnp.linalg.qr(A[0,1:][:,None],mode='complete')[0][:,1:]
    W = jnp.linalg.qr(A[1:,0][:,None],mode='complete')[0][:,1:]
    ML= W.T @ V # usually poorly conditioned
    MR= W.T @ A[1:,1:] @ V
    M = jnp.linalg.solve(ML,MR)
    return jnp.linalg.eigvals(M) 

def _reig(A,eps=jnp.finfo(jnp.float64).eps,tol=1e3):
    '''
    Alternative regularization of the zero-point in the otherwise identity 
    RHS matrix (B). Seems to work pretty well for eps set to float 
    tolerance. 
    '''
    B = jnp.eye(A.shape[0]).at[0,0].set(eps)
    M = jnp.linalg.solve(B,A)
    lm= jnp.linalg.eigvals(M)
    return jnp.where(abs(lm.imag/lm.real)<tol,lm,jnp.inf)

def _seig(A,B):
    '''
    Desperate callback to scipy's eigvals. Similar runtime to reig, and
    probably more accurate, but not differentiable
    '''
    shape = ShapeDtypeStruct((A.shape[0],),jnp.complex128)
    return pure_callback(eigvals_scipy,shape,A,B,vmap_method="sequential")

############################################################################
################################# numpy implementations (not differentiable)
############################################################################

def build_aaa_np(
    ff: 'Callable | np.ndarray',
    zz: 'None | np.ndarray'=None,
    DD: 'None | Tuple'=None,
    rtol: 'np.float64'=1e-13,
    ctol: 'np.float64'=1e-13,
    itmax: 'np.int64'=100,
    device=devices()[0],
    dtp=jnp.float64,
    **kwargs,
) -> aaaProx:

    ff,zz,zj,wj,fj,dfj,pol,res,zer,mxe = aaa_wghts_np(
        ff,zz,DD,rtol,ctol,itmax,**kwargs,
    )
    # mxe isn't modified during cleanup, so this just records final error
    mxe = np.array([mxe[-1]]*len(zj))
    jdx = np.array(mxe!=0,dtype=np.int64)

    jdx= np.ones(zj.size)
    pad= itmax - zj.size
    zj = np.pad(zj, (0,pad))
    wj = np.pad(wj, (0,pad))
    fj = np.pad(fj, (0,pad))
    dfj= np.pad(dfj,(0,pad))
    pol= np.pad(pol,(0,pad+1))
    res= np.pad(res,(0,pad+1))
    zer= np.pad(zer,(0,pad+1))
    mxe= np.pad(mxe,(0,pad))
    jdx= np.pad(jdx,(0,pad))

    zj,wj,fj,dfj,pol,res,zer,mxe,jdx = [jnp.asarray(a,device=device) \
            for a in  (zj,wj,fj,dfj,pol,res,zer,mxe,jdx)]
    return aaaProx(zz,ff,zj,wj,fj,dfj,pol,res,zer,mxe,jdx)

def batch_aaa_np(ffb,zzb,itmax=100,**kwargs):

    # align shapes
    if ffb.ndim==1: ffb = ffb[None,:]
    if zzb.ndim==1: zzb = zzb[None,:]
    ffb = ffb * np.ones_like(zzb)
    zzb = zzb * np.ones_like(ffb)

    zj,wj,fj,dfj,plj,rsj,zrj,mxj,jdx = [[] for _ in range(9)]
    for i in range(zzb.shape[0]):
        ff,zz,zi,wi,fi,dfi,pol,res,zer,mxe = aaa_wghts_np(
            ff=ffb[i],zz=zzb[i],itmax=itmax,**kwargs,
        )
        pad = itmax-len(zi)
        mxe = np.array([mxe[-1]]*len(zi))

        zj.append( np.pad(zi, (0,pad)))
        wj.append( np.pad(wi, (0,pad)))
        fj.append( np.pad(fi, (0,pad)))
        dfj.append(np.pad(dfi,(0,pad)))
        plj.append(np.pad(pol,(0,pad+1)))
        rsj.append(np.pad(res,(0,pad+1)))
        zrj.append(np.pad(zer,(0,pad+1)))
        mxj.append(np.pad(mxe,(0,pad)))
        jdx.append(np.pad(np.array(mxe!=0,dtype=np.int64),(0,pad)))

    zz,ff,zj,wj,fj,dfj,plj,rsj,zrj,mxj,jdx = [
        jnp.array(l) for l in [zzb,ffb,zj,wj,fj,dfj,plj,rsj,zrj,mxj,jdx]
    ]
    return aaaProx(zz,ff,zj,wj,fj,dfj,plj,rsj,zrj,mxj,jdx)

def aaa_wghts_np(
    ff: 'Callable | np.ndarray',
    zz: 'None | np.ndarray'=None,
    DD: 'None | Tuple'=None,
    rtol: 'np.float64'=1e-13,
    ctol: 'np.float64'=1e-13,
    itmax: 'np.int64'=1000,
    **kwargs,
):
    if zz is None:
        assert callable(ff),'ff must be a function for input zz==None'
        assert DD is not None,'domain DD must be provided if zz==None'
        zz = np.linspace(DD[0],DD[1],itmax)
    else:
        DD = (np.amin(zz),np.amax(zz))
        zz = zz.flatten()

    if callable(ff):
        ff = ff(zz,**kwargs)
    else:
        ff = ff.flatten()
        assert ff.size==zz.size,'expected ff.shape[axis]==zz.size'
    assert ff.ndim==zz.ndim,'expected 1D arrays'

    # trim:
    bad_idx = np.isinf(zz) + np.isnan(zz) + np.isinf(ff) + np.isnan(ff)
    ff = np.delete(ff,bad_idx)
    zz = np.delete(zz,bad_idx)

    zz,uid = np.unique(zz,return_index=True)
    ff = ff[uid]
    Ns = zz.size

    # init:
    atol = np.mean(abs(ff))*rtol
    jj,zj,fj= np.arange(Ns),[],[]
    res,mxe = ff,[]
    itmax = min(Ns,itmax)
    itr,conv = 0,False

    warnings.simplefilter('ignore')
    while itr<itmax:
        jn = jj[np.argmax(abs(res))]
        zj = np.r_[zj,zz[jn]]
        fj = np.r_[fj,ff[jn]]
        jj = np.delete(jj,jj==jn)
        CC = 1./(zz[jj][:,None] - zj[None,:])
        AA = (ff[jj][:,None] - fj[None,:]) * CC

        if jj.size>=itr:
            _,R = np.linalg.qr(AA)
            _,s,V = np.linalg.svd(R,full_matrices=False)
            mm = np.where(s==np.amin(s))[0]
            Nm = len(mm)
            wj = np.conj(V.T)[:,mm] @ np.ones(Nm)/np.sqrt(Nm)
        elif jj.size>=1:
            V = null_space(AA)
            Nm= V.shape[1]
            wj= V @ np.ones(Nm)/np.sqrt(Nm)
        else:
            wj = np.ones(itr)/np.sqrt(itr)

        NN = CC @ (wj * fj)
        DD = CC @ wj

        iid = np.isinf(DD)
        NN[iid] = ff[jj[iid]]
        DD[iid] = 1.

        rr = NN/DD
        res= ff[jj] - rr
        mxe.append(np.amax(abs(res)))

        if mxe[-1]<=atol: 
            conv = True
            break
        itr+=1

    zid = (wj==0)
    zj,wj,fj = [np.delete(a,zid) for a in [zj,wj,fj]]

    zj,wj,fj,pol,res,zer = cleanup_numpy(zj,wj,fj,zz,ff,ctol)

    dfj = np.nan_to_num(
        -(fj[:,None] - fj[None,:])*wj[None,:] \
        /(zj[:,None] - zj[None,:])/wj[:,None],
        posinf=0,neginf=0,nan=0,
    )
    dfj = np.sum(dfj,axis=1)
    warnings.simplefilter('default')

    return ff,zz,zj,wj,fj,dfj,pol,res,zer,mxe

def cleanup_numpy(zj,wj,fj,zz,ff,tol=1e-13):

    pol,res,zer = polres_numpy(zj,wj,fj)
    if len(ff)>0:
        lfa= np.nan_to_num(np.log(abs(ff[(ff!=0)])),posinf=0,neginf=0,nan=0)
        mF = np.exp(np.mean(lfa))
    else:
        mF = 0
    dZ = np.min(abs(pol[:,None] - zz[None,:]),axis=1)
    zr = np.where(
        (abs(np.nan_to_num(res,nan=0))/dZ < tol * mF) * np.isfinite(pol)
    )[0]

    if len(zr)==0:
        return zj,wj,fj,pol,res,zer
    else:
        ns = [np.argmin(abs(zj - p)) for p in pol[zr]]
        zj = np.delete(zj,ns)
        fj = np.delete(fj,ns)

        it = np.intersect1d(zj,zz,return_indices=True)[-1]
        ff = np.delete(ff,it)
        zz = np.delete(zz,it)

        C = 1./(zz[:,None] - zj[None,:])
        A = (ff[:,None] - fj[None,:]) * C
        _,R = np.linalg.qr(A)
        _,_,V = np.linalg.svd(R,full_matrices=False)
        wj= np.conj(V.T)[:,-1]
        return cleanup_numpy(zj,wj,fj,zz,ff,tol)

def polres_numpy(zj,wj,fj):

    m = len(wj)

    P = np.diag(np.r_[[0],zj])
    P[0,1:] = wj
    P[1:,0] = 1.
    B = np.eye(m+1)
    B[0,0] = 0
    poles = eigvals_scipy(P,B)
    poles = np.delete(poles,np.isinf(poles))

    resid = np.sum((wj*fj)[:,None]/(poles[None,:] - zj[:,None]),axis=0) \
          / np.sum(wj[:,None]/(poles[None,:] - zj[:,None])**2,axis=0)

    P[0,1:] = wj*fj
    zeros = eigvals_scipy(P,B)
    zeros = np.delete(zeros,np.isinf(zeros))
    return poles,resid,zeros
