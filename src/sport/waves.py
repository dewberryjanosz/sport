# Module: waves
# Purpose: wave solution pytrees and utilities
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
import numpy as np
from jax import vmap,jit,lax
from jax.tree_util import register_pytree_node_class,tree_map
from jax.typing import ArrayLike
from jax.sharding import SingleDeviceSharding
from typing import Union
from .lmeshes import build_lmesh,toroidal_shift,lmesh,wave_lbasis_evals,ell_effective
from .zmeshes import zmesh,glbCardZmesh,glbChebZmesh,ccf_dct
from .coordinates import sphMap
from .equilibria import axiEqm
from .array_utils import mdot
from .matrices import loc_osc_sysmat
from .coordinates import metric,metric_inverse
from .viscous import *
from .linalg import constitrid

# LaTeX snippets used for plotting
wave_vars = {
    0:['$a_\\ell$','$\\boldsymbol{\\xi}\\cdot\\hat{\\bf r}$'],
    1:['$b_\\ell$','$\\boldsymbol{\\xi}\\cdot\\hat{\\boldsymbol{\\theta}}$'],
    2:['$c_\\ell$','$\\boldsymbol{\\xi}\\cdot\\hat{\\boldsymbol{\\phi}}$'],
    3:['$\\mathcal{D}_\\ell$','$\\nabla\\cdot\\boldsymbol{\\xi}$'],
    4:['$\\Phi_\\ell$','$\\delta\\Phi$'],
}

# spectral coefficient arrays can get quite large, wave solution pytree
# leaves are pinned to host memory. A possible TODO might be to replace this
# data structure with one in which arrays are instead saved as flat lists of
# pinned arrays or numpy arrays as static metadata
device = jax.devices()[0]
host_shard = SingleDeviceSharding(device, memory_kind="pinned_host")
dev_shard  = SingleDeviceSharding(device, memory_kind="device")

@register_pytree_node_class
class waveSol:

    def __init__(self,
        cf,cfx,sg,mm,lmn,lmx,par,nrm,Ns,Nz,Nm,Nsx,Nzx,Nv=5,vid=0,sid=(3,4),
    ):

        # arrays:
        self.cf = cf    # spectral eigenfun coeffs (shape [Nw,Nv,Ns,2*Nm+1,Nz])
        self.cfx= cfx   # external potential coeffs (shape [Nw,Nsx,2*Nm+1,Nzx])
        self.sg = sg    # inertial frame frequency (shape [Nw])
        self.mm = mm    # azimuthal wavenumber (shape [Nw])
        self.lmn= lmn   # min harmonic degree for wave (shape [Nw])
        self.lmx= lmx   # max degree (<=Nm) for wave (shape [Nw])
        self.par= par   # equatorial parity of wave (shape [Nw])
        self.nrm= nrm   # wave normalization type (shape [Nw])

        # static metadata
        self.Ns = int(Ns)   # number of subdomains in interior model
        self.Nz = int(Nz)   # Chebyshev resolution in each subdomain
        self.Nm = int(Nm)   # number of latitudinal points in the half-meridian
        self.Nsx= int(Nsx)  # number of subdomains in external vacuum
        self.Nzx= int(Nzx)  # Chebyshev res in each external subdomain
        self.Nv = int(Nv)   # number of variables in solution
        self.vid= int(vid)  # base index of displacement in spectral coeffs
        self.sid= tuple([int(s) for s in sid]) # indices of scalar fields

    def tree_flatten(self):
        children = (
            self.cf,self.cfx,self.sg,
            self.mm,self.lmn,self.lmx,self.par,
            self.nrm,
        )
        aux_data = {
            'Ns':self.Ns,'Nz':self.Nz,'Nm':self.Nm,'Nsx':self.Nsx,
            'Nzx':self.Nzx,'Nv':self.Nv,'vid':self.vid,'sid':self.sid,
        }
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls,aux_data,children):
        return cls(*children, **aux_data)

def init_waveSol(zm,lm,xm):
    wave = waveSol(
        cf = jnp.empty((0,zm.Ns,lm.Nm,5,zm.Nz),dtype=jnp.complex128),
        cfx= jnp.empty((0,xm.Ns,lm.Nm,xm.Nz),dtype=jnp.complex128),
        sg = jnp.empty((0,),dtype=jnp.complex128),
        mm = jnp.empty((0,),dtype=jnp.int64),
        lmn= jnp.empty((0,),dtype=jnp.int64),
        lmx= jnp.empty((0,),dtype=jnp.int64),
        par= jnp.empty((0,),dtype=jnp.int64),
        nrm= jnp.empty((0,),dtype=jnp.int64),
        Ns=zm.Ns, Nz=zm.Nz, Nm=lm.Nm, Nsx=xm.Ns, Nzx=xm.Nz,
    )
    return tree_map(lambda x: jax.device_put(x,device=host_shard),wave)

############################################################################
############################### functions for checking solution resolvedness
############################################################################

def audit_wave_sols(
    wave: waveSol,
    cf: jnp.ndarray,
    sg: jnp.ndarray,
    zm: zmesh,
    imap: sphMap,
    eqm: axiEqm,
    par: jnp.ndarray,
    lmm: lmesh,
    jj: jnp.ndarray,
    jt: jnp.ndarray,
    Om: Union[None,float]=None,
    gm: Union[float,None]=None,
    mub: Union[float,jax.Array,None]=None,
    mus: Union[float,jax.Array,None]=None,
    incl_mask: Union[ArrayLike,None]=None,
    wtol: float=1e-5,
    stol: float=1e-3,
    otol: float=1e-3,
    ftol: float=1e-8,
):
    pad = (cf.ndim==4)
    cfp,sgp,parp = [
        jnp.array(a)[None,...] if pad else jnp.array(a) for a in [cf,sg,par]
    ]

    # are they converged numerical solutions? (mainly a concern for
    # iterative eigenmode solutions)
    resid_err = residual_err(sgp,cfp,zm,imap,eqm,lmm,jj,jt,Om,gm,mus,mub)

    # are they resolved in terms of spherical harmonics, and how large are
    # are the amplitudes of grid-scale oscillations in zeta?
    spec_err,osc_amp = spectral_error(cfp,zm)

    # are they duplicates of already computed solutions?
    if wave.sg.size!=0:
        sg = jax.device_put(wave.sg,device=dev_shard)
        mm = jax.device_put(wave.mm,device=dev_shard)
        par= jax.device_put(wave.par,device=dev_shard)
        nearest = jnp.argmin(jnp.abs(sgp[:,None] - sg[None,:]),axis=1)
        freq_dif = jnp.abs(sgp - sg[nearest])
        mm_dif = jnp.abs(lmm.mm - mm[nearest])
        par_dif = jnp.abs(parp - par[nearest])
        freq_dif = jnp.where(jnp.logical_and(mm_dif==0,par_dif==0),freq_dif,1.)
    else:
        freq_dif = jnp.ones_like(sgp)

    # combine w/any already provided mask (e.g., from krylov residual)
    if incl_mask is None: incl_mask = jnp.array([True] * sgp.size)
    incl_mask = incl_mask \
             * (resid_err<=wtol) \
             * (spec_err <=stol) \
             * (osc_amp  <=otol) \
             * (freq_dif >=ftol) \
             * (jnp.abs(sgp)>=ftol)

    return incl_mask,resid_err,spec_err,osc_amp,freq_dif

def spectral_error(cf,zm):
    if isinstance(zm,glbCardZmesh):
        ff = cf
    elif isinstance(zm,glbChebZmesh):
        ff = jnp.einsum('bij,ab...j->ab...i',zm.d0,cf)
    dfsg = jnp.sign(jnp.diff(ff.real,axis=-1))
    return vmap(_spectral_error)(cf,dfsg)

def _spectral_error(cf,dfs):

    Ns,Nz = cf.shape[0],cf.shape[-1]

    # average over zeta direction
    hamp = jnp.sum(jnp.sum(jnp.abs(cf),axis=-1),axis=-3) / Ns / Nz

    # normalize harmonic amplitudes by their maximum -> envelope of
    # harmonic coefficient amplitudes for each variable (shape [Nl,5])
    hamp = hamp / jnp.amax(hamp,axis=-2)[None,:]

    # check each subdomain, harmonic degree, and variable for grid-scale
    # oscillations in zeta-dependance
    zosc = vmap(vmap(vmap(_blockcheck)))(dfs)

    # scale by the amplitude of the harmonic envelope error, and sum over
    # subdomains
    zamp = jnp.sum(jnp.abs(zosc * hamp[None]),axis=0) / Ns

    # return maxima in harmonic truncation error and grid-scale oscillation
    # amplitudes
    return jnp.amax(hamp[-1]),jnp.amax(zamp)

def _blockcheck(dfs):
    return jnp.logical_or(
        jnp.logical_and(jnp.all(dfs[::2]==1), jnp.all(dfs[1::2]==-1)),
        jnp.logical_and(jnp.all(dfs[::2]==-1),jnp.all(dfs[1::2]==1))
    )

def residual_err(sg,cf,zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub):
    return vmap(_one_resid,in_axes=(0,0,*[None]*10))(
        sg,cf,zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub,
    )

def _one_resid(sg,cf,zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub):

    if imap is None and Om is None:
        cf = cf.reshape(zm.Ns,len(jj),5*zm.Nz)
    else:
        cf = cf.reshape(zm.Ns,len(jj)*5*zm.Nz)

    def _loc_resid(c,i):
        Ml,BL,BU = loc_osc_sysmat(i,sg,zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub)
        if imap is None:
            if Om is None:
                err = vmap(jnp.dot)(Ml,cf[i])
            else:
                err = constitrid(Ml,BL,BU) @ cf[i]
        else:
            err =  Ml @ cf[i]
        return c,err
    _,err = lax.scan(_loc_resid,init=(None,),xs=jnp.arange(zm.Ns))

    # local BCs excluded (they disagree w/global interface conditions)
    err = err.reshape((zm.Ns,jj.size,5,zm.Nz))[...,1:-1].flatten()
    return jnp.linalg.norm(err) / jnp.linalg.norm(cf)

############################################################################
################################ functions for adding solutions to a waveSol
############################################################################

def no_norm(cf,**kwargs):
    return jnp.ones(cf.shape[0])

def xi_norm(cf,zm,imap,eqm,lm,jj,jt):
    '''
    normalizes wave solutions so that int_V rho_0*(xi*.xi) dV = 1

    Inputs:
        cf      spectral coeffs for Nw waves (shape [Nw,Ns,Nl,5,Nz])
        zm      zmesh 
        imap    sphMap
        lm      lmesh corresponding to wave solutions
        jj      spheroidal indices for waves (shape [Nl])
        jt      toroidal indices for waves (shape [Nl]) 
    Outputs
        nrms    vector of normalizations for the waves (shape [Nw])
    '''
    xis = xi_vals(cf,zm,imap,lm,jj,jt)
    xidot = jnp.sum(jnp.conj(xis)*xis,axis=1)
    rhdV = eqm.rho*imap.dV
    IIs = (xidot*rhdV[None]).reshape(cf.shape[0],zm.Ns*lm.Nt*zm.Nz)
    return jnp.sqrt(jnp.abs(jnp.sum(IIs,axis=1)))

def xi_vals(cf,zm,imap,lm,jj,jt):

    YY,dY,dYt,DY,DYt = wave_lbasis_evals(lm,jj,jt)
    aa,bb,cc = jnp.moveaxis(zm.c2g(cf[:,:,:,:3],axis=-1),3,0)

    xit_sph = (
        jnp.einsum('ij,abjl->abil',dY,bb) \
      - jnp.einsum('ij,abjl->abil',DYt,cc)
    )/ imap.rrz

    xir_sph = jnp.einsum('ij,abjl->abil',YY,aa) \
            - imap.gtz*imap.rr*imap.rrz * xit_sph

    xip_sph = -1.j*(
        jnp.einsum('ij,abjl->abil',DY,bb) \
      - jnp.einsum('ij,abjl->abil',dYt,cc)
    ) / imap.rrz

    return jnp.swapaxes(jnp.array([xir_sph,xit_sph,xip_sph]),0,1)

def add_waves(
    wave: waveSol,
    cf: jnp.ndarray,
    cfx: jnp.ndarray,
    sg: jnp.ndarray,
    mm: jnp.ndarray,
    lmn: jnp.ndarray,
    lmx: jnp.ndarray,
    par: jnp.ndarray,
    nrm: jnp.ndarray,
    normfun: 'Callable'=no_norm,
    **kwargs,
) -> waveSol:

    # two usage cases: single wave (cf.ndim==4) or multi (cf.ndm==5)
    inputs = [cf,cfx,sg,mm,lmn,lmx,par,nrm]
    pad = (cf.ndim==4)
    cfp,cfxp,sgp,mmp,lmnp,lmxp,parp,nrmp = [
        jnp.array(inp)[None,...] if pad else jnp.array(inp) for inp in inputs
    ]

    nrms = normfun(cfp,**kwargs)

    Nlp = wave.Nm - cfp.shape[2]
    cfp = jnp.pad(cfp,pad_width=((0,0),(0,0),(0,Nlp),(0,0),(0,0))) \
            /jnp.expand_dims(nrms,(1,2,3,4))
    cfxp= jnp.pad(cfxp,pad_width=((0,0),(0,0),(0,Nlp),(0,0))) \
            /jnp.expand_dims(nrms,(1,2,3))

    metadata = wave.tree_flatten()[1]
    new_wave = waveSol(
        jax.device_put(cfp ,device=host_shard),
        jax.device_put(cfxp,device=host_shard),
        jax.device_put(sgp ,device=host_shard),
        jax.device_put(mmp ,device=host_shard),
        jax.device_put(lmnp,device=host_shard),
        jax.device_put(lmxp,device=host_shard),
        jax.device_put(parp,device=host_shard),
        jax.device_put(nrmp,device=host_shard),
        **metadata,
    )

    return tree_map(lambda old,new: host_concat(old,new),wave,new_wave)

def host_concat(arr1,arr2):
    # cluj to avoid JAX warning messages about performing concatenates host
    # side. Not very efficient, but it should avoid OOM by initializing
    # np.ndarray in host memory, rather than on device
    old_ax0 = arr1.shape[0]
    new_shape = (old_ax0 + arr2.shape[0],*arr1.shape[1:])
    new_arr = jax.device_put(
        np.empty(new_shape,dtype=arr1.dtype),
        device=host_shard,
    )
    new_arr = lax.dynamic_update_slice_in_dim(new_arr,arr1,0,axis=0)
    return lax.dynamic_update_slice_in_dim(new_arr,arr2,arr1.shape[0],axis=0)

def remove_wave(wave: waveSol,idx: int) -> waveSol:
    # return tree_map(lambda x: jnp.r_[x[:idx],x[idx+1:]],wave)
    return tree_map(lambda x: host_concat(x[:idx],x[idx+1:]),wave)

############################################################################
################################################ functions for sorting waves
############################################################################

def swap_indices(wave,id1,id2):
    '''
    swaps the indices of modes originally indexed by id1,id2 in wave
    '''
    def body(x):
        sl1 = lax.dynamic_slice_in_dim(x,id1,slice_size=1,axis=0)
        sl2 = lax.dynamic_slice_in_dim(x,id2,slice_size=1,axis=0)
        x = lax.dynamic_update_slice_in_dim(x,sl2,id1,axis=0)
        return lax.dynamic_update_slice_in_dim(x,sl1,id2,axis=0)
    return tree_map(body,wave)

def sort_waves(wave):
    '''
    heap-sorts the solutions in a waveSol object by frequency
    '''
    Nw = wave.sg.size
    for i in range(Nw//2-1,-1,-1):
        wave = _wave_sift(wave,Nw,i)

    for i in range(Nw-1,0,-1):
        wave = swap_indices(wave,0,i)
        wave = _wave_sift(wave,i,0)
    return wave

def _wave_sift(wave,n,i):

    p,l,r = i, 2*i + 1, 2*i + 2
    if l<n and wave.sg[l].real>wave.sg[p].real:
        p = l

    if r<n and wave.sg[r].real>wave.sg[p].real:
        p = r

    if p != i:
        wave = swap_indices(wave,p,i)
        wave = _wave_sift(wave,n,p)
    return wave

############################################################################
###################### functions for computing eigenfuncs from spectral data
############################################################################

def pad_ell_indices(lm,lmn,lmx,par):
    # mode coefficients are stored as computed, not in the order indexed in
    # lmesh objects -> make a uniformly sized index array and then fill
    # OOB indices with zeros
    lmn,lmx = ell_effective(lm.mm, lmn, lmx, par, xp=jnp)
    am = jnp.abs(lm.mm)
    i0 = lmn - am 
    step = jnp.where(par==0, 1, 2)
    jj = i0 + step * jnp.arange(lm.Nm)
    ll = am + jj
    jj = jnp.where(jnp.logical_and(ll>=lmn,ll<=lmx),jj,4*lm.Nm)
    return jj,jj + toroidal_shift(lm.mm,lmn,par)

def _fetch_arr_slice(arr,i):
    arr_slice = lax.dynamic_index_in_dim(arr,i,axis=0,keepdims=False)
    return jax.device_put(arr_slice,dev_shard)

def fetch_wave(wave,i):
    '''
    maps transfer from host pinned memory to active device across all
    arrays, slicing for a single wave solution
    '''
    return tree_map(lambda x: _fetch_arr_slice(x,i),wave)

def scalar_field(idx,wave,zm,sid):
    '''
    computes the scalar field indexed by sid, for a solution indexed by idx
    '''
    wave_idx = fetch_wave(wave,idx)
    var_cf = lax.dynamic_index_in_dim(wave_idx.cf,sid,axis=2,keepdims=False)
    return _scalar_field(wave_idx,var_cf,zm)

def ext_potential(idx,wave,xm):
    '''
    computes the external potential for a solution indexed by idx
    '''
    wave_idx = fetch_wave(wave,idx)
    return _scalar_field(wave_idx,wave_idx.cfx,xm)

def _scalar_field(wave,cf,zm):
    lm = build_lmesh(wave.Nm,wave.mm,mg=0)
    jj,jt = pad_ell_indices(lm,wave.lmn,wave.lmx,wave.par)
    YY = lm.d0.at[:,jj].get(mode='fill',fill_value=0)
    return zm.c2g(mdot(YY,cf,axis=1),axis=2)

def _theta_deriv(wave,cf,zm):
    lm = build_lmesh(wave.Nm,wave.mm,mg=0)
    jj,jt = pad_ell_indices(lm,wave.lmn,wave.lmx,wave.par)
    dY = -lm.d1.at[:,jj].get(mode='fill',fill_value=0)*lm.ss[:,None]
    return zm.c2g(mdot(dY,cf,axis=1),axis=2)

def displacement(idx,wave,zm,imap):
    '''
    computes the displacement vector for a solution indexed by idx
    '''
    wave_idx = fetch_wave(wave,idx)
    return _displacement(wave_idx,zm,imap)

def _displacement(wave,zm,imap):

    lm = build_lmesh(wave.Nm,wave.mm,mg=0)
    jj,jt = pad_ell_indices(lm,wave.lmn,wave.lmx,wave.par)

    YY,dY,dYt,DY,DYt = wave_lbasis_evals(lm,jj,jt)

    vec_cf = zm.c2g(lax.dynamic_slice_in_dim(wave.cf,wave.vid,3,axis=2),axis=-1)
    aa = vec_cf[:,:,0]
    bb = vec_cf[:,:,1]
    cc = vec_cf[:,:,2]

    # vector components (in the unit spherical vector basis)
    xit_sph = (mdot(dY,bb,axis=1) - mdot(DYt,cc,axis=1)) / imap.rrz
    xir_sph = mdot(YY,aa,axis=1) - imap.gtz*imap.rr*imap.rrz * xit_sph
    xip_sph = -1.j*(mdot(DY,bb,axis=1) - mdot(dYt,cc,axis=1)) / imap.rrz

    return jnp.array([xir_sph,xit_sph,xip_sph])

def shear_stress(idx,wave,zm,imap,lm,jj,jt):
    '''
    computes (doubly contravariant components of) the shear stress tensor

        grad xi + (grad xi)^T - (2/3)*div xi

    for the wave solution indexed by idx
    '''
    DD = scalar_field(idx,wave,zm,3)
    cfs= lax.dynamic_index_in_dim(wave.cf,idx,axis=0,keepdims=False)
    cf = jax.device_put(cfs,dev_shard)[:,:len(jj)]
    jiS= glob_strain_scan(cf,zm,imap,lm,jj,jt)
    return (1./2) * jiS - (1./3) * DD[None,None] * metric_inverse(imap)

def state_vec(idx,wave,zm,imap):
    '''
    computes the state vector [xi,div xi,phi] for a solution indexed by idx
    '''
    wave_idx = fetch_wave(wave,idx)
    return _state_vec(wave_idx,zm,imap)

def _state_vec(wave,zm,imap):
    svec = _displacement(wave,zm,imap)
    for v in wave.sid:
        var_cf = lax.dynamic_index_in_dim(wave.cf,v,axis=2,keepdims=False)
        scalar = _scalar_field(wave,var_cf,zm)
        svec = jnp.concatenate((svec,jnp.array([scalar])),axis=0)
    return svec

def variational_freq(idx,wave,zm,xm,imap,xmap,eqm):
    '''
    computes a "variational frequency" from eigenfunctions, which can
    be compared against the actual frequency to provide a measure of 
    eigenfunction accuracy [1]. This formulation is only valid for rigidly
    rotating models with vanishing pressure and density (i.e., polytropes)
    
    [1] Reese, D., Ligni`eres, F., & Rieutord, M. 2006, A&A, 455, 621
    doi: 10.1051/0004-6361:20065269
    '''
    # TODO: add in the omitted differential rotation and surface integrals
    wave_idx = fetch_wave(wave,idx)
    mm = wave_idx.mm
    lm = build_lmesh(wave_idx.Nm,wave_idx.mm,mg=0)
    jj,jt = pad_ell_indices(lm,wave_idx.lmn,wave_idx.lmx,wave_idx.par)
    
    xi = _displacement(wave_idx,zm,imap)
    xisq = jnp.sum(jnp.conj(xi)*xi,axis=0)
    Oxx = eqm.Om * imap.Mu * (xi[1]*jnp.conj(xi[2]) - xi[2]*jnp.conj(xi[1])) \
        + eqm.Om * imap.Ss * (xi[0]*jnp.conj(xi[2]) - xi[2]*jnp.conj(xi[0]))

    ir = jnp.where(imap.rr==0,0,1./imap.rr)
    Gr = eqm.ggz/imap.rrz
    Gt = eqm.ggt - imap.rrt * Gr
    xG = xi[0]*Gr + xi[1]*Gt*ir

    Ar = eqm.AAz/imap.rrz
    At = eqm.AAt - imap.rrt * Ar
    xA = xi[0]*Ar + xi[1]*At*ir

    cfd= lax.dynamic_index_in_dim(wave_idx.cf,3,axis=2,keepdims=False)
    DD = _scalar_field(wave_idx,cfd,zm)
    dP =-eqm.Gm1 * eqm.pp * DD - eqm.rho * xG
 
    cfp= lax.dynamic_index_in_dim(wave_idx.cf,4,axis=2,keepdims=False)   
    ph = _scalar_field(wave_idx,cfp,zm)
    dpr= zm.g2d(ph,axis=-1)/imap.rrz
    dpt= _theta_deriv(wave_idx,cfp,zm) - imap.rrt*dpr
    grad_ph = jnp.array([dpr,ir*dpt,1.j*mm*ph*ir/imap.Ss])

    phx= _scalar_field(wave_idx,wave_idx.cfx,xm)
    dxr= xm.g2d(phx,axis=-1)/xmap.rrz
    dxt= _theta_deriv(wave_idx,wave_idx.cfx,xm) - xmap.rrt*dxr
    grad_phx= jnp.array([dxr,dxt/xmap.rr,1.j*mm*phx/xmap.rr/xmap.Ss])

    Rout = xmap.rr[-1,wave.Nm,-1]
    xcl= zm.c2g(wave_idx.cfx[-1,:],axis=-1)[:,-1]

    aa = jnp.sum(eqm.rho*xisq*imap.dV)
    bb = jnp.sum(2.j*eqm.rho*Oxx*imap.dV)
    cc =-jnp.sum(jnp.where(eqm.pp==0,0,jnp.conj(dP)*dP/eqm.pp/eqm.Gm1)*imap.dV) \
        +jnp.sum(eqm.rho*jnp.where(eqm.cA2==0,0,jnp.conj(xG)*xA/eqm.cA2)*imap.dV)       \
        +jnp.sum(jnp.sum(jnp.conj(grad_ph )*grad_ph, axis=0)*imap.dV)/4./jnp.pi \
        +jnp.sum(jnp.sum(jnp.conj(grad_phx)*grad_phx,axis=0)*xmap.dV)/4./jnp.pi \
        +jnp.sum(Rout*(lm.ll[jj]+1)*jnp.conj(xcl)*xcl)/4./jnp.pi

    oms = jnp.array([
        -bb - jnp.sqrt(bb**2 - 4.*aa*cc),
        -bb + jnp.sqrt(bb**2 - 4.*aa*cc),
    ])/2./aa

    return oms[jnp.argmin(jnp.abs(oms-wave_idx.sg))] 
