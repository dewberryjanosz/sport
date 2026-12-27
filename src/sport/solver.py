# Module: solver
# Purpose: compute local solutions and patch them together to make global sols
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
from jax import vmap,jit,lax,Array
from jax._src.util import HashablePartial
from jax.scipy.linalg import lu_solve,lu_factor
from jax.tree_util import tree_map,Partial
from functools import partial
from typing import Union
from sport.matrices import *
from sport.poisson import loc_lap_solve,glob_lap_mat
from sport.projection import ikblk,ikrij as ikr
from sport.viscous import loc_total_stress,_total_stress,_proj_total_stress
from sport.linalg import tridiag_solve,constitrid,block_diags
from sport.lmeshes import wave_lbasis_evals

###############################################################################
######################################################## direct solve functions
###############################################################################

dsolve_statics = ('method',)

def wave_vdsolve(
    sgs,ff,zm,xm,imap,xmap,eqm,lm,jj,jt,
    Om=None,gm=None,mus=None,mub=None,
    Ag: Union[Array,None]=None,
    Bg: Union[Array,None]=None,
    Cg: Union[Array,None]=None,
    Lg: Union[Array,None]=None,
    Ug: Union[Array,None]=None,
    Xg: Union[Array,None]=None,
    method='scan',
):
    '''
    vmaps over wave_dsolve for multiple input frequencies
    '''
    # translate input floats/arrays to flat array for vmap
    sgs = jnp.array([sgs]).flatten()

    # uses HashablePartial to avoid unecessary re-compilations
    mapfun = HashablePartial(wave_dsolve,method=method)

    cfg,cfx = vmap(mapfun,in_axes=(0,*[None]*19))(
        sgs,ff,zm,xm,imap,xmap,eqm,lm,jj,jt,Om,gm,mus,mub,Ag,Bg,Cg,Lg,Ug,Xg,
    )
    return sgs,cfg,cfx

def wave_sdsolve(
    sgs,ff,zm,xm,imap,xmap,eqm,lm,jj,jt,
    Om=None,gm=None,mus=None,mub=None,
    Ag: Union[Array,None]=None,
    Bg: Union[Array,None]=None,
    Cg: Union[Array,None]=None,
    Lg: Union[Array,None]=None,
    Ug: Union[Array,None]=None,
    Xg: Union[Array,None]=None,
    method='scan',
):
    '''
    scans over wave_dsolve for multiple input frequencies
    '''
    sgs = jnp.array([sgs]).flatten()

    def body(c,s):
        cfg,cfx = wave_dsolve(
            s,ff,zm,xm,imap,xmap,eqm,lm,jj,jt,
            Om,gm,mus,mub,Ag,Bg,Cg,Lg,Ug,Xg,method,
        )
        return c,(cfg,cfx)

    _,(cfg,cfx) = lax.scan(body,init=None,xs=sgs)
    return sgs,cfg,cfx

def wave_dsolve(
    sg,fp,zm,xm,imap,xmap,eqm,lm,jj,jt,
    Om=None,gm=None,mus=None,mub=None,
    Ag: Union[Array,None]=None,
    Bg: Union[Array,None]=None,
    Cg: Union[Array,None]=None,
    Lg: Union[Array,None]=None,
    Ug: Union[Array,None]=None,
    Xg: Union[Array,None]=None,
    method='scan',
):
    '''
    Computes global solution to the inhomogeneous boundary value problem

        sg^2*Ag.X + sg*Bg.X + Cg.X = fp

    for a fixed input frequency sg.
    '''
    cfp,cfh,cfx = wave_dsolve_loc(
        sg,fp,zm,xm,imap,xmap,eqm,lm,jj,jt,
        Om,gm,mus,mub,Ag,Bg,Cg,Lg,Ug,Xg,method,
    )
    return stitch_loc(sg,zm,xm,imap,eqm,lm,jj,jt,cfp,cfh,cfx,mus,mub)

def wave_dsolve_loc(
    sg,fp,zm,xm,imap,xmap,eqm,lm,jj,jt,
    Om=None,gm=None,mus=None,mub=None,
    Ag: Union[Array,None]=None,
    Bg: Union[Array,None]=None,
    Cg: Union[Array,None]=None,
    Lg: Union[Array,None]=None,
    Ug: Union[Array,None]=None,
    Xg: Union[Array,None]=None,
    method='scan',
):
    '''
    Computes local solutions to the homogeneous boundary value problem (both
    interior=cfh and exterior=cfx) with inhomogeneous Dirichlet BCs, as well
    as the inhomogeneous BVP (interior only=cfp) with homogeneous Dirichlet
    BCs, for a fixed input frequency. All three are packaged into a single
    function because the primary use case for dsolve involves a new sg for
    each calculation, so cfh can't usually be re-used.
    '''
    if method=='vmap':
        # Ag,Bg,Cg are set as optional inputs (rather than a system matrix
        # Mg=sg^2*Ag + sg*Bg + Cg) because the primary use case for pre-built
        # matrices is altered freqency sg
        if Ag is None or Bg is None or Cg is None:
            Ag,Bg,Cg,Lg,Ug = glob_osc_mats(zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub)
        Mg = sg**2*Ag + sg*Bg + Cg
        sLg = None if Lg is None else Lg * sg
        sUg = None if Ug is None else Ug * sg

        cfp = vmap_loc_dsolve_part(fp,zm,eqm,lm,jj,Mg,sLg,sUg,mus,mub)
        cfh = vmap_loc_dsolve_hom(zm,eqm,lm,jj,Mg,sLg,sUg,mus,mub)

    elif method=='scan':
        cfp,cfh = scan_loc_dsolve(sg,fp,zm,xm,imap,xmap,eqm,lm,jj,jt,Om,gm,mus,mub)

    # TODO: enable pre-calculation of cfx and assoc. Neumann data
    cfx = loc_lap_solve(xm,xmap,lm,jj,Lg=Xg,method=method)
    return cfp,cfh,cfx

def vmap_loc_dsolve_hom(zm,eqm,lm,jj,Mg,Lg,Ug,mus,mub):
    fhg = glob_osc_fh(zm,eqm,jj,mus,mub)
    iax = (0,0,None if Lg is None else 0,None if Ug is None else 0)
    return vmap(_loc_solve_hom,iax)(Mg,fhg,Lg,Ug)

def vmap_loc_dsolve_part(fp,zm,eqm,lm,jj,Mg,Lg,Ug,mus,mub):
    fpg = hom_osc_fp(fp,zm,eqm,jj,mus,mub)
    iax = (0,0,None if Lg is None else 0,None if Ug is None else 0)
    return vmap(_solve,iax)(Mg,fpg,Lg,Ug)

def scan_loc_dsolve(sg,fp,zm,xm,imap,xmap,eqm,lm,jj,jt,Om,gm,mus,mub):
    '''
    Memory minimizing approach in which system matrices are only built
    locally, inside a call to jax.lax.scan. Computes both cfp and cfh
    simultaneously, so that matrices don't need to be built twice
    '''
    fpg= hom_osc_fp(fp,zm,eqm,jj,mus,mub)

    def scan_body(c,i):
        # possible redundancy to fix: calling both loc_osc_sysmat and
        # loc_osc_fh involves repeated identical calls to tree_map
        Ml,Ll,Ul = loc_osc_sysmat(i,sg,zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub)
        fhl= loc_osc_fh(i,zm,eqm,jj,mus)

        cpl= _solve(Ml,fpg[i],Ll,Ul)
        chl= _loc_solve_hom(Ml,fhl,Ll,Ul)
        return c,(cpl,chl)

    return lax.scan(scan_body,init=(None,),xs=jnp.arange(zm.Ns))[1]

###############################################################################
################## linearized QEP solves for matvec inputs to iterative methods
###############################################################################

def lwave_uppass(sg,zm,xm,imap,xmap,eqm,lm,jj,jt,
    Om=None,gm=None,mus=None,mub=None,method='lu',
):

    Ns,Nz,Nl = zm.Ns,zm.Nz,len(jj)
    Nq = 4 if mus is None else 8
    if method=='scan':
        # slowest (fastest) option for the downward (upward) pass, which
        # also requires the least memory: scan that builds local matrices
        # only as required, and does full solves in every subdomain
        cfh = scan_loc_lsolve_hom(sg,zm,xm,imap,xmap,eqm,lm,jj,jt,Om,gm,mus,mub)
        luMg,iMg,Rg = None,None,None

    else:
        fhg = glob_osc_fh(zm,eqm,jj,mus,mub)
        fhg = jnp.expand_dims(fhg.reshape(Ns,Nq,Nl,Nl,5,Nz),axis=4)
        fhg = jnp.pad(fhg,((0,0),(0,0),(0,0),(0,0),(0,1),(0,0),(0,0)))
        if imap is None and Om is None:
            fhg = fhg.reshape(Ns,Nq,Nl,Nl,10*Nz)
        else:
            fhg = fhg.reshape(Ns,Nq,Nl,Nl*10*Nz)

        if method=='inv':
            # faster, higher memory option for downward pass: apply
            # pre-inverted matrices
            iMg,Rg = invert_linmats(sg,zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub)
            luMg= None

            # extra vmap in nonrotating case goes over decoupled diagonal blocks
            if imap is None and Om is None:
                cfh = vmap(vmap(vmap(vmap(jnp.dot),(None,0)),(None,0)))(iMg,fhg)
            else:
                cfh = vmap(vmap(vmap(jnp.dot,(None,0)),(None,0)))(iMg,fhg)

        elif method=='lu':
            # fastest, most stable option (for down pass), but with a higher
            # memory footprint: LU-solve with pre-factored matrices
            luMg,Rg = factor_linmats(sg,zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub)
            iMg = None
            if imap is None and Om is None:
                cfh = vmap(vmap(vmap(vmap(lu_solve),(None,0)),(None,0)))(luMg,fhg)
            else:
                cfh = vmap(vmap(vmap(lu_solve,(None,0)),(None,0)))(luMg,fhg)

    cfx = loc_lap_solve(xm,xmap,lm,jj,Lg=None,method='scan')

    return cfh.reshape(Ns,Nq,Nl,Nl*10*Nz),cfx,iMg,luMg,Rg

def scan_loc_lsolve_hom(sg,zm,xm,imap,xmap,eqm,lm,jj,jt,Om,gm,mus,mub):

    # elemental solutions to the homogeneous linearized BVP are simply
    # repeated versions of the solutions to the homogeneous quadratic BVP
    # --> don't need to instantiate the full linearized QEP system mats
    def scan_body(c,i):
        Ml,Ll,Ul = loc_osc_sysmat(i,sg,zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub)
        fhl = loc_osc_fh(i,zm,eqm,jj,mus)
        chl = _loc_solve_hom(Ml,fhl,Ll,Ul)
        return c,chl

    _,cfh = lax.scan(scan_body,init=(None,),xs=jnp.arange(zm.Ns))

    # Nl*5*Nz -> Nl*2*5*Nz
    Nl = len(jj)
    Na = 4 if mus is None else 8
    cfh = jnp.expand_dims(cfh.reshape(zm.Ns,Na,Nl,Nl,5,zm.Nz),axis=4)
    cfh = jnp.concatenate((sg * cfh,cfh),axis=4)
    return cfh.reshape(zm.Ns,Na,Nl,Nl*2*5*zm.Nz)

def invert_linmats(sg,zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub):
    '''
    Pre-invert all system matrices. Only useful for matvec-type operations
    used in iterative methods, since otherwise the frequency changes with
    each calculation.
    '''
    Lg,Rg,LL,LU = glob_osc_linmats(zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub)

    # for nonrotating case, extra vmap goes over Nl * matrices with shape
    # [10*Nz,10*Nz], rather than a single mat of shape [Nl*10*Nz,Nl*10*Nz]
    if imap is None:
        if Om is None:
            iMg = vmap(vmap(jnp.linalg.inv))(Lg - sg * Rg)
        else:
            Lg = vmap(constitrid)(Lg,LL,LU)
            Rgf = vmap(block_diags)(Rg)
            iMg = vmap(jnp.linalg.inv)(Lg - sg * Rgf)
            del Rgf
    else:
        iMg = vmap(jnp.linalg.inv)(Lg - sg * Rg)
    del Lg
    return iMg,Rg

def factor_linmats(sg,zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub):
    '''
    LU-factor all system matrices. Leads to slower, more memory intensive
    but more stable downward passes than invert_linmats
    '''
    Lg,Rg,LL,LU = glob_osc_linmats(zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub)

    if imap is None:
        if Om is None:
            luMg = vmap(vmap(lu_factor))(Lg - sg * Rg)
        else:
            # TODO: add more efficient block-LU decomposition
            Lg = vmap(constitrid)(Lg,LL,LU)
            Rgf = vmap(block_diags)(Rg)
            luMg = vmap(lu_factor)(Lg - sg * Rgf)
            del Rgf
    else:
        luMg = vmap(lu_factor)(Lg - sg * Rg)
    del Lg
    return luMg,Rg

def lwave_matvec(vec,cfh,cfx,sg,zm,xm,imap,xmap,eqm,lm,jj,jt,
    Om=None,gm=None,mus=None,mub=None,iMg=None,luMg=None,Rg=None,
):
    Ns,Nl,Nz = zm.Ns,jj.size,zm.Nz
    if imap is None:
        xx = vec[:Ns*Nl*10*Nz].reshape(Ns,Nl,2*5*Nz)
    else:
        xx = vec[:Ns*Nl*10*Nz].reshape(Ns,Nl*2*5*Nz)

    # this function is only intended to be used after lwave_uppass, so the
    # None-ness of iMg,luMg, and Rg encode the logic in that function
    if Rg is None or (iMg is None and luMg is None):
        cfp = scan_loc_lsolve_part(
            sg,xx,zm,xm,imap,xmap,eqm,lm,jj,jt,Om,gm,mus,mub,
        )
    else:
        if imap is None:
            # Coriolis operator does not affect R matrices -> this inner
            # product is decoupled for all spherical models (even if Om!=None)
            fpg= vmap(vmap(jnp.dot))(Rg,xx)
            # but then fpg needs to match LU or inv decomps
            if Om is not None: fpg = fpg.reshape(Ns,Nl*2*5*Nz)
        else:
            fpg= vmap(jnp.dot)(Rg,xx)

        if (iMg is not None):
            if imap is None and Om is None:
                cfp = vmap(vmap(jnp.dot))(iMg,fpg)
            else:
                cfp = vmap(jnp.dot)(iMg,fpg)

        elif (luMg is not None):
            if imap is None and Om is None:
                cfp = vmap(vmap(lu_solve))(luMg,fpg)
            else:
                cfp = vmap(lu_solve)(luMg,fpg)

    cfp = cfp.reshape(Ns,Nl*10*Nz)

    cfg,cgx = stitch_loc(sg,zm,xm,imap,eqm,lm,jj,jt,cfp,cfh,cfx,mus,mub)
    return jnp.r_[cfg.flatten(),cgx.flatten()]

def scan_loc_lsolve_part(sg,xx,zm,xm,imap,xmap,eqm,lm,jj,jt,Om,gm,mus,mub):

    def scan_body(c,i):
        Ll,Rl,LL,LU = loc_osc_linmats(i,zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub)
        Ml = Ll - sg * Rl

        # shouldn't need to homogenize, since Rl already encodes BCs
        if imap is None:
            fpl = vmap(jnp.dot)(Rl,xx[i])
        else:
            fpl = Rl @ xx[i]
        return c,_solve(Ml,fpl,LL,LU)

    return lax.scan(scan_body,init=(None,),xs=jnp.arange(zm.Ns))[1]

############################################################################
#################################################### shared low-level solves
############################################################################

def _loc_solve_hom(Ml,fhl,Ll=None,Ul=None):
    '''
    computes 4*Nl local local solutions, given a local system matrix Ml,
    and 4*Nl homogeneous RHS fhl
    '''
    iax = (None,0,None,None)
    return vmap(vmap(_solve,iax),iax)(Ml,fhl,Ll,Ul)

def _solve(A,b,L=None,U=None):
    '''
    Base solve for local system matrices. Applies tridiagonal Thomas
    iteration if appropriate
    '''
    if A.ndim==3:
        return tridiag_solve(A,b,L,U).reshape(b.shape)
    else:
        return jnp.linalg.solve(A,b)

############################################################################
######################################################### patching functions
############################################################################

def stitch_loc(sg,zm,xm,imap,eqm,lm,jj,jt,cp,ch,cx,mus=None,mub=None):
    if mus is None:
        return _stitch_inviscid(zm,xm,imap,eqm,lm,jj,cp,ch,cx)
    else:
        return _stitch_viscous(sg,zm,xm,imap,eqm,lm,jj,jt,cp,ch,cx,mus,mub)

def _stitch_inviscid(zm,xm,imap,eqm,lm,jj,cp,ch,cx):

    Ns,Nz,Nl = zm.Ns,zm.Nz,len(jj)

    # reshaping allows for either standard cf, or linearized [sg*cf,cf]
    Nq = int(cp.shape[-1]/Nz/Nl/5)
    D,L,U,fc = _osc_cmat(zm,xm,imap,eqm,lm,jj,
        cp.reshape(Ns,Nl,Nq,5,Nz)[:,:,-1],
        ch.reshape(Ns,4,Nl,Nl,Nq,5,Nz)[:,:,:,:,-1],
        cx.reshape(xm.Ns,2,Nl,Nl,xm.Nz),
    )

    # # the brute force linear solve would be:
    # Mc = block_diags(D) + block_diags(L,shift=-1) + block_diags(U,shift=1)
    # X = jnp.linalg.solve(Mc,fc)
    X = tridiag_solve(D=D,L=L,U=U,b=fc).flatten()

    A1 = jnp.r_[jnp.zeros(Nl),X[:2*Ns*Nl][::2]].reshape((Ns+1,Nl))
    A2 = jnp.r_[jnp.zeros(Nl),X[:2*Ns*Nl][1::2]].reshape((Ns+1,Nl))

    cg = cp + jnp.sum(
        ch[:,0]*A1[:-1,:,None] + ch[:,1]*A1[1:, :,None] \
      + ch[:,2]*A2[:-1,:,None] + ch[:,3]*A2[1:, :,None],
        axis=1,
    )

    Ax = jnp.r_[A2[-1],X[2*Ns*Nl:][1:][::2]].reshape((xm.Ns+1,Nl))
    cgx = jnp.sum(
        cx[:,0]*Ax[:-1,:,None] + cx[:,1]*Ax[1:,:,None],axis=1,
    ).reshape((xm.Ns,Nl,xm.Nz))
    return cg,cgx

def _stitch_viscous(sg,zm,xm,imap,eqm,lm,jj,jt,cp,ch,cx,mus,mub):

    Ns,Nz,Nl = zm.Ns,zm.Nz,len(jj)
    Nq = int(cp.shape[-1]/Nz/Nl/5)
    D,L,U,fc = _osc_visc_cmat(sg,zm,xm,imap,eqm,lm,jj,jt,
        cp.reshape(Ns,Nl,Nq,5,Nz)[:,:,-1],
        ch.reshape(Ns,8,Nl,Nl,Nq,5,Nz)[:,:,:,:,-1],
        cx.reshape(xm.Ns,2,Nl,Nl,xm.Nz),
        mus,mub,
    )
    X = tridiag_solve(D=D,L=L,U=U,b=fc).flatten()

    A1 = jnp.r_[jnp.zeros(Nl),X[:4*Ns*Nl][ ::4]].reshape((Ns+1,Nl))
    A2 = jnp.r_[jnp.zeros(Nl),X[:4*Ns*Nl][1::4]].reshape((Ns+1,Nl))
    A3 = jnp.r_[jnp.zeros(Nl),X[:4*Ns*Nl][2::4]].reshape((Ns+1,Nl))
    A4 = jnp.r_[jnp.zeros(Nl),X[:4*Ns*Nl][3::4]].reshape((Ns+1,Nl))

    cg = cp + jnp.sum(
        ch[:,0]*A1[:-1,:,None] + ch[:,1]*A1[1:, :,None] \
      + ch[:,2]*A2[:-1,:,None] + ch[:,3]*A2[1:, :,None] \
      + ch[:,4]*A3[:-1,:,None] + ch[:,5]*A3[1:, :,None] \
      + ch[:,6]*A4[:-1,:,None] + ch[:,7]*A4[1:, :,None],
        axis=1,
    )

    Ax = jnp.r_[A2[-1],X[4*Ns*Nl:][1:][::4]].reshape((xm.Ns+1,Nl))
    cgx = jnp.sum(
        cx[:,0]*Ax[:-1,:,None] + cx[:,1]*Ax[1:,:,None],axis=1,
    ).reshape((xm.Ns,Nl,xm.Nz))
    return cg,cgx

def _osc_cmat(zm,xm,imap,eqm,lm,jj,cp,ch,cx):
    '''
    static condensation matrix construction, for stitching local solutions
    together to build global solutions.

    Inputs:
        zm      zmesh instance corresponding to interior w/decomp [Ns,Nz]
        xm      zmesh instance corresponding to exterior w/decomp [Nsx,Nzx]
        eqm     axiEqm pytree
        lm      lmesh instance w/Nt grid-pts
        jj      indices of spherical harmonics included in lm expansion
        cp      particular solution w/inhom RHS, hom. BCs (shape [Ns,Nl*5*Nz])
        ch      homogeneous solutions w/inhom. BCs (shape [Ns,4,Nl,Nl*5*Nz])
        cx      external solutions of Laplace eqn (shape [Nsx,2,Nl,Nl*Nzx])
    Outputs:
        M       condensation matrices for X,P amplitudes (shape [2*Ns*Nl,2*Ns*Nl])
        fc      RHS vector associated with Neumann data from particular solution
    '''
    Nl,Ns,Nz = jj.size,zm.Ns,zm.Nz
    DDp,dPp,DDh,dPh,dPx = _bdry_data(cp,ch,cx,zm,xm,imap,eqm,lm,jj)
    dtype = ch.dtype

    iax = (None,None,0)
    ik  = Partial(ikr,nvar=2)
    dg_blk= vmap(ik,in_axes=iax)(0,0,DDh[:-1,1,:,:,1] - DDh[1:,0,:,:,0]) \
           +vmap(ik,in_axes=iax)(0,1,DDh[:-1,3,:,:,1] - DDh[1:,2,:,:,0]) \
           +vmap(ik,in_axes=iax)(1,0,dPh[:-1,1,:,:,1] - dPh[1:,0,:,:,0]) \
           +vmap(ik,in_axes=iax)(1,1,dPh[:-1,3,:,:,1] - dPh[1:,2,:,:,0])

    up_blk= vmap(ik,in_axes=iax)(0,0,-DDh[1:,1,:,:,0]) \
           +vmap(ik,in_axes=iax)(0,1,-DDh[1:,3,:,:,0]) \
           +vmap(ik,in_axes=iax)(1,0,-dPh[1:,1,:,:,0]) \
           +vmap(ik,in_axes=iax)(1,1,-dPh[1:,3,:,:,0])

    dn_blk= vmap(ik,in_axes=iax)(0,0,DDh[1:,0,:,:,1]) \
           +vmap(ik,in_axes=iax)(0,1,DDh[1:,2,:,:,1]) \
           +vmap(ik,in_axes=iax)(1,0,dPh[1:,0,:,:,1]) \
           +vmap(ik,in_axes=iax)(1,1,dPh[1:,2,:,:,1])

    fc = jnp.kron((DDp[1:,:,0] - DDp[:-1,:,-1]).flatten(),jnp.array([1,0])) \
       + jnp.kron((dPp[1:,:,0] - dPp[:-1,:,-1]).flatten(),jnp.array([0,1]))

    # inner/outer padded values set global BCs: Nlx outer conditions for norm,
    # and Nlx for continuity of Phi' (cty of Phi implicit in shared P amps)
    fc = jnp.r_[fc,jnp.zeros(2*xm.Ns*Nl + 2*Nl)]

    # vanishing Lagrangian pressure perturbation already imposed in the
    # outermost local solutions -> set outermost amplitudes to zero
    DI = jnp.diag(jnp.kron(jnp.ones(Nl,dtype=DDh.dtype),jnp.array((1,0))))
    dg_blk = jnp.r_[dg_blk,DI[None]]

    # nonzero surface amplitudes for "lefthand" solutions are zeroed out bc
    # these rows set condition on outermost amps (lefthand sols incorporate
    # into previous block conditions for penultimate amplitudes)
    dn_blk = dn_blk.at[-1,::2].set(0)

    # continuity in Phi gradient from interior to exterior:
    dg_dphBC = ikr(1,0,dPh[-1,1,:,:,-1],2) \
             + ikr(1,1,dPh[-1,3,:,:,-1] - dPx[0,0,:,:,0],2)
    dg_blk = dg_blk.at[-1].add(dg_dphBC)
    fc= fc.at[(2*Ns-2)*Nl:2*Ns*Nl].add(
        jnp.kron(-dPp[-1,:,-1],jnp.array([0,1]))
    )

    # continuity of dPh in outer domains
    dn_blk = jnp.r_[dn_blk,vmap(ik,in_axes=iax)(1,1,dPx[:,0,:,:,1])]
    eye = jnp.eye(Nl)[None,:,:]*jnp.ones(xm.Ns-1)[:,None,None]
    dg_blk = jnp.r_[dg_blk,
        vmap(ik,in_axes=iax)(0,0,eye) \
       +vmap(ik,in_axes=iax)(1,1,dPx[:-1,1,:,:,1] - dPx[1:,0,:,:,0])
    ]
    up_blk = jnp.r_[up_blk,vmap(ik,in_axes=iax)(1,1,-dPx[:,1,:,:,0])]

    # last, outer BC on potential:
    dn_blk = dn_blk.at[-1].set(ikr(1,1,dPx[-1,0,:,:,-1],2))
    dg_blk = jnp.r_[dg_blk,
        (ikr(1,1,dPx[-1,1,:,:,-1] + jnp.diag(lm.ll[jj] + 1)/xm.zz[-1,-1],2) \
         + jnp.diag(jnp.kron(jnp.ones(Nl),jnp.array((1,0)))))[None,:,:]
    ]

    return dg_blk, dn_blk, up_blk, fc

def _osc_visc_cmat(sg,zm,xm,imap,eqm,lm,jj,jt,cp,ch,cx,mus,mub):

    Nl,Ns,Nz = jj.size,zm.Ns,zm.Nz

    zzTp,spTp,trTp,dPp,zzTh,spTh,trTh,dPh,dPx = _visc_bdat(
        sg,cp,ch,cx,zm,xm,imap,eqm,lm,jj,jt,mus,mub,
    )

    iax = (None,None,0)
    ik  = Partial(ikr,nvar=4)
    dg_blk= vmap(ik,in_axes=iax)(0,0,zzTh[:-1,1,:,:,1]- zzTh[1:,0,:,:,0]) \
           +vmap(ik,in_axes=iax)(0,1,zzTh[:-1,3,:,:,1]- zzTh[1:,2,:,:,0]) \
           +vmap(ik,in_axes=iax)(0,2,zzTh[:-1,5,:,:,1]- zzTh[1:,4,:,:,0]) \
           +vmap(ik,in_axes=iax)(0,3,zzTh[:-1,7,:,:,1]- zzTh[1:,6,:,:,0]) \
           \
           +vmap(ik,in_axes=iax)(1,0,dPh[:-1,1,:,:,1] - dPh[1:,0,:,:,0])  \
           +vmap(ik,in_axes=iax)(1,1,dPh[:-1,3,:,:,1] - dPh[1:,2,:,:,0])  \
           +vmap(ik,in_axes=iax)(1,2,dPh[:-1,5,:,:,1] - dPh[1:,4,:,:,0])  \
           +vmap(ik,in_axes=iax)(1,3,dPh[:-1,7,:,:,1] - dPh[1:,6,:,:,0])  \
           \
           +vmap(ik,in_axes=iax)(2,0,spTh[:-1,1,:,:,1]- spTh[1:,0,:,:,0]) \
           +vmap(ik,in_axes=iax)(2,1,spTh[:-1,3,:,:,1]- spTh[1:,2,:,:,0]) \
           +vmap(ik,in_axes=iax)(2,2,spTh[:-1,5,:,:,1]- spTh[1:,4,:,:,0]) \
           +vmap(ik,in_axes=iax)(2,3,spTh[:-1,7,:,:,1]- spTh[1:,6,:,:,0]) \
           \
           +vmap(ik,in_axes=iax)(3,0,trTh[:-1,1,:,:,1]- trTh[1:,0,:,:,0]) \
           +vmap(ik,in_axes=iax)(3,1,trTh[:-1,3,:,:,1]- trTh[1:,2,:,:,0]) \
           +vmap(ik,in_axes=iax)(3,2,trTh[:-1,5,:,:,1]- trTh[1:,4,:,:,0]) \
           +vmap(ik,in_axes=iax)(3,3,trTh[:-1,7,:,:,1]- trTh[1:,6,:,:,0])

    up_blk= vmap(ik,in_axes=iax)(0,0,-zzTh[1:,1,:,:,0]) \
           +vmap(ik,in_axes=iax)(0,1,-zzTh[1:,3,:,:,0]) \
           +vmap(ik,in_axes=iax)(0,2,-zzTh[1:,5,:,:,0]) \
           +vmap(ik,in_axes=iax)(0,3,-zzTh[1:,7,:,:,0]) \
           \
           +vmap(ik,in_axes=iax)(1,0, -dPh[1:,1,:,:,0]) \
           +vmap(ik,in_axes=iax)(1,1, -dPh[1:,3,:,:,0]) \
           +vmap(ik,in_axes=iax)(1,2, -dPh[1:,5,:,:,0]) \
           +vmap(ik,in_axes=iax)(1,3, -dPh[1:,7,:,:,0]) \
           \
           +vmap(ik,in_axes=iax)(2,0,-spTh[1:,1,:,:,0]) \
           +vmap(ik,in_axes=iax)(2,1,-spTh[1:,3,:,:,0]) \
           +vmap(ik,in_axes=iax)(2,2,-spTh[1:,5,:,:,0]) \
           +vmap(ik,in_axes=iax)(2,3,-spTh[1:,7,:,:,0]) \
           \
           +vmap(ik,in_axes=iax)(3,0,-trTh[1:,1,:,:,0]) \
           +vmap(ik,in_axes=iax)(3,1,-trTh[1:,3,:,:,0]) \
           +vmap(ik,in_axes=iax)(3,2,-trTh[1:,5,:,:,0]) \
           +vmap(ik,in_axes=iax)(3,3,-trTh[1:,7,:,:,0])

    dn_blk= vmap(ik,in_axes=iax)(0,0,zzTh[1:-1,0,:,:,1]) \
           +vmap(ik,in_axes=iax)(0,1,zzTh[1:-1,2,:,:,1]) \
           +vmap(ik,in_axes=iax)(0,2,zzTh[1:-1,4,:,:,1]) \
           +vmap(ik,in_axes=iax)(0,3,zzTh[1:-1,6,:,:,1]) \
           \
           +vmap(ik,in_axes=iax)(1,0, dPh[1:-1,0,:,:,1]) \
           +vmap(ik,in_axes=iax)(1,1, dPh[1:-1,2,:,:,1]) \
           +vmap(ik,in_axes=iax)(1,2, dPh[1:-1,4,:,:,1]) \
           +vmap(ik,in_axes=iax)(1,3, dPh[1:-1,6,:,:,1]) \
           \
           +vmap(ik,in_axes=iax)(2,0,spTh[1:-1,0,:,:,1]) \
           +vmap(ik,in_axes=iax)(2,1,spTh[1:-1,2,:,:,1]) \
           +vmap(ik,in_axes=iax)(2,2,spTh[1:-1,4,:,:,1]) \
           +vmap(ik,in_axes=iax)(2,3,spTh[1:-1,6,:,:,1]) \
           \
           +vmap(ik,in_axes=iax)(3,0,trTh[1:-1,0,:,:,1]) \
           +vmap(ik,in_axes=iax)(3,1,trTh[1:-1,2,:,:,1]) \
           +vmap(ik,in_axes=iax)(3,2,trTh[1:-1,4,:,:,1]) \
           +vmap(ik,in_axes=iax)(3,3,trTh[1:-1,6,:,:,1])

    fc = jnp.kron((zzTp[1:,:,0]- zzTp[:-1,:,-1]).flatten(),jnp.array([1,0,0,0])) \
       + jnp.kron((dPp[ 1:,:,0]- dPp[ :-1,:,-1]).flatten(),jnp.array([0,1,0,0])) \
       + jnp.kron((spTp[1:,:,0]- spTp[:-1,:,-1]).flatten(),jnp.array([0,0,1,0])) \
       + jnp.kron((trTp[1:,:,0]- trTp[:-1,:,-1]).flatten(),jnp.array([0,0,0,1]))

    # TODO: modify to specify stress-free BC at inner boundary r!=0

    # vanishing stresses are enforced at r=R for all of the local solutions,
    # with the "righthand" solutions set to zero in the outermost domain,
    # so the only outer BC to set is the transition to the exterior for Phi
    last_dg = jnp.diag(jnp.kron(jnp.ones(Nl),jnp.array((1,0,0,0)))) \
             + ik(1,0,dPh[-1,1,:,:,-1]) \
             + ik(1,1,dPh[-1,3,:,:,-1] - dPx[0,0,:,:,0]) \
             + ik(1,2,dPh[-1,5,:,:,-1]) \
             + ik(1,3,dPh[-1,7,:,:,-1]) \
             + jnp.diag(jnp.kron(jnp.ones(Nl),jnp.array((0,0,1,0)))) \
             + jnp.diag(jnp.kron(jnp.ones(Nl),jnp.array((0,0,0,1))))
    dg_blk = jnp.r_[dg_blk,last_dg[None,:,:]]

    last_dn = ik(1,0,dPh[-1,0,:,:,-1]) \
             +ik(1,1,dPh[-1,2,:,:,-1]) \
             +ik(1,2,dPh[-1,4,:,:,-1]) \
             +ik(1,3,dPh[-1,6,:,:,-1])
    dn_blk = jnp.r_[dn_blk,last_dn[None,:,:]]

    fc = jnp.r_[fc,-jnp.kron( dPp[-1,:,-1],jnp.array([0,1,0,0]))]

    # continuity of dPh in outer domains
    fc = jnp.r_[fc,jnp.zeros(4*xm.Ns*Nl)]
    dn_blk = jnp.r_[dn_blk,vmap(ik,in_axes=iax)(1,1,dPx[:,0,:,:,1])]
    eye = jnp.eye(Nl)[None,:,:]*jnp.ones(xm.Ns-1)[:,None,None]
    dg_blk = jnp.r_[dg_blk,
        vmap(ik,in_axes=iax)(0,0,eye) \
       +vmap(ik,in_axes=iax)(1,1,dPx[:-1,1,:,:,1] - dPx[1:,0,:,:,0]) \
       +vmap(ik,in_axes=iax)(2,2,eye) \
       +vmap(ik,in_axes=iax)(3,3,eye)
    ]
    up_blk = jnp.r_[up_blk,vmap(ik,in_axes=iax)(1,1,-dPx[:,1,:,:,0])]

    # last, outer BC on potential:
    dn_blk = dn_blk.at[-1].set(ik(1,1,dPx[-1,0,:,:,-1]))
    dg_blk = jnp.r_[dg_blk,
        (ik(1,1,dPx[-1,1,:,:,-1] + jnp.diag(lm.ll[jj] + 1)/xm.zz[-1,-1]) \
         + jnp.diag(jnp.kron(jnp.ones(Nl),jnp.array((1,0,1,1)) + 0.j)))[None,:,:]
    ]

    return dg_blk, dn_blk, up_blk, fc

############################################################################
################################ subdomain interface Neumann data extraction
############################################################################

def _bdry_data(cp,ch,cx,zm,xm,imap,eqm,lm,jj):

    # expects cp.shape=[Ns,Nl,5,Nz], ch.shape=[Ns,4,Nl(sol),Nl(res),5,Nz]
    bdry = jnp.array([0,-1])

    # 1/r_zeta from factor in expansion of xi^zeta
    if imap is None:
        # no projection needed in the absence of flattening
        pG1 = eqm.Gm1[:,lm.Nm,bdry]
        prh = 4*jnp.pi*eqm.rho[:,lm.Nm,bdry]

        DDp = pG1[:,None,:]*zm.c2g(cp[:,:,3])[:,:,bdry]
        dPp = zm.c2d(cp[:,:,4])[:,:,bdry] \
            + prh[:,None,:]*zm.c2g(cp[:,:,0])[:,:,bdry]

        DDh = pG1[:,None,None,None,:] \
            * jnp.swapaxes(zm.c2g(ch[...,3,:])[...,bdry],-2,-3)

    else:
        # for oblate models, NCCs are pre-projected for use w/both cp and ch
        pG1= vmap(pyy,in_axes=(0,None,None,None))(eqm.Gm1[...,bdry],jj,jj,lm)
        pi4rho = 4.*jnp.pi*imap.rrz*eqm.rho \
               * jnp.where(imap.rr==0,1.,imap.rr**2/(imap.rr**2 + imap.rrt**2))
        prh= vmap(pyy,in_axes=(0,None,None,None))(pi4rho[...,bdry],jj,jj,lm)

        # interface data from particular solutions (shape [Ns,Nl,2]):
        DDp= jnp.einsum('ijkl,ikl->ijl',pG1,zm.c2g(cp[:,:,3])[:,:,bdry])
        dPp= zm.c2d(cp[:,:,4],axis=-1)[:,:,bdry] \
           + jnp.einsum('ijkl,ikl->ijl',prh,zm.c2g(cp[:,:,0])[:,:,bdry])

        # interface data from homogeneous solutions. Nl (sol #),Nl (resolution)]
        # is transformed to [Nl (res), Nl (sol #)] (each bdry Green's solution
        # should be treated as column vector). ch is large, so we want to avoid
        # irreducible copies at all costs (TODO: offload cp,ch,cx entirely to
        # host?) Output shape: [Ns,4,Nl(res),Nl(sol #),2)
        DDh= jnp.einsum('ijkl,iabkl->iabjl',pG1,
            jnp.swapaxes(zm.c2g(ch[...,3,:])[...,bdry],-2,-3),
        )

    # custom c2d operation to avoid unnecessary copies of large ch
    def body(c,i):
        dPh = jnp.einsum('ij,abcj -> abci',zm.d1[i],ch[i,:,:,:,4,:])[...,bdry]
        if imap is None:
            dPh = dPh + prh[i,None,None,None,:]*zm.c2g(ch[i,:,:,:,0])[...,bdry]
        else:
            dPh = dPh + jnp.einsum(
                'jkl,abkl->abjl',prh[i],zm.c2g(ch[i,:,:,:,0])[...,bdry],
            )
        return None,jnp.swapaxes(dPh,-2,-3)

    _,dPh = lax.scan(body,init=None,xs=jnp.arange(zm.Ns))

    # interface data for external potential (shape [Nsx,2,Nl(res),Nl(sol),2])
    dPx= jnp.swapaxes(xm.c2d(cx,axis=-1)[...,bdry],-2,-3)
    return DDp,dPp,DDh,dPh,dPx

def _visc_bdat(sg,cp,ch,cx,zm,xm,imap,eqm,lm,jj,jt,mus,mub):

    bdry = jnp.array([0,-1])

    if imap is None:
        prh = 4*jnp.pi*eqm.rho[:,lm.Nm,bdry]
        dPp = zm.c2d(cp[:,:,4],axis=-1)[:,:,bdry] \
            + prh[:,None,:]*zm.c2g(cp[:,:,0])[:,:,bdry]

    else:
        pi4rho = 4.*jnp.pi*imap.rrz*eqm.rho \
               * jnp.where(imap.rr==0,1.,imap.rr**2/(imap.rr**2 + imap.rrt**2))
        prh = vmap(pyy,in_axes=(0,None,None,None))(pi4rho[...,bdry],jj,jj,lm)
        dPp = zm.c2d(cp[:,:,4],axis=-1)[:,:,bdry] \
            + jnp.einsum('ijkl,ikl->ijl',prh,zm.c2g(cp[:,:,0])[:,:,bdry])

    # at surfaces where p=0, set to 1 so that BCs are applied to shear stress,
    # not total stress
    mus_in = jnp.where(eqm.pp==0,1.,mus)
    if mub is None:
        muc_in = -2.*mus_in/3.
    else:
        muc_in = jnp.where(eqm.pp==0,mub/mus,mub) - 2.*mus_in/3.

    def body(c,i):
        zm_i = tree_map(lambda x: x[i],zm)
        # mapping over a pytree that is None just outputs None
        map_i= tree_map(lambda x: x[i],imap)
        eqm_i= tree_map(lambda x: x[i],eqm)

        zzTp,spTp,trTp = _proj_total_stress(
            sg,cp[i],zm_i,map_i,eqm_i,lm,jj,jt,mus_in[i],muc_in[i],
        )

        # vmaps only locally, over the 8 * Nl sols to homogeneous problem
        zzTh,spTh,trTh = vmap(
            vmap(_proj_total_stress,in_axes=(None,0,*[None]*8)),
            in_axes=(None,0,*[None]*8),
        )(sg,ch[i],zm_i,map_i,eqm_i,lm,jj,jt,mus_in[i],muc_in[i])

        dPh = jnp.einsum('ij,abcj -> abci',zm.d1[i],ch[i,:,:,:,4,:])[...,bdry]
        if imap is None:
            dPh = dPh + prh[i,None,None,None,:]*zm.c2g(ch[i,:,:,:,0])[...,bdry]
        else:
            dPh = dPh + jnp.einsum(
                'jkl,abkl->abjl',prh[i],zm.c2g(ch[i,:,:,:,0])[...,bdry],
            )
        return None,(
            zzTp[...,bdry],spTp[...,bdry],trTp[...,bdry],
            jnp.swapaxes(zzTh,-2,-3)[...,bdry],
            jnp.swapaxes(spTh,-2,-3)[...,bdry],
            jnp.swapaxes(trTh,-2,-3)[...,bdry],
            jnp.swapaxes(dPh,-2,-3),
        )

    _,(zzTp,spTp,trTp,zzTh,spTh,trTh,dPh) = lax.scan(
        body,init=None,xs=jnp.arange(zm.Ns),
    )

    dPx= jnp.swapaxes(xm.c2d(cx,axis=-1)[...,bdry],-2,-3)
    return zzTp,spTp,trTp,dPp,zzTh,spTh,trTh,dPh,dPx
