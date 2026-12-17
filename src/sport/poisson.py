# Module: poisson
# Purpose: spherical and spheroidal Poisson BVP solvers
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
from jax import jit,vmap,lax
from jax.tree_util import tree_map
from jax.experimental import checkify
from jax.scipy.linalg import lu_factor,lu_solve
from .zmeshes import *
from .lmeshes import *
from .array_utils import mdot,block_diags
from .projection import kprj,kdlt,pyy,pyt,mpncc

############################################################################
# spherically symmetric Poisson solve in spherical coordinates
############################################################################

def compute_sphi(
    rho:    'jnp.ndarray',
    rm:     'zmesh',
    G4pi:   'jnp.float64'=4*jnp.pi,
):
    '''
    simplification of compute_axiphi_spherical to the 1D, spherically 
    symmetric case.

    Arguments:
        rho     1D density distribution (shape [Ns,Nz])
        rm      zmesh describing the radial mesh with Ns segments of size Nz
        G4pi    float specifying 4 * pi * G
    Outputs:
        phi     1D gravitational potential (shape [Ns,Nz])
    '''
    # rhs vecs:
    fp = (G4pi * rho * rm.zz**2).at[:,0].set(0).at[:,-1].set(0)
    fh = jnp.zeros_like(fp)
    fl = lax.select(
        rm.zz[0,0]==0,
        fh.at[1:,0].set(1.),
        fh.at[:,0].set(1.),
    )
    fr = fh.at[:,-1].set(1.)

    # Laplacian:
    L0 = _build_lmat(rm,lv=0)

    # local:
    cl = vmap(vmap(jnp.linalg.solve),(None,0))(L0,jnp.array([fl,fr,fp]))
    dl = vmap(rm.c2d)(cl)
    sl = vmap(rm.c2g)(cl)

    # global:
    nbc,dbc = jnp.array([1.,1.]),jnp.array([0,1./rm.zz[-1,-1]])
    M,f= build_cmat_1d(rm,dl,sl,nbc,dbc)
    PP = jnp.linalg.solve(M,f).T
    return PP[:-1,None] * sl[0] + PP[1:,None] * sl[1] + sl[2]

def build_cmat_1d(zm,dl,sl,nbc,dbc):
    '''
    Builds condensation matrix for 1D, second order problems involving one
    variable (e.g., Poisson's equation in spherical symmetry).

    Inputs:
        zm      zmesh instance (Ns,Nz)
        dl      boundary derivative data (shape [3,Ns,Nz])
        sl      boundary solution data (shape [3,Ns,Nz])
        nbc     global Neumann boundary condition coefficients (shape [2])
        dbc     global Dirichlet boundary conditoin coeffs (shape [2])
    Outputs:
        M       Condensation matrix (shape [Ns+1,Ns+1])
        f       Condensation rhs (shape [Ns+1])
    '''

    di,dj = jnp.diag_indices(zm.Ns + 1)
    M = jnp.zeros([zm.Ns+1,zm.Ns+1])
    M = M.at[di[1:-1],dj[:-2]].set(dl[0,:-1,-1])
    M = M.at[di[1:-1],dj[1:-1]].set(dl[1,:-1,-1] - dl[0,1:,0])
    M = M.at[di[1:-1],dj[2:]].set(-dl[1,1:,0])

    f = jnp.zeros([zm.Ns+1])
    f = f.at[1:-1].set(dl[2,1:,0] - dl[2,:-1,-1])

    M = lax.select(
        zm.zz[0,0]==0,
        M.at[0,0].set(1.),
        M.at[0,0].set(nbc[0]*dl[0,0,0] + dbc[0]*sl[0,0,0]),
    )
    M = M.at[0,1].set(nbc[0]*dl[1,0,0])
    M = M.at[-1,-1].set(nbc[1]*dl[1,-1,-1] + dbc[1]*sl[1,-1,-1])
    M = M.at[-1,-2].set(nbc[1]*dl[0,-1,-1])

    f = lax.select(
        zm.zz[0,0]==0,f.at[0].set(0),f.at[0].set(-nbc[0]*dl[2,0,0]),
    )
    f = f.at[-1].set(-nbc[1]*dl[2,-1,-1])

    return M,f

############################################################################
# projected Poisson solve in spherical coords but not symmetry
############################################################################

def compute_axiphi_spherical(
    rho:   'jnp.ndarray',
    zm:    'zmesh',
    lm:    'lmesh',
    lidx:  'jnp.ndarray',
    Llu:   'jnp.ndarray | None'=None,
    Lpv:   'jnp.ndarray | None'=None,
    G4pi:  'jnp.float64'=4*jnp.pi,
) -> jnp.ndarray:
    '''
    computes an axially symmetric gravitational potential from an axially 
    symmetric density distritution, in spherical coordinates, by first 
    projecting the density distribution onto harmonics and then solving 
    each separated equation via static condensation.

    Arguments:
        rho     2D density distribution (shape [Ns,Nt,Nz])
        zm      zmesh describing the radial mesh with Ns segments of size Nz
        lm      m=0 lmesh describing latitudinal mesh w/Nt latitudinal points
        lidx    array specifying indices for the degrees used (shape [Nl])
        Llu     pre LU-factored Laplacian matrices (shape [Ns,Nl,Nz,Nz])
        Lpv     pivots for LU-factorizations (shape [Ns,Nl,Nz])
        G4pi    float specifying 4 * pi * G
    Outputs:
        phi     2D gravitational potential (shape [Ns,Nt,Nz])
    '''
    ffl,ffr,ffp = _project_rhs(rho * G4pi,zm,lm,lidx)

    # Reusing pre-factored matrices shaves off a (generally very) small
    # amount of runtime, which may/may not be worth the memory overhead
    if (Llu is None) or (Lpv is None):
        Llu,Lpv = build_factor_lap_sequence(zm,lm.ll[lidx])

    cfl = _compute_lsol_sequence(Llu,Lpv,ffl,ffr,ffp)

    nbc = jnp.array([1,1])
    dbc = jnp.array([
        jnp.zeros_like(lm.ll[lidx]),(lm.ll[lidx] + 1)/zm.zz[-1,-1],
    ]).T
    phl = _compute_gsol(zm,cfl,nbc,dbc,(None,-2,-2,None,0))
    return mdot(lm.d0[:,lidx],phl,axis=-2)

def _project_rhs(ff,zm,lm,jj):
    ffp = lm.g2c(ff,axis=1)[:,jj] * (zm.zz**2)[:,None,:]
    ffp = ffp.at[:,:,0].set(0).at[:,:,-1].set(0)  
    ffh = jnp.zeros_like(ffp)[:,0]
    ffl = lax.select(zm.zz[0,0]==0,ffh.at[1:,0].set(1.),ffh.at[:,0].set(1.))
    ffr = ffh.at[:,-1].set(1.)
    return ffl,ffr,ffp

def _compute_lsol_sequence(
    lu:  'jnp.ndarray',
    piv: 'jnp.ndarray',
    fl:  'jnp.ndarray',
    fr:  'jnp.ndarray',
    fp:  'jnp.ndarray',
) -> jnp.ndarray:
    '''
    Computes sequences of domain decomposed local solutions, vmapping over 
    both the domain decomposition and separable harmonic problem matrices
    and RHS vectors
    '''
    cl = vmap(vmap(_lsolve),(1,1,None),out_axes=1)(lu,piv,fl)
    cr = vmap(vmap(_lsolve),(1,1,None),out_axes=1)(lu,piv,fr)
    cp = vmap(vmap(_lsolve))(lu,piv,fp)

    return jnp.array((cl,cr,cp))

def _lsolve(lu,piv,f):
    return lu_solve((lu,piv),f)

def _compute_gsol(
    zm: 'zmesh',
    cloc:'jnp.ndarray',
    nbc: 'jnp.ndarray',
    dbc: 'jnp.ndarray',
    in_axes: 'tuple'=(None,-2,-2,None,None),
) -> jnp.ndarray:

    dl = vmap(zm.c2d)(cloc)
    sl = vmap(zm.c2g)(cloc)
    MM,ff = vmap(build_cmat_1d,in_axes)(zm,dl,sl,nbc,dbc)
    PP = vmap(jnp.linalg.solve)(MM,ff).T
    return PP[:-1,:,None]*sl[0] + PP[1:,:,None]*sl[1] + sl[2] 

def build_factor_lap_sequence(zm,ll):
    LL = vmap(_build_lmat,(None,0),out_axes=1)(zm,ll)
    return vmap(vmap(lu_factor))(LL)

def _build_lmat(zm,lv):
    Ll = (zm.zz**2)[...,None]*zm.d2 + 2.*zm.zz[:,:,None]*zm.d1 \
       - lv*(lv+1)*jnp.ones_like(zm.zz)[:,:,None]*zm.d0
    Ll = Ll.at[:, 0].set(zm.d0[:, 0])
    Ll = Ll.at[:,-1].set(zm.d0[:,-1])
    return lax.select(zm.zz[0,0]==0,Ll.at[0,0].set(zm.d1[0,0]),Ll)

############################################################################
# functions for poisson solve in general spheroidal coordinates
############################################################################

def poissolve_spheroidal(
    zm: 'zmesh',
    xm: 'zmesh',
    imap: 'sphMap',
    xmap: 'sphMap',
    rho: 'jnp.ndarray',
    lm: 'lmesh',
    jj: 'jnp.ndarray',
    Lg: 'jnp.ndarray | None'=None,
    Xg: 'jnp.ndarray | None'=None,
    method: str='vmap',
    G4pi: jnp.float64=4*jnp.pi,
):
    '''
    computes graviational potential from an input (axially projected) density
    distribution
    '''
    cfp,cfl = loc_poi_solve(zm,imap,lm,jj,rho,Lg,method,G4pi)
    cfx = loc_lap_solve(xm,xmap,lm,jj,Xg,method)

    Mc,fc = _poisson_cmat(zm,xm,lm,jj,cfp,cfl,cfx)
    PP = jnp.linalg.solve(Mc,fc)

    Ns,Nl,Nz = zm.Ns,len(jj),zm.Nz
    Pi = jnp.r_[jnp.zeros(Nl),PP[:Ns*Nl]].reshape((Ns+1,Nl))
    cfg = cfp + jnp.sum(
        cfl[:,0]*Pi[:-1,:,None] + cfl[:,1]*Pi[1:,:,None],axis=1,
    )
    cfg = cfg.reshape((Ns,Nl,Nz))

    Px = jnp.r_[Pi[-1],PP[Ns*Nl:]].reshape((xm.Ns+1,Nl))
    cgx = jnp.sum(
        cfx[:,0]*Px[:-1,:,None] + cfx[:,1]*Px[1:,:,None],axis=1,
    ).reshape((xm.Ns,Nl,xm.Nz))

    phi = zm.c2g(mdot(lm.d0[:,jj],cfg,axis=1),axis=-1)
    phx = zm.c2g(mdot(lm.d0[:,jj],cgx,axis=1),axis=-1)
    return phi,phx

# @jit(static_argnames=('method',))
def loc_poi_solve(zm,smap,lm,jj,rho,Lg=None,method='scan',G4pi=4*jnp.pi):

    r2rho = smap.rr**2 * rho
    if method=='vmap':
        if Lg is None: Lg = glob_lap_mat(zm,smap,lm,jj)

        fph= glob_poisson_fp(r2rho,lm,jj,G4pi)
        cfp= vmap(jnp.linalg.solve)(Lg,fph)

        fd = glob_lap_fd(zm,jj)
        cfl= vmap(vmap(vmap(jnp.linalg.solve,(None,0)),(None,0)))(Lg,fd)

    elif method=='scan':
        def body(c,i):
            Ll = loc_lap_mat(i,zm,smap,lm,jj)

            fpl= _proj_loc_poisson_fp(r2rho[i],lm,jj,G4pi)
            cpl= jnp.linalg.solve(Ll,fpl)

            fl = loc_lap_fd(i,zm,jj)
            cll= vmap(vmap(jnp.linalg.solve,(None,0)),(None,0))(Ll,fl)
            return c,(cpl,cll)

        cfp,cfl= lax.scan(body,init=(None,),xs=jnp.arange(zm.Ns))[1]

    return cfp,cfl

# @jit(static_argnames=('method',))
def loc_lap_solve(zm,smap,lm,jj,Lg=None,method='vmap'):

    if method=='vmap':
        if Lg is None: Lg = glob_lap_mat(zm,smap,lm,jj)
        fd = glob_lap_fd(zm,jj)
        cfl= vmap(vmap(vmap(jnp.linalg.solve,(None,0)),(None,0)))(Lg,fd)

    elif method=='scan':
        def body(c,i):
            Ll = loc_lap_mat(i,zm,smap,lm,jj)
            fl = loc_lap_fd(i,zm,jj)
            return c,vmap(vmap(jnp.linalg.solve,(None,0)),(None,0))(Ll,fl)
        cfl= lax.scan(body,init=(None,),xs=jnp.arange(zm.Ns))[1]
    return cfl

def glob_lap_mat(zm,smap,lm,jj):
    return vmap(_build_loc_lap_mat,(0,0,None,None))(zm,smap,lm,jj)

def loc_lap_mat(idx,zm,smap,lm,jj):
    zm_idx  = tree_map(lambda x: x[idx],zm)
    smap_idx= tree_map(lambda x: x[idx],smap)
    return _build_loc_lap_mat(zm_idx,smap_idx,lm,jj)

def glob_lap_fd(zm,jj):
    return vmap(_build_loc_lap_drhs,(0,None))(zm,jj)

def loc_lap_fd(idx,zm,jj):
    zm_idx = tree_map(lambda x: x[idx],zm)
    return _build_loc_lap_drhs(zm_idx,jj)

def glob_poisson_fp(r2rho,lm,jj,G4pi=4*jnp.pi):
    return vmap(_proj_loc_poisson_fp,(0,None,None,None))(r2rho,lm,jj,G4pi)

def _build_loc_lap_mat(zm,smap,lm,jj):

    Nz = zm.Nz
    Nl = len(jj)
    ll = lm.ll[jj]
    li = jnp.arange(Nl)

    L = kprj(0,0,
        mpncc(pyy(smap.r2gz,jj,jj,lm),zm.d2) \
      + mpncc(
            pyy(smap.r2Pz,jj,jj,lm) \
          - pyt(2*smap.rrt/smap.rrz,jj,jj,lm),
            zm.d1,
        ),
        nv=1,
    ) \
    - kdlt(0,0,zm.d0,jj,jj,ll*(ll+1),nv=1)

    # Local Dirichlet BC's. Since Laplace's equation has the general
    # solution A*r^l + B/r^(l+1), a lefthand boundary including r==0 is
    # overwritten with homogeneous Neumann BCs for l==0:
    ldbc = kdlt(0,0,zm.d0,jj,jj,jnp.ones_like(jj),nv=1)
    lnbc = kdlt(0,0,zm.d1,jj,jj,jnp.ones_like(jj),nv=1)
    rl0 = (zm.zz[0]==0)*(ll==0)[:,None] * jnp.ones((Nl,Nl*Nz),dtype=jnp.int64)
    L = L.at[li*Nz].set(0).at[(li+1)*Nz - 1].set(0)
    L = L.at[li*Nz].set(lax.select(rl0,lnbc[li*Nz],ldbc[li*Nz]))
    L = L.at[(li+1)*Nz - 1].set(ldbc[(li+1)*Nz - 1])

    return L

def _build_loc_lap_drhs(zm,jj):

    Nl = len(jj)
    lb = jnp.arange(Nl) * zm.Nz
    bci= jnp.array((lb,lb + zm.Nz - 1))

    fz = jnp.zeros(Nl*zm.Nz)
    fd = vmap(vmap(lambda i: fz.at[i].set(1.)))(bci)

    mask = jnp.array((zm.zz[0]!=0,True))

    return mask[:,None,None] * fd

def _proj_loc_poisson_fp(r2rho,lm,jj,G4pi=4*jnp.pi):
    fp_loc = jnp.einsum(
        'i,ij,ik',2*jnp.pi*lm.mw,lm.d0[:,jj],G4pi*r2rho,
    )
    fp_loc = fp_loc.at[:,0].set(0).at[:,-1].set(0)
    return fp_loc.flatten()

def _poisson_cmat(zm,xm,lm,jj,cfp,cfl,cfx):
    '''
    static condensation matrix construction for local solutions to Poisson's
    equation

    Inputs:
        zm      zmesh instance corresponding to domain decomp [Ns,Nz]
        xm      zmesh instance corresponding to outer domain w/[Nsx,Nzx]
        lm      lmesh instance w/Nt grid-pts
        jj      indices of spherical harmonics included in lm expansion
        cfp     particular solution w/inhom RHS, hom. BCs (shape [Ns,Nl*Nz])
        cfl     homogeneous solutions w/inhom. BCs (shape [Ns,2,Nl,Nl*Nz])
        cfx     homogeneous exterior solutions BCs (shape [Nsx,2,Nl,Nl*Nzx])
    Outputs:
        M       condensation matrices for X,P amplitudes (shape [Ns*Nl,Ns*Nl])
        fc      RHS vector associated with Neumann data from particular sol
    '''
    ll = lm.ll[jj]
    Nl,Ns,Nz = len(jj),zm.Ns,zm.Nz

    # Neumann data extraction
    dPp = zm.c2d(jnp.moveaxis(cfp.reshape((Ns,Nl,Nz)),-1,1),axis=1)

    cl = jnp.moveaxis(cfl.reshape((Ns,2,Nl,Nl,Nz)).T,-1,0)
    dPl,dPr = jnp.moveaxis(zm.c2d(cl,axis=1),-1,0)

    cx = jnp.moveaxis(cfx.reshape((xm.Ns,2,Nl,Nl,xm.Nz)).T,-1,0)
    xPL,xPR = jnp.moveaxis(xm.c2d(cx,axis=1),-1,0)

    # matrix construction
    M = block_diags(dPl[1:-1,-1],shift=-1) \
       +block_diags(dPr[:-1,-1] - dPl[1:,0]) \
       -block_diags(dPr[1:-1,0], shift=1)

    fc = (dPp[1:,0] - dPp[:-1,-1]).flatten()

    # external matching
    pad = xm.Ns*Nl + Nl
    M = lax.pad(
        operand=M,
        padding_value=lax.dtype(M).type(0),
        padding_config=((0,pad,0),(0,pad,0)),
    )
    fc = jnp.r_[fc,jnp.zeros(pad)]

    # final entry excluded by 1:-1 above
    M = M.at[(Ns-2)*Nl:(Ns-1)*Nl,(Ns-1)*Nl:Ns*Nl].set(-dPr[-1,0])

    # continuity of potential gradient
    M = M.at[(Ns-1)*Nl:Ns*Nl,(Ns-2)*Nl:(Ns+1)*Nl].add(
        jnp.concatenate(
            (dPl[-1,-1],dPr[-1,-1] - xPL[0,0],-xPR[0,0]),axis=1,
        )
    )
    fc= fc.at[(Ns-1)*Nl:Ns*Nl].add(-dPp[-1,-1])

    # continuity of gradient in external potential. First the terms
    # involving outermost interface value from the interior solution:
    M = M.at[Ns*Nl:(Ns+1)*Nl,(Ns-1)*Nl:Ns*Nl].set(xPL[0,-1])

    # extended continuity of gradient in outer potential:
    M = M.at[Ns*Nl:-Nl,Ns*Nl:-Nl].set(
        block_diags(xPL[1:-1,-1],shift=-1)  \
      + block_diags(xPR[:-1,-1] - xPL[1:,0])
    )
    M = M.at[Ns*Nl:,Ns*Nl:].subtract(
        block_diags(xPR[1:,0],shift=1)
    )

    # outer BC
    M = M.at[-Nl:,-2*Nl:].set(
        jnp.concatenate(
            (xPL[-1,-1],xPR[-1,-1] + jnp.diag(ll+1)/xm.zz[-1,-1]),
            axis=1,
        )
    )
    return M,fc
