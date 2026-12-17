# Module: matrices
# Purpose: build system matrices for linearized oscillation equations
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
from jax import vmap,jit
from jax.lax import select,scan,cond
from jax.tree_util import tree_map
from sport.projection import *
from sport.lmeshes import wave_lbasis_evals
from sport.array_utils import meshg
from sport.viscous import *

############################################################################
# RHS vector init and conditioning
############################################################################

def hom_osc_fp(fp,zm,eqm,jj,mus=None,mub=None):

    Nl,N = len(jj),zm.Nz
    lb = jnp.arange(Nl) * N * 5

    inc0,shBC,szBC = _glob_osc_BC_flags(zm,eqm,mus,mub)

    # inhom. RHS forcing is zeroed out at both interior and exterior
    # boundaries (to allow for global BCs at external boundaries), unlike
    # inhom. DBCs for local sols to hom. problem (for which inhom. DBCs are
    # only applied at interior interfaces)
    fph = fp.reshape(zm.Ns,Nl*5*N)
    fph = fph.at[:,lb].set(0)
    fph = select(szBC,fph.at[:,lb+N-1].set(0),fph.at[:-1,lb+N-1].set(0))
    fph = select(shBC,fph.at[:,lb+N].set(0),fph)
    fph = select(shBC,fph.at[:,lb+2*N-1].set(0),fph)
    fph = select(shBC,fph.at[:,lb+2*N].set(0),fph)
    fph = select(shBC,fph.at[:,lb+3*N-1].set(0),fph)
    fph = select(inc0,fph.at[0,lb+3*N].set(0),fph)
    return fph.at[:,lb+4*N].set(0).at[:,lb+5*N-1].set(0)

def _glob_osc_BC_flags(zm,eqm,mus,mub):
    include_zero = (zm.zz[0,0]==0)
    surf_rhp = jnp.logical_and(jnp.all(eqm.rho[-1]!=0),jnp.all(eqm.pp[-1]!=0))
    shear_BCs= (mus is not None)
    if mub is not None:
        bulk_srf_BCs = jnp.any(mub[-1,:,-1]!=0)
    else:
        bulk_srf_BCs = False
    surfz_BC = jnp.logical_or(surf_rhp,jnp.logical_or(shear_BCs,bulk_srf_BCs))
    return include_zero, shear_BCs, surfz_BC

def glob_osc_fh(zm,eqm,jj,mus=None,mub=None):
    '''
    builds the Ns*4*Nl RHS vectors needed to compute Ns*4*Nl local solutions
    satisfying 4 different Dirichlet BCs in each sub-domain
    '''
    return vmap(_loc_osc_fh,in_axes=(0,0,None,None,None))(zm,eqm,jj,mus,mub)

def loc_osc_fh(idx,zm,eqm,jj,mus=None,mub=None):
    '''
    builds the 4*Nl RHS vectors needed to compute 4*Nl local solutions
    satisfying 4 different Dirichlet BCs in a single sub-domain
    '''
    zm_idx = tree_map(lambda x: x[idx],zm)
    eqm_idx = tree_map(lambda x: x[idx],eqm)
    return _loc_osc_fh(zm_idx,eqm,jj,mus,mub)

############################################################################
# vmapped matrix building across all subdomains
############################################################################

def glob_osc_linmats(zm,imap,eqm,lm,jj,jt,Om=None,gm=None,mus=None,mub=None):
    Ag,Bg,Cg,BL,BU = glob_osc_mats(zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub)
    iax = (0,0,0,None,None)

    if imap is None:
        Ll,Rl = vmap(vmap(_lin_qep_mats,iax),iax)(Ag,Bg,Cg,0,0)
        if BL is not None:
            Z = jnp.zeros_like(BL)
            LL,_ = vmap(vmap(_lin_qep_mats,iax),iax)(Z,BL,Z,0,1)
            LU,_ = vmap(vmap(_lin_qep_mats,iax),iax)(Z,BU,Z,0,1)
        else:
            LL,LU = [None]*2
    else:
        Ll,Rl = vmap(_qep_ikron,in_axes=iax)(Ag,Bg,Cg,len(jj),zm.Nz)
        LL,LU = [None]*2

    return Ll,Rl,LL,LU

def glob_osc_sysmat(sg,zm,imap,eqm,lm,jj,jt,Om=None,gm=None,mus=None,mub=None):
    Ag,Bg,Cg,BL,BU = glob_osc_mats(zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub)
    if BL is not None or BU is not None: BL,BU = sg*BL,sg*BU
    return sg**2*Ag + sg*Bg + Cg,BL,BU

def glob_osc_mats(zm,imap,eqm,lm,jj,jt,Om=None,gm=None,mus=None,mub=None):
    uno = jnp.ones_like(eqm.rho)
    msi = mus if mus is None else mus*uno
    mbi = mub if mub is None else mub*uno
    iax = (0,0,0,*[None]*5,mus if mus is None else 0,mub if mub is None else 0)

    if imap is None:
        A,B,C,BL,BU = vmap(_sph_mats,in_axes=iax[1:])(zm,eqm,lm,jj,jt,Om,gm,msi,mbi)
    else:
        rig = jnp.all(eqm.Om==eqm.Om[0,0,0])
        A,B,C = vmap(_gen_mats,in_axes=iax)(zm,imap,eqm,lm,jj,jt,rig,gm,msi,mbi)
        BL,BU = None,None

    return A,B,C,BL,BU

###############################################################################
######################################################### local matrix building
###############################################################################

def loc_osc_linmats(idx,zm,imap,eqm,lm,jj,jt,Om=None,gm=None,mus=None,mub=None):

    Al,Bl,Cl,BL,BU = loc_osc_mats(idx,zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub)

    if imap is None:
        Ll,Rl = vmap(_lin_qep_mats,(0,0,0,None,None))(Al,Bl,Cl,0,0)
        if BL is not None:
            Z = jnp.zeros_like(BL)
            # R mats are always zero, since the Coriolis operator only
            # contributes to B, so they can be ignored here
            LL,_ = vmap(_lin_qep_mats,(0,0,0,None,None))(Z,BL,Z,0,1)
            LU,_ = vmap(_lin_qep_mats,(0,0,0,None,None))(Z,BU,Z,0,1)
        else:
            LL,LU = [None]*2
    else:
        Ll,Rl = _qep_ikron(Al,Bl,Cl,len(jj),zm.Nz)
        LL,LU = [None]*2

    return Ll,Rl,LL,LU

def _qep_ikron(Al,Bl,Cl,Nl,Nz):

    # translates matrices with kronecker ordering Nq*Nl*Nv*Nz->Nl*Nq*Nv*Nz,
    # where Nq=2 comes from the QEP linearization
    ellshape = (Nl,Nz*5,Nl,Nz*5)
    Al = Al.reshape(ellshape)
    Bl = Bl.reshape(ellshape)
    Cl = Cl.reshape(ellshape)

    ii = jnp.arange(Nl)
    ii,jj = meshg(ii,ii)
    ii = ii[:,None,:,None] * jnp.ones_like(Al)
    jj = jj[:,None,:,None] * jnp.ones_like(Al)

    Ll,Rl = vmap(
        vmap(_lin_qep_mats,in_axes=0,out_axes=0),in_axes=2,out_axes=2,
    )(Al,Bl,Cl,ii,jj)

    return Ll.reshape(Nl*Nz*10,Nl*Nz*10), Rl.reshape(Nl*Nz*10,Nl*Nz*10)

def _lin_qep_mats(A,B,C,i,j):
    Z = jnp.zeros_like(B)
    I = select(i==j,jnp.eye(B.shape[0],dtype=B.dtype),Z)
    return jnp.block([[B,C],[I,Z]]),jnp.block([[-A,Z],[Z,I]])

def loc_osc_sysmat(idx,sg,zm,imap,eqm,lm,jj,jt,Om=None,gm=None,mus=None,mub=None):
    Al,Bl,Cl,BL,BU = loc_osc_mats(idx,zm,imap,eqm,lm,jj,jt,Om,gm,mus,mub)
    Ml = sg**2*Al + sg*Bl + Cl
    if BL is not None or BU is not None:
        BL,BU = sg*BL,sg*BU
    return Ml,BL,BU

def loc_osc_mats(idx,zm,imap,eqm,lm,jj,jt,Om=None,gm=None,mus=None,mub=None):

    zm_idx = tree_map(lambda x: x[idx],zm)
    eqm_idx = tree_map(lambda x: x[idx],eqm)
    mvi = mus if mus is None else mus[idx]
    mbi = mub if mub is None else mub[idx]

    if imap is None:
        A,B,C,BL,BU = _sph_mats(zm_idx,eqm_idx,lm,jj,jt,Om,gm,mvi,mbi)
    else:
        imap_idx = tree_map(lambda x: x[idx],imap)
        rig = jnp.all(eqm.Om==eqm.Om[0,0,0])
        A,B,C = _gen_mats(zm_idx,imap_idx,eqm_idx,lm,jj,jt,rig,gm,mvi,mbi)
        BL,BU = None,None

    return A,B,C,BL,BU

############################################################################
# main building functions
############################################################################

def _loc_osc_fh(zm,eqm,jj,mus,mub):

    Nl,N= len(jj),zm.Nz
    lb = jnp.arange(Nl) * N * 5

    r0,abv_r0,blw_srf,srf,srf_rhp,shBC,_ = _local_BC_flags(zm,eqm,mus,mub)

    fz = jnp.zeros(Nl*N*5)
    bci= jnp.array((
        lb,    lb+N-1,   # local DBC on an/global vanishing normal stress
        lb+4*N,lb+5*N-1, # local DBC/global regularity on phn
    ))

    # for local solutions to hom. problem, inhom DBCs are only applied
    # at interior interfaces, *except* for grav. potential at surface
    if shBC:
        visc_bci = jnp.array((
            lb+N,  lb+2*N-1, # local DBC on bn/global BC on spheroidal stress
            lb+2*N,lb+3*N-1, # local DBC on cn/global BC on toroidal stress
        ))
        bci = jnp.r_[bci,visc_bci]

        # inhomogeneous RHS excluded above r=0/below zeta=1 (except for phi)
        mask = jnp.array((
            abv_r0,blw_srf,abv_r0,True,
            abv_r0,blw_srf,abv_r0,blw_srf,
        ))
    else:
        mask = jnp.array((abv_r0,blw_srf,abv_r0,True))

    fh = vmap(vmap(lambda i: fz.at[i].set(1.)))(bci)
    return mask[:,None,None] * fh

def _local_BC_flags(zm,eqm,mus,mub):
    r0 = (zm.zz[0]==0)
    abv_r0 = (zm.zz[0]!=0)
    blw_srf = (zm.zz[-1]<1.)
    srf = (zm.zz[-1]==1.)

    srf_rhp = jnp.logical_and(srf,
        jnp.logical_and(jnp.all(eqm.rho[:,-1]>0),jnp.all(eqm.pp[:,-1]>0)),
    )

    shBC = (mus is not None)
    if shBC:
        srf_mus = jnp.logical_and(srf,jnp.any(mus[:,-1]>0))
    else:
        srf_mus = False

    if mub is not None:
        srf_mub = jnp.logical_and(srf,jnp.any(mub[:,-1]>0))
    else:
        srf_mub = False

    srf_stress = jnp.logical_or(srf_rhp,jnp.logical_or(srf_mus,srf_mub))
    return r0,abv_r0,blw_srf,srf,srf_rhp,shBC,srf_stress

def _sph_mats(zm,eqm,lm,jj,jt,Om,gm,mus,mub):

    # TODO: replace this global init of (tri-)diagonal blocks w/local funcs for
    # single ells (which can then be vmapped or scanned over)

    # convenience:
    N,Nm = zm.Nz,lm.Nm
    ll = lm.ll[jj]
    lt = lm.ll[jt]
    lp1= ll*(ll+1)
    lt1= lt*(lt+1)
    ul = jnp.ones_like(ll)
    Nl = len(ll)
    rinv = jnp.where(zm.zz==0,0,1./zm.zz)
    ri2 = rinv*rinv
    rr2= zm.zz**2

    # boolean flags for selecting boundary conditions
    r0,abv_r0,blw_srf,srf,srf_rhp,shBC,srf_stress = _local_BC_flags(zm,eqm,mus,mub)

    # equatorial profiles (no projection needed):
    Gr = eqm.ggz[lm.Nm] # r_zeta -> 1 for non-rotating
    cA2= eqm.cA2[lm.Nm]
    Ar = eqm.AAz[lm.Nm]
    rho= eqm.rho[lm.Nm]
    drh= eqm.drh[lm.Nm]
    Gm1= eqm.Gm1[lm.Nm]
    pp = eqm.pp[ lm.Nm]

    # matrix diagonal blocks (one for each ell):
    A = krij(0,0,zm.d0)[None,:,:] * ul[:,None,None] \
      + krij(1,1,zm.d0*zm.zz[:,None]) * jnp.where(ll==0,1.,lp1)[:,None,None] \
      + krij(2,2,zm.d0*zm.zz[:,None]) * jnp.where(lt==0,1.,lt1)[:,None,None]

    C = krij(0,0,zm.d1 @ zm.g2M(Gr))[None,:,:] \
       +krij(0,3,zm.d1 @ zm.g2M(cA2)-Ar[:,None]*zm.d0)[None,:,:] \
       -krij(0,4,zm.d1)[None,:,:] \
       +krij(1,0,Gr[:,None]*zm.d0)[None,:,:]*lp1[:,None,None] \
       +krij(1,3,cA2[:,None]*zm.d0)[None,:,:]*lp1[:,None,None] \
       -krij(1,4,zm.d0)[None,:,:]*lp1[:,None,None] \
       +krij(3,0,zm.d1 + 2*rinv[:,None]*zm.d0)[None,:,:] \
       -krij(3,1,rinv[:,None]*zm.d0)[None,:,:] * lp1[:,None,None] \
       -krij(3,3,zm.d0)[None,:,:] \
       +krij(4,0,4*jnp.pi*(rr2*drh)[:,None]*zm.d0)[None,:,:] \
       +krij(4,3,4*jnp.pi*(rr2*rho)[:,None]*zm.d0)[None,:,:] \
       +krij(4,4,rr2[:,None]*zm.d2 + 2*zm.zz[:,None]*zm.d1)[None,:,:] \
       -krij(4,4,zm.d0)[None,:,:] * lp1[:,None,None]

    # viscous modification
    if (mus is not None) or (mub is not None):
        if (mus is None) and (mub is not None):
            muc = mub
            mus = jnp.zeros_like(muc)
        elif (mus is not None) and (mub is None):
            mub = jnp.zeros_like(mus)
            muc = -2.*mus/3.
        elif (mus is not None) and (mub is not None):
            muc = mub - 2.*mus/3.

        nus = nu_from_mu(zm,eqm,mus)[Nm]
        nuc = nu_from_mu(zm,eqm,muc)[Nm]
        dmrs= dmurh(zm,eqm,mus)[Nm]
        dmrc= dmurh(zm,eqm,muc)[Nm]
        mus,mub,muc = mus[Nm],mub[Nm],muc[Nm]

        ftr = krij(0,0,
                nus[:,None]*zm.d2 \
                + 2.*(nus*rinv + dmrs)[:,None]*zm.d1 \
                - 2.*(nus*ri2)[:,None]*zm.d0
            )[None,:,:] \
            - lp1[:,None,None]*krij(0,0,(nus*ri2)[:,None]*zm.d0)[None,:,:] \
            + lp1[:,None,None]*krij(0,1,2.*(nus*ri2)[:,None]*zm.d0)[None,:,:] \
            + krij(0,3,
                (nus + nuc)[:,None]*zm.d1 \
                + dmrc[:,None]*zm.d0
            )[None,:,:]

        fts = lp1[:,None,None]*krij(1,0,(nus*2.*rinv + dmrs)[:,None]*zm.d0)[None,:,:] \
            + lp1[:,None,None]*krij(1,1,
                (nus*zm.zz)[:,None]*zm.d2 \
                + 2.*nus[:,None]*zm.d1 \
                + (zm.zz*dmrs)[:,None]*zm.d1 \
                - dmrs[:,None]*zm.d0
            )[None,:,:] \
            - (lp1**2)[:,None,None]*krij(1,1,(nus*rinv)[:,None]*zm.d0)[None,:,:] \
            + lp1[:,None,None]*krij(1,3,(nus + nuc)[:,None]*zm.d0)[None,:,:]

        ftt = lt1[:,None,None]*krij(2,2,
                (nus*zm.zz)[:,None]*zm.d2 \
                + 2.*nus[:,None]*zm.d1 \
                + (zm.zz*dmrs)[:,None]*zm.d1
                - dmrs[:,None]*zm.d0
            )[None,:,:] \
            - (lt1**2)[:,None,None]*krij(2,2,(nus*rinv)[:,None]*zm.d0)[None,:,:]

        B = -1.j*(ftr + fts + ftt)

    else:
        B = jnp.zeros_like(A)

    # frictional damping
    if gm is not None: B = B + 1.j*gm*A

    # Coriolis force:
    if Om is None:
        BL,BU = None,None
        BD = jnp.zeros_like(B)
    else:
        BL,BD,BU = _rig_sph_coriolis(
            zm,Om,lm,jj,jt,r0,abv_r0,blw_srf,srf_rhp,srf_stress,shBC,
        )
    B = B + BD

    # local inner Dirichlet BC on a_n for r>0
    adbc = krij(0,0,zm.d0)[None,:,:] * ul[:,None,None]
    A = select(r0,A,A.at[:,0].set(0))
    B = select(r0,B,B.at[:,0].set(0))
    C = select(r0,C,C.at[:,0].set(adbc[:,0]))

    # local outer Dirichlet BC on displacement if zout<1
    A = select(blw_srf,A.at[:,N-1].set(0),A)
    B = select(blw_srf,B.at[:,N-1].set(0),B)
    C = select(blw_srf,C.at[:,N-1].set(adbc[:,N-1]),C)

    # at surface, impose vanishing div xi if finite rho_surf,p_surf!=0,
    # (equiv to vanishing Lagrangian pressure perturbation in that case)
    Ddbc = krij(0,3,(pp*Gm1)[:,None]*zm.d0)[None,:,:] * ul[:,None,None]
    A = select(srf_rhp,A.at[:,N-1].set(0),A)
    B = select(srf_rhp,B.at[:,N-1].set(0),B)
    C = select(srf_rhp,C.at[:,N-1].set(Ddbc[:,N-1]),C)

    # b_0=0 at r==0 (zeroed out by factor of r in EoM)
    b0bc = krij(1,1,zm.d0)[None,:,:]*jnp.where(ll==0,1.,0)[:,None,None]
    C = select(r0,C.at[:,N].add(b0bc[:,N]),C)

    # c_n=0 at r=0 for inviscid
    cdbc = krij(2,2,zm.d0)[None,:,:]*ul[:,None,None]
    A = select(r0,A.at[:,2*N].set(0),A)
    B = select(r0,B.at[:,2*N].set(0),B)
    C = select(r0,C.at[:,2*N].set(cdbc[:,2*N]),C)

    # global regularity condition a_l=b_l*l at rin==0
    rgbc = krij(3,0,zm.d0)[None,:,:] * ul[:,None,None] \
         - krij(3,1,zm.d0)[None,:,:] * ll[:,None,None]
    A = select(r0,A.at[:,3*N].set(0),A)
    C = select(r0,C.at[:,3*N].set(rgbc[:,3*N]),C)

    # local inner Dirichlet BC/global interior regularity on potential:
    pdbc= krij(4,4,zm.d0)
    A = A.at[:,4*N].set(0)
    C = C.at[:,4*N].set(pdbc[:,4*N])
    C = select(jnp.logical_and(r0,ll[0]==0),
        C.at[0,4*N].set(krij(4,4,zm.d1)[4*N]),C,
    )

    # local outer Dirichlet BC on interior potential
    A = A.at[:,5*N-1].set(0)
    C = C.at[:,5*N-1].set(pdbc[5*N-1])

    if (mus is not None) or (mub is not None):
        zTbB =-2.j*krij(0,0,mus[:,None]*zm.d1)[None,:,:] * ul[:,None,None] \
              -1.j*krij(0,3,muc[:,None]*zm.d0)[None,:,:] * ul[:,None,None]

        sTbB =-1.j*(
            krij(1,0,rinv[:,None]*zm.d0) \
            + krij(1,1,zm.d1 - rinv[:,None]*zm.d0)
        )[None,:,:] * ul[:,None,None]

        tTbB =-1.j*krij(2,2,zm.d1 - rinv[:,None]*zm.d0)[None,:,:]*ul[:,None,None]

        if shBC:
            # at r=0, supplement regularity a_l=l*b_l with a_l=0
            A = select(r0,A.at[:,0].set(0),A)
            B = select(r0,B.at[:,0].set(0),B)
            C = select(r0,C.at[:,0].set(adbc[:,0]),C)

        # at r=R, replace D=0 with DBC on total stress if P,rho!=0, or mu!=0
        # if p=rho=mu=0, replace with inviscid EoM
        A = select(srf_stress,A.at[:,N-1].set(0),A)
        B = select(srf_stress,B.at[:,N-1].set(zTbB[:,N-1]),B)
        C = select(srf_stress,C.at[:,N-1].set(Ddbc[:,N-1]),C)

        # DBCs on b_n for 0<r<R, inviscid EoM at r=0, zero stress (or
        # inviscid EoM if rho=P=mu=0) at r=R
        if shBC:
            bdbc = krij(1,1,zm.d0)[None,:,:]*ul[:,None,None]
            A = select(r0,A,A.at[:,N].set(0))
            B = B.at[:,N].set(0)
            C = select(r0,C,C.at[:,N].set(bdbc[:,N]))

            A = select(blw_srf,A.at[:,2*N-1].set(0),A)
            B = select(blw_srf,B.at[:,2*N-1].set(0),B)
            C = select(blw_srf,C.at[:,2*N-1].set(bdbc[:,2*N-1]),C)

            A = select(srf_stress,A.at[:,2*N-1].set(0),A)
            B = select(srf_stress,B.at[:,2*N-1].set(sTbB[:,2*N-1]),B)
            C = select(srf_stress,C.at[:,2*N-1].set(0),C)

            # DBCs on c_n for 0<=r<R, zero stress at r=R
            A = A.at[:,2*N].set(0)
            B = B.at[:,2*N].set(0)
            C = C.at[:,2*N].set(cdbc[:,2*N])

            A = select(blw_srf,A.at[:,3*N-1].set(0),A)
            B = select(blw_srf,B.at[:,3*N-1].set(0),B)
            C = select(blw_srf,C.at[:,3*N-1].set(cdbc[:,3*N-1]),C)

            A = select(srf_stress,A.at[:,3*N-1].set(0),A)
            B = select(srf_stress,B.at[:,3*N-1].set(tTbB[:,3*N-1]),B)
            C = select(srf_stress,C.at[:,3*N-1].set(0),C)

    return A,B,C,BL,BU

def _qell(ll,mm):
    return jnp.sqrt((ll**2 - mm**2)/(4*ll**2 - 1.))

def _coriolis_decoy(zm,Om,lm,jj,jt,r0,blw_srf,srf_rhp,srf_stress,shBC):
    return BL,BD,BU

def _rig_sph_coriolis(zm,Om,lm,jj,jt,r0,abv_r0,blw_srf,srf_rhp,srf_stress,shBC):

    ll = lm.ll[jj]
    lt = lm.ll[jt]
    ul = jnp.ones_like(ll)

    lp1= ll*(ll+1)
    lt1= lt*(lt+1)

    ql = _qell(ll,  lm.mm)
    qt = _qell(lt,  lm.mm)
    ql1= _qell(ll+1,lm.mm)
    qlt= _qell(lt,  lm.mm)
    qt1= _qell(lt+1,lm.mm)

    shift = lt[0] - ll[0]

    # lower diagonal blocks (calls to select choose between different
    # toroidal index shifts for the c_l expansion)
    # TODO: remove redundant recalc of identical terms
    Om2d0 = 2.*Om*zm.d0
    Om2rd0= Om2d0*zm.zz[:,None]
    Lf = krij(0,2,Om2d0 )[None,:,:] * (ql*(ll-1))[:,None,None] \
       + krij(1,2,Om2rd0)[None,:,:] * (ql*(ll-1)*(ll+1))[:,None,None] \
       - krij(2,0,Om2rd0)[None,:,:] * (ql*(ll+1))[:,None,None] \
       + krij(2,1,Om2rd0)[None,:,:] * (ql*(ll-1)*(ll+1))[:,None,None]

    Lp = krij(0,2,Om2d0 )[None,:,:] * (ql*(ll-1))[:,None,None] \
       + krij(1,2,Om2rd0)[None,:,:] * (ql*(ll-1)*(ll+1))[:,None,None]

    Lm =-krij(2,0,Om2rd0)[None,:,:] * (qlt*(lt+1))[:,None,None] \
       + krij(2,1,Om2rd0)[None,:,:] * (qlt*(lt-1)*(lt+1))[:,None,None]

    LL = select(shift==0,Lf,select(shift==1,Lp,Lm))

    m2Omd0 = 2.*lm.mm*Om*zm.d0
    m2Omrd0= m2Omd0*zm.zz[:,None]
    DD = (
            krij(0,1,m2Omd0) \
            + krij(1,0,m2Omrd0) + krij(1,1,m2Omrd0) \
            + krij(2,2,m2Omrd0)
        )[None,:,:]*ul[:,None,None]

    Dp =-krij(0,2,Om2d0 )[None,:,:] * (ql1*(ll+2))[:,None,None] \
       + krij(1,2,Om2rd0)[None,:,:] * (ql1*(ll+2)*ll)[:,None,None] \
       - krij(2,0,Om2rd0)[None,:,:] * (qt*(lt+1))[:,None,None] \
       + krij(2,1,Om2rd0)[None,:,:] * (qt*(lt-1)*(lt+1))[:,None,None]

    Dm = krij(0,2,Om2d0 )[None,:,:] * (ql*(ll-1))[:,None,None] \
       + krij(1,2,Om2rd0)[None,:,:] * (ql*(ll-1)*(ll+1))[:,None,None] \
       + krij(2,0,Om2rd0)[None,:,:] * (qt1*lt)[:,None,None] \
       + krij(2,1,Om2rd0)[None,:,:] * (qt1*(lt+2)*lt)[:,None,None]

    DD = select(shift==0,DD,select(shift==1,DD+Dp,DD+Dm))

    Uf =-krij(0,2,Om2d0 )[None,:,:] * (ql1*(ll+2))[:,None,None] \
       + krij(1,2,Om2rd0)[None,:,:] * (ql1*(ll+2)*ll)[:,None,None] \
       + krij(2,0,Om2rd0)[None,:,:] * (ql1*ll)[:,None,None] \
       + krij(2,1,Om2rd0)[None,:,:] * (ql1*(ll+2)*ll)[:,None,None]

    Up = krij(2,0,Om2rd0)[None,:,:] * (qt1*lt)[:,None,None] \
       + krij(2,1,Om2rd0)[None,:,:] * (qt1*(lt+2)*lt)[:,None,None]

    Um =-krij(0,2,Om2d0 )[None,:,:] * (ql1*(ll+2))[:,None,None] \
       + krij(1,2,Om2rd0)[None,:,:] * (ql1*(ll+2)*ll)[:,None,None]

    UU = select(shift==0,Uf,select(shift==1,Up,Um))

    # BC row-zeroing
    N = zm.Nz
    intr_or_shBC = jnp.logical_or(abv_r0,shBC)
    LL = select(intr_or_shBC,LL.at[:,0].set(0),LL)
    DD = select(intr_or_shBC,DD.at[:,0].set(0),DD)
    UU = select(intr_or_shBC,UU.at[:,0].set(0),UU)

    intr_or_ssts = jnp.logical_or(blw_srf,srf_stress)
    LL = select(intr_or_ssts,LL.at[:,N-1].set(0),LL)
    DD = select(intr_or_ssts,DD.at[:,N-1].set(0),DD)
    UU = select(intr_or_ssts,UU.at[:,N-1].set(0),UU)

    LL = select(shBC,LL.at[:,N].set(0),LL)
    DD = select(shBC,DD.at[:,N].set(0),DD)
    UU = select(shBC,UU.at[:,N].set(0),UU)

    shBC_or_ssts = jnp.logical_or(shBC,srf_stress)
    LL = select(shBC_or_ssts,LL.at[:,2*N-1].set(0),LL)
    DD = select(shBC_or_ssts,DD.at[:,2*N-1].set(0),DD)
    UU = select(shBC_or_ssts,UU.at[:,2*N-1].set(0),UU)

    r0_or_shBC = jnp.logical_or(r0,shBC)
    LL = select(r0_or_shBC,LL.at[:,2*N].set(0),LL)
    DD = select(r0_or_shBC,DD.at[:,2*N].set(0),DD)
    UU = select(r0_or_shBC,UU.at[:,2*N].set(0),UU)

    LL = select(shBC_or_ssts,LL.at[:,3*N-1].set(0),LL)
    DD = select(shBC_or_ssts,DD.at[:,3*N-1].set(0),DD)
    UU = select(shBC_or_ssts,UU.at[:,3*N-1].set(0),UU)

    return LL[1:],DD,UU[:-1]

def _gen_mats(zm,imap,eqm,lm,jj,jt,rig,gm,mus,mub):
    '''
    Builds system matrices representing differential operators within a
    subdomain, for equations expressed in terms of contravariant cpts of the
    Lagrangian displacement.

    Inputs:
        zm      zmesh instance  (pytree of zeta mesh w/Ns,Nz)
        imap    sphMap instance (pytree of coordinate arrays w/shape [Ns,Nt,Nz])
        eqm     axiEqm instance (pytree of equilibrium arrays w/shape [Ns,Nt,Nz])
        lm      lmesh instance with mg=0 (to match eqm.lm), and mm corr. to mode
        jj      spheroidal harmonic indices (array of shape [Nl])
        jt      toroidal harmonic indices (array of shape [Nl])
    Ouputs:
        A       operator mult. by quadratic freq (shape [Nl*5*Nz,Nl*5*Nz])
        B       operator mult. by linear freq (shape [Nl*5*Nz,Nl*5*Nz])
        C       operator not mult. by freq (shape [Nl*5*Nz,Nl*5*Nz])
    '''
    # for convenience:
    N  = zm.Nz
    Nm = imap.Nm
    ll = lm.ll[jj]
    lp1= ll*(ll + 1)
    ul = jnp.ones_like(jj)
    Nl = len(jj)
    lb = jnp.arange(Nl) * N * 5

    rti =-imap.gtz*imap.rr*imap.rrz # r_theta/r
    rrrz= imap.rr/imap.rrz
    rt2r=-imap.gtz*imap.rr*imap.rrt # r_theta^2/r/r_zeta

    # sigma^2 operator
    A = kprj(0,0,mpncc(pyy(imap.rrz,jj,jj,lm),zm.d0)) \
      + kprj(0,1,mpncc(pyt(rti,jj,jj,lm),zm.d0)) \
      - kprj(0,2,mpncc(pyp(rti,jj,jt,lm),zm.d0)) \
      \
      + kprj(1,0,mpncc(pty(imap.rrt,jj,jj,lm),zm.d0)) \
      + kprj(1,1,mpncc(plh(rrrz,jj,jj,lm) + ptt(rt2r,jj,jj,lm),zm.d0)) \
      + kprj(1,2,mpncc(pxx(rrrz,jj,jt,lm) - ptp(rt2r,jj,jt,lm),zm.d0)) \
      \
      + kprj(2,0,mpncc(ppy(imap.rrt,jt,jj,lm),zm.d0)) \
      + kprj(2,1,mpncc(pxx(rrrz,jt,jj,lm) + ppt(rt2r,jt,jj,lm),zm.d0)) \
      + kprj(2,2,mpncc(plh(rrrz,jt,jt,lm) + ppp(rt2r,jt,jt,lm),zm.d0))

    # sigma (Coriolis) operator
    Tht= (imap.rr*imap.Mu + imap.Ss*imap.rrt) / imap.rrz
    B =-kprj(0,1,mpncc(pyp(2*eqm.Om*imap.Ss,jj,jj,lm),zm.d0)) \
      + kprj(0,2,mpncc(pyt(2*eqm.Om*imap.Ss,jj,jt,lm),zm.d0)) \
      \
      + kprj(1,0,mpncc(ppy(2*eqm.Om*imap.Ss*imap.rr,jj,jj,lm),zm.d0)) \
      + kprj(1,1,mpncc(pxx(2*eqm.Om*Tht,jj,jj,lm),zm.d0)) \
      + kprj(1,2,mpncc(plh(2*eqm.Om*Tht,jj,jt,lm),zm.d0)) \
      \
      + kprj(2,0,mpncc(pty(2*eqm.Om*imap.Ss*imap.rr,jt,jj,lm),zm.d0)) \
      + kprj(2,1,mpncc(plh(2*eqm.Om*Tht,jt,jj,lm),zm.d0)) \
      + kprj(2,2,mpncc(pxx(2*eqm.Om*Tht,jt,jt,lm),zm.d0))

    # sigma^0 operator
    Gr = eqm.ggz / imap.rrz
    Gtr= jnp.where(imap.rr==0,0,eqm.ggt/imap.rr/imap.rrz)
    # diverges at r=0 -> needs to be overwritten w/BCs
    rinv = jnp.where(imap.rr==0,0,1./imap.rr)
    rhrz = eqm.rho * imap.rr / imap.rrz
    rhdrt= eqm.rho * (imap.rrt/imap.rrz - imap.rr*imap.rrtz/imap.rrz**2)
    C = kprj(0,0,dpncc(pyy(Gr,jj,jj,lm),zm.d1,zm)) \
      + kprj(0,1,dpncc(pyt(Gtr,jj,jj,lm),zm.d1,zm)) \
      - kprj(0,2,dpncc(pyp(Gtr,jj,jt,lm),zm.d1,zm)) \
      + kprj(0,3,
            dpncc(pyy(eqm.cA2,jj,jj,lm),zm.d1,zm) \
           -mpncc(pyy(eqm.AAz,jj,jj,lm),zm.d0) \
        ) \
      - kdlt(0,4,zm.d1,jj,jj,ul) \
      \
      + kprj(1,0,mpncc(pyy(Gr,jj,jj,lm)*lp1[:,None,None],zm.d0)) \
      + kprj(1,1,mpncc(pyt(Gtr,jj,jj,lm)*lp1[:,None,None],zm.d0)) \
      - kprj(1,2,mpncc(pyp(Gtr,jj,jt,lm)*lp1[:,None,None],zm.d0)) \
      + kprj(1,3,mpncc(
          pyy(eqm.cA2,jj,jj,lm)*lp1[:,None,None] - pty(eqm.AAt,jj,jj,lm),zm.d0,
        )) \
      - kdlt(1,4,zm.d0,jj,jj,lp1) \
      \
      - kprj(2,3,mpncc(ppy(eqm.AAt,jt,jj,lm),zm.d0)) \
      \
      + kdlt(3,0,zm.d1,jj,jj,ul) \
      + kprj(3,0,mpncc(pyy(2.*imap.rrz*rinv,jj,jj,lm),zm.d0)) \
      - kprj(3,1,mpncc(
          pyy(rinv,jj,jj,lm)*lp1[None,:,None] \
          + pyt(imap.gtz*imap.rrz,jj,jj,lm),
          zm.d0,
        )) \
      + kprj(3,2,mpncc(pyp(imap.gtz*imap.rrz,jj,jt,lm),zm.d0)) \
      - kprj(3,3,mpncc(pyy(imap.rrz,jj,jj,lm),zm.d0)) \
      \
      + 4*jnp.pi*kprj(4,0,mpncc(pyy(imap.rr**2*eqm.drh/imap.rrz,jj,jj,lm),zm.d0)) \
      + 4*jnp.pi*kprj(4,1,mpncc(
          pyy(rhrz,jj,jj,lm)*lp1[None,:,None] \
          - pyt(rhdrt,jj,jj,lm) - plh(rhrz,jj,jj,lm),
          zm.d0,
        )) \
      + 4*jnp.pi*kprj(4,2,mpncc(
          pyp(rhdrt,jj,jt,lm) - pxx(rhrz,jj,jt,lm),zm.d0,
        )) \
      + 4*jnp.pi*kprj(4,3,mpncc(pyy(imap.rr**2*eqm.rho,jj,jj,lm),zm.d0)) \
      + kprj(4,4,
            mpncc(pyy(imap.r2gz,jj,jj,lm),zm.d2) \
          + mpncc(
              pyy(imap.r2Pz,jj,jj,lm) - pyt(2*imap.rrt/imap.rrz,jj,jj,lm),zm.d1,
            )
        ) \
      - kdlt(4,4,zm.d0,jj,jj,lp1)

    # # IBP -> equiv to b_n,c_n terms above
    # + 4*jnp.pi*kprj(4,1,mpncc(pyt(eqm.rho*eqm.drt*imap.rr/imap.rrz,jj,jj,lm),zm.d0)) \
    # - 4*jnp.pi*kprj(4,2,mpncc(pyp(eqm.rho*eqm.drt*imap.rr/imap.rrz,jj,jt,lm),zm.d0)) \

    # frictional damping modifier
    if gm is not None: B = B + 1.j*gm*A

    # differential rotation modifiers
    Bd,Cd = cond(rig,_diff_decoy,_diff_mats,zm,imap,eqm,lm,jj,jt,gm,mub)
    B = B + Bd
    C = C + Cd

    # viscous modifiers
    if (mus is not None) or (mub is not None):
        Bv,pzzS,pspS,ptrS,mus,muc = _visc_mats(zm,imap,eqm,lm,jj,jt,mus,mub)
        B = B + Bv

    r0,abv_r0,blw_srf,srf,srf_rhp,shBC,srf_stress = _local_BC_flags(zm,eqm,mus,mub)

    # local inner Dirichlet BC on a_n for r>0
    adbc = kdlt(0,0,zm.d0,jj,jj,ul)
    A = select(r0,A,A.at[lb].set(0))
    B = select(r0,B,B.at[lb].set(0))
    C = select(r0,C,C.at[lb].set(adbc[lb]))

    # local outer Dirichlet BC on displacement if zout<1
    A = select(blw_srf,A.at[lb+N-1].set(0),A)
    B = select(blw_srf,B.at[lb+N-1].set(0),B)
    C = select(blw_srf,C.at[lb+N-1].set(adbc[lb+N-1]),C)

    # div xi=0 at surface if p_surf!=0,rho_surf!=0. This will produce bad
    # local solutions to the homogeneous problem with a_n=1 at the surface,
    # but the amplitudes for those solutions will then be set to zero anyway
    Ddbc= kdlt(0,3,zm.d0,jj,jj,ul)
    A = select(srf_rhp,A.at[lb+N-1].set(0),A)
    B = select(srf_rhp,B.at[lb+N-1].set(0),B)
    C = select(srf_rhp,C.at[lb+N-1].set(Ddbc[lb+N-1]),C)

    # b_0 = 0 at all radii
    A = select(ll[0]==0,A.at[N:2*N].set(0),A)
    B = select(ll[0]==0,B.at[N:2*N].set(0),B)
    C = select(ll[0]==0,C.at[N:2*N].set(0).at[N:2*N,N:2*N].set(jnp.eye(N)),C)

    # c_n=0 at r=0 for inviscid
    cdbc = kdlt(2,2,zm.d0,jj,jj,ul)
    A = select(r0,A.at[lb+2*N].set(0),A)
    B = select(r0,B.at[lb+2*N].set(0),B)
    C = select(r0,C.at[lb+2*N].set(cdbc[lb+2*N]),C)

    # global regularity condition a_l=b_l*l at rin==0
    Rpol = imap.rrz[0,0]
    rgbc = kdlt(3,0,zm.d0,jj,jj,ul) - kdlt(3,1,zm.d0,jj,jj,ll)/Rpol
    A = select(r0,A.at[lb+3*N].set(0),A)
    B = select(r0,B.at[lb+3*N].set(0),B)
    C = select(r0,C.at[lb+3*N].set(rgbc[lb+3*N]),C)

    # local inner Dirichlet BC on potential for l>0 or r>0, Neumann for l=r=0
    pdbc= kdlt(4,4,zm.d0,jj,jj,ul)
    A = A.at[lb+4*N].set(0)
    B = B.at[lb+4*N].set(0)
    C = C.at[lb+4*N].set(pdbc[lb+4*N])
    rl0 = jnp.logical_and(r0,ll[0]==0)
    C = select(rl0,C.at[4*N].set(kdlt(4,4,zm.d1,jj,jj,ul)[4*N]),C)

    # local outer Dirichlet BC on interior potential
    A = A.at[lb+5*N-1].set(0)
    B = B.at[lb+5*N-1].set(0)
    C = C.at[lb+5*N-1].set(pdbc[lb+5*N-1])

    if shBC or mub is not None:
        zTbB =-1.j*kprj(0,3,mpncc(pyy(imap.gzz*muc,jj,jj,lm),zm.d0))
        sTbB =-1.j*kprj(0,3,mpncc(pty(imap.gtz*muc,jj,jj,lm),zm.d0))
        tTbB =-1.j*kprj(0,3,mpncc(ppy(imap.gtz*muc,jt,jj,lm),zm.d0))
        if shBC:
            zTbB-= 1.j*op_to_mat(pzzS[None],nv=5,nvo=5)
            sTbB-= 1.j*op_to_mat(pspS[None],nv=5,nvo=5)
            tTbB-= 1.j*op_to_mat(ptrS[None],nv=5,nvo=5)
        DPdbc= kprj(0,3,mpncc(pyy(eqm.pp*eqm.Gm1*imap.gzz,jj,jj,lm),zm.d0))

        if shBC:
            # add specified a_l=0 at r=0
            A = select(r0,A.at[lb].set(0),A)
            B = select(r0,B.at[lb].set(0),B)
            C = select(r0,C.at[lb].set(adbc[lb]),C)

        # at r=R, replace D=0 with DBC on total stress (normal cpt)
        A = select(srf_stress,A.at[lb+N-1].set(0),A)
        B = select(srf_stress,B.at[lb+N-1].set(zTbB[lb+N-1]),B)# .at[lb+N-1].set(B[lb+N-1].real))
        C = select(srf_stress,C.at[lb+N-1].set(DPdbc[lb+N-1]),C)

        # for differential rotation, doppler shift needs to be applied to stress BC
        if mub is not None:
            shift = 1.j*kprj(0,3,mpncc(pyy(imap.gzz*muc*lm.mm*eqm.Om,jj,jj,lm),zm.d0))
            srf_diff = jnp.logical_and(srf_stress,jnp.any(eqm.dOz))
            C = select(srf_diff,C.at[lb+N-1].add(shift[lb+N-1]),C)

        if shBC:
            # DBCs on b_n for 0<r<R, inviscid EoM at r=0, zero stress (or
            # inviscid EoM if rho=P=mu=0) at r=R (indexing in sTbB is because
            # op_to_mat currently places on first row)
            bdbc = kdlt(1,1,zm.d0,jj,jj,ul)
            A = select(r0,A,A.at[lb+N].set(0))
            B = B.at[lb+N].set(0)
            C = select(r0,C,C.at[lb+N].set(bdbc[lb+N]))

            A = select(blw_srf,A.at[lb+2*N-1].set(0),A)
            B = select(blw_srf,B.at[lb+2*N-1].set(0),B)
            C = select(blw_srf,C.at[lb+2*N-1].set(bdbc[lb+2*N-1]),C)

            A = select(srf_stress,A.at[lb+2*N-1].set(0),A)
            B = select(srf_stress,B.at[lb+2*N-1].set(sTbB[lb+N-1]),B)
            C = select(srf_stress,C.at[lb+2*N-1].set(0),C)

            # DBCs on c_n for 0<r<R, vanishing toroidal projection at r=0,R
            A = A.at[lb+2*N].set(0)
            B = B.at[lb+2*N].set(0)
            C = C.at[lb+2*N].set(cdbc[lb+2*N])

            A = select(blw_srf,A.at[lb+3*N-1].set(0),A)
            B = select(blw_srf,B.at[lb+3*N-1].set(0),B)
            C = select(blw_srf,C.at[lb+3*N-1].set(cdbc[lb+3*N-1]),C)

            A = select(srf_stress,A.at[lb+3*N-1].set(0),A)
            B = select(srf_stress,B.at[lb+3*N-1].set(tTbB[lb+N-1]),B)
            C = select(srf_stress,C.at[lb+3*N-1].set(0),C)

    return A,B,C

############################################################################
###################################################### differential rotation
############################################################################

def _diff_decoy(zm,imap,eqm,lm,jj,jt,gm,mub):
    # decoy function to avoid doing unecessary differential rot projections
    Ntot = len(jj) * 5 * zm.Nz
    Z = jnp.zeros((Ntot,Ntot))
    Zb = Z if (gm is None) and (mub is None) else Z + 0.j
    return Z,Zb

def _diff_mats(zm,imap,eqm,lm,jj,jt,gm,mub):

    rti =-imap.gtz*imap.rr*imap.rrz # r_theta/r
    rrrz= imap.rr/imap.rrz
    rt2r=-imap.gtz*imap.rr*imap.rrt # r_theta^2/r/r_zeta

    # Doppler boosts to B (Coriolis operator) matrix (projection of same
    # terms from A mat, but with factor of -2*m*Om)
    mOm = lm.mm*eqm.Om
    m2Om = 2.*mOm
    Bd = - kprj(0,0,mpncc(pyy(m2Om*imap.rrz,jj,jj,lm),zm.d0)) \
         - kprj(0,1,mpncc(pyt(m2Om*rti,jj,jj,lm),zm.d0)) \
         + kprj(0,2,mpncc(pyp(m2Om*rti,jj,jt,lm),zm.d0)) \
         - kprj(1,0,mpncc(pty(m2Om*imap.rrt,jj,jj,lm),zm.d0)) \
         - kprj(1,1,mpncc(plh(m2Om*rrrz,jj,jj,lm) + ptt(m2Om*rt2r,jj,jj,lm),zm.d0)) \
         - kprj(1,2,mpncc(pxx(m2Om*rrrz,jj,jt,lm) - ptp(m2Om*rt2r,jj,jt,lm),zm.d0)) \
         - kprj(2,0,mpncc(ppy(m2Om*imap.rrt,jt,jj,lm),zm.d0)) \
         - kprj(2,1,mpncc(pxx(m2Om*rrrz,jt,jj,lm) + ppt(m2Om*rt2r,jt,jj,lm),zm.d0)) \
         - kprj(2,2,mpncc(plh(m2Om*rrrz,jt,jt,lm) + ppp(m2Om*rt2r,jt,jt,lm),zm.d0))

    # addendum to C operator includes both Doppler boosts from both A and
    # B mats, as well as direct terms involving Omega gradients
    mOsq = (lm.mm*eqm.Om)**2
    Tht = (imap.rr*imap.Mu + imap.Ss*imap.rrt) / imap.rrz
    dzO2= 2.*eqm.Om*eqm.dOz
    dtO2= 2.*eqm.Om*eqm.dOt
    Cd = kprj(0,0,mpncc(pyy(mOsq*imap.rrz,jj,jj,lm),zm.d0)) \
       + kprj(0,1,mpncc(pyt(mOsq*rti,jj,jj,lm),zm.d0)) \
       - kprj(0,2,mpncc(pyp(mOsq*rti,jj,jt,lm),zm.d0)) \
       + kprj(1,0,mpncc(pty(mOsq*imap.rrt,jj,jj,lm),zm.d0)) \
       + kprj(1,1,mpncc(plh(mOsq*rrrz,jj,jj,lm) + ptt(mOsq*rt2r,jj,jj,lm),zm.d0)) \
       + kprj(1,2,mpncc(pxx(mOsq*rrrz,jj,jt,lm) - ptp(mOsq*rt2r,jj,jt,lm),zm.d0)) \
       + kprj(2,0,mpncc(ppy(mOsq*imap.rrt,jt,jj,lm),zm.d0)) \
       + kprj(2,1,mpncc(pxx(mOsq*rrrz,jt,jj,lm) + ppt(mOsq*rt2r,jt,jj,lm),zm.d0)) \
       + kprj(2,2,mpncc(plh(mOsq*rrrz,jt,jt,lm) + ppp(mOsq*rt2r,jt,jt,lm),zm.d0)) \
       \
       + kprj(0,1,mpncc(pyp(m2Om*eqm.Om*imap.Ss,jj,jj,lm),zm.d0)) \
       - kprj(0,2,mpncc(pyt(m2Om*eqm.Om*imap.Ss,jj,jt,lm),zm.d0)) \
       - kprj(1,0,mpncc(ppy(m2Om*eqm.Om*imap.Ss*imap.rr,jj,jj,lm),zm.d0)) \
       - kprj(1,1,mpncc(pxx(m2Om*eqm.Om*Tht,jj,jj,lm),zm.d0)) \
       - kprj(1,2,mpncc(plh(m2Om*eqm.Om*Tht,jj,jt,lm),zm.d0)) \
       - kprj(2,0,mpncc(pty(m2Om*eqm.Om*imap.Ss*imap.rr,jt,jj,lm),zm.d0)) \
       - kprj(2,1,mpncc(plh(m2Om*eqm.Om*Tht,jt,jj,lm),zm.d0)) \
       - kprj(2,2,mpncc(pxx(m2Om*eqm.Om*Tht,jt,jt,lm),zm.d0)) \
       \
       - kprj(0,0,mpncc(pyy(imap.rr*imap.Ss**2*dzO2,jj,jj,lm),zm.d0)) \
       - kprj(0,1,mpncc(pyt(imap.Ss**2*dtO2,jj,jj,lm),zm.d0)) \
       + kprj(0,2,mpncc(pyp(imap.Ss**2*dtO2,jj,jt,lm),zm.d0)) \
       - kprj(1,0,mpncc(pty(imap.rr*imap.Ss*Tht*dzO2,jj,jj,lm),zm.d0)) \
       - kprj(1,1,mpncc(ptt(imap.Ss*Tht*dtO2,jj,jj,lm),zm.d0)) \
       + kprj(1,2,mpncc(ptp(imap.Ss*Tht*dtO2,jj,jt,lm),zm.d0)) \
       - kprj(2,0,mpncc(ppy(imap.rr*imap.Ss*Tht*dzO2,jt,jj,lm),zm.d0)) \
       - kprj(2,1,mpncc(ppt(imap.Ss*Tht*dtO2,jt,jj,lm),zm.d0)) \
       - kprj(2,2,mpncc(ppp(imap.Ss*Tht*dtO2,jt,jt,lm),zm.d0))

    # boost for frictional damping (1.j*A mat already added to B in mats_gen)
    if gm is not None:
        r2sdOr = imap.rr**2*imap.Ss*eqm.dOz/imap.rrz
        rsdOt = imap.rr*imap.Ss*eqm.dOt/imap.rrz
        Cd = Cd + 1.j*gm*(0.5*Bd \
           - kprj(1,0,mpncc(ppy(r2sdOr,jj,jj,lm),zm.d0)) \
           - kprj(1,1,mpncc(ppt(rsdOt,jj,jj,lm),zm.d0)) \
           - kprj(1,2,mpncc(ppp(rsdOt,jj,jt,lm),zm.d0)) \
           - kprj(2,0,mpncc(pty(r2sdOr,jt,jj,lm),zm.d0)) \
           - kprj(2,1,mpncc(ptt(rsdOt,jt,jj,lm),zm.d0)) \
           + kprj(2,2,mpncc(ptp(rsdOt,jt,jt,lm),zm.d0)) \
        )

    if mub is not None:
        dlrz = jnp.where(eqm.rho==0,0,eqm.drh/eqm.rho)
        nub= nu_from_mu(zm,eqm,mub)
        dmb= dmurh(zm,eqm,mub)
        lp1= lm.ll[jj]*(lm.ll[jj]+1)
        Cd = Cd + 1.j*(
            kprj(0,3,mpncc(pyy(nub*mOm,jj,jj,lm),zm.d1)) \
           +kprj(0,3,mpncc(pyy(dmb*mOm,jj,jj,lm),zm.d0)) \
           +kprj(0,3,mpncc(pyy(nub*lm.mm*eqm.dOz,jj,jj,lm),zm.d0)) \
           +kprj(1,3,mpncc(pyy(nub*mOm,jj,jj,lm)*lp1[:,None,None],zm.d0)) \
           +kprj(1,3,mpncc(pty(nub*mOm*eqm.drt,jj,jj,lm),zm.d0)) \
           +kprj(2,3,mpncc(ppy(nub*mOm*eqm.drt,jt,jj,lm),zm.d0))
        )

    return Bd, Cd

############################################################################
################################################################## viscosity
############################################################################

def _visc_mats(zm,imap,eqm,lm,jj,jt,mus,mub):

    if (mus is None) and (mub is not None):
        muc = mub
    elif (mus is not None) and (mub is None):
        muc = -2.*mus/3.
    elif (mus is not None) and (mub is not None):
        muc = mub - 2.*mus/3.

    ll = lm.ll[jj]
    lp1= ll*(ll+1)

    if mus is None:
        pzzS,pspS,ptrS = [None]*3
        Ntot = len(jj)*5*zm.Nz
        Bv = jnp.zeros((Ntot,Ntot),dtype=jnp.complex128)
    else:
        pfs,pzzS,pspS,ptrS = proj_fvs(zm,imap,eqm,lm,jj,jt,mus)
        Bv = op_to_mat(pfs,nv=5,nvo=5)

    # bulk viscous terms
    dlrz = jnp.where(eqm.rho==0,0,eqm.drh/eqm.rho)
    nuc= nu_from_mu(zm,eqm,muc)
    dmc= dmurh(zm,eqm,muc)
    Bv = Bv - 1.j*(
        kprj(0,3,mpncc(pyy(nuc,jj,jj,lm),zm.d1)) \
       +kprj(0,3,mpncc(pyy(dmc,jj,jj,lm),zm.d0)) \
       +kprj(1,3,mpncc(pyy(nuc,jj,jj,lm)*lp1[:,None,None],zm.d0)) \
       +kprj(1,3,mpncc(pty(nuc*eqm.drt,jj,jj,lm),zm.d0)) \
       +kprj(2,3,mpncc(ppy(nuc*eqm.drt,jt,jj,lm),zm.d0))
    )
    return Bv, pzzS, pspS, ptrS, mus, muc
