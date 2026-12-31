# Module: barotropes
# Purpose: barotropic model instantiation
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
from jax import jit,vmap,Array
from jax.lax import cond,select,dynamic_slice
from functools import partial
from scipy.interpolate import pchip_interpolate
from typing import Union,Callable
from sport.poisson import compute_sphi,poissolve_spheroidal
from sport.flattening import compute_flattening_spherical
from sport.surfaces import extract_surfaces,diff_surf,relax_ext_surf
from sport.interpolation import latiterp,linterp,finterp,aaaterp_np
from sport.equilibria import build_axiEqm
from sport.coordinates import build_sphMap
from sport.array_utils import mdot
from sport.chebyshev import glb_grid
from sport.zmeshes import build_chebyshev_zmesh,build_cardinal_zmesh,zmesh
from sport.lmeshes import build_lmesh,lmesh
from sport.aaa import maprox,build_batch_aaa,build_aaa,aaaProx
from sport.aaa import build_aaa_np,aaa_wghts_np,batch_aaa_np
from sport.fdiff import compute_dfdx
from sport.func_utils import fundict
from sport.barycentric import bareval

############################################################################
# functions for barotropic model init from smooth 1D profile
############################################################################

baro_stat = (
    'Nz','flat_itmax','surfaaa_itmax','zbasis',
)

# @jit(static_argnames=flatten_statics)
def baroflatten(
    Nz: int,
    rm: zmesh,
    lm: lmesh,
    bp: maprox,
    op: maprox,
    lidx: Array,
    intr: Array,
    nsrf: Union[float,None]=None,
    Om_dyn: bool=True,
    dtol: float=1e-6,
    flattol: float=1e-13,
    iface_hv: Union[Array,None]=None,
    Ns: Union[int,None]=None,
    surftol: float=1e-6,
    flat_itmax: int=500,
    surf_itype: int=1,
    surfaaa_itmax: int=30,
    zbasis: str='cardinal',
    **kwargs,
):

    # flattening calculation
    II = op.z2v_lat(rm.zz[:,None,:]*lm.ss[None,:,None],var='II',axl=1)
    rho,HH,itr,err,Hc,MM,GG = compute_flattening_spherical(
        rm=rm,lm=lm,bp=bp,II=II,lidx=lidx,intr=intr,Om_dyn=Om_dyn,
        atol=flattol,itmax=flat_itmax,
    )

    # enthalpy isocontour extraction
    if iface_hv is None:
        iface_hv = glb_grid(2*Ns+1)[:Ns+1].at[-1].set(0)
    else:
        iface_hv = jnp.sort(iface_hv)[::-1]
        Ns = iface_hv.size - 1

    SS,Sx,Rp,Rpx = extract_surfaces(
        rm=rm,lm=lm,ff=HH[:len(intr)],
        fc=iface_hv,
        itype=surf_itype,
        itmax=surfaaa_itmax,
        rtol=surftol,
    )

    zm,xm,imap,xmap = meshes(Nz,lm,SS,Sx,Rp,Rpx,zbasis)

    # thermodynamic profiles on new coordinate mapping
    H,Hz,Ht,Hzt = transfer_enthalpy(
        rm,intr,zm,lm,imap.rr,imap.rrz,imap.rrt,imap.rrtz,HH,surf_itype,
    )

    rho,pp,Gm1,cA2,gm,ggz,ggt,drh,drt,AAz,AAt = eqm_from_H(
        H,Hz,Ht,Hzt,bp,GG[-1],MM[-1],nsrf,zm.zz,
    )

    # rotation profile and derivatives on new coordinate mapping
    Rcyl = imap.rr * lm.ss[None,:,None]
    Om = op.z2v_lat(Rcyl,var='Om',axl=1)
    Om = jnp.where(abs(Om-Om[0,0,0])<1e-14,Om[0,0,0]*jnp.ones_like(Om),Om)

    dOR = op.z2dv_lat(Rcyl,var='Om',axl=1)
    dOR = jnp.where(abs(dOR)<1e-11,jnp.zeros_like(dOR),dOR)
    dOz = imap.rrz * lm.ss[None,:,None] * dOR
    dOt =(imap.rrt * lm.ss[None,:,None] + imap.rr * lm.mu[None,:,None]) * dOR

    # init eqm pytree
    eqm = build_axiEqm(
        imap,Om,rho,pp,H/GG[-1]/MM[-1],Gm1,gm,cA2,
        ggz,ggt,drh,drt,AAz,AAt,dOz,dOt,
    )

    return zm, xm, lm, imap, xmap, eqm, bp, op, err, Hc, GG, MM

def meshes(Nz,lm,SS,Sx,Rp,Rpx,zbasis):
    zin = (Rp/Rp[-1]).at[-1].set(1.).at[0].set(0)
    zout= (Rpx/Rp[-1]).at[0].set(1.)
    if zbasis=='chebyshev':
        zm = build_chebyshev_zmesh(Nz=Nz,interfaces=zin)
        xm = build_chebyshev_zmesh(Nz=Nz,interfaces=zout)
    elif zbasis=='cardinal':
        zm = build_cardinal_zmesh(Nz=Nz,interfaces=zin)
        xm = build_cardinal_zmesh(Nz=Nz,interfaces=zout)
    imap = build_sphMap(zm,lm,SS,jnp.diff(Rp),Rp[-1])
    xmap = build_sphMap(xm,lm,Sx,jnp.diff(Rpx),Rp[-1])
    return zm,xm,imap,xmap

def transfer_enthalpy(rm,intr,zm,lm,ri,riz,rit,ritz,HH,itype):

    H = latiterp(
        rsrc=rm.zz[:len(intr),1:],
        fsrc=HH[:len(intr),lm.Nm:,1:],
        rdst=ri[:,lm.Nm:],
        in_axes=(None,1,1),
        out_axes=1,
        itype=itype,
    )

    # enforce symmetry
    H = jnp.concatenate((H[:,1:][:,::-1],H),axis=1)
    H = H.at[-1,:,-1].set(0).at[0,:,0].set(1.)

    # enforce constancy on isocontours
    lat_avg = jnp.mean(H,axis=1)
    H = H.at[:,:,-1].set(lat_avg[:,-1][:,None])
    H = H.at[:,:,0].set(lat_avg[:,0][:,None])

    # interpolate partial derivatives computed in spherical coordinates
    # on the model mesh, rather than differentiating interpolated profile
    HHr= rm.g2d(HH,axis=-1)
    Hr = latiterp(
        rsrc=rm.zz[:len(intr),1:],fsrc=HHr[:len(intr),lm.Nm:,1:],
        rdst=ri[:,lm.Nm:],in_axes=(None,1,1),out_axes=1,itype=itype,
    )
    Hr = jnp.concatenate((Hr[:,1:][:,::-1],Hr),axis=1)
    Hz = Hr * riz
    avg= (Hz[1:,:,0] + Hz[:-1,:,-1])/2.
    Hz = Hz.at[1:,:,0].set(avg).at[:-1,:,-1].set(avg)
    Hz = Hz.at[0,:,0].set(0)

    # theta deriv
    HHt_sph = -lm.ss[None,:,None] * mdot(lm.d1,lm.g2c(HH,axis=1),axis=1)
    Ht_sph = latiterp(
        rsrc=rm.zz[:len(intr),1:],fsrc=HHt_sph[:len(intr),lm.Nm:,1:],
        rdst=ri[:,lm.Nm:],in_axes=(None,1,1),out_axes=1,itype=itype,
    )
    Ht_sph = jnp.concatenate((-Ht_sph[:,1:][:,::-1],Ht_sph),axis=1)
    Ht = Ht_sph + (rit / riz) * Hz
    Ht = Ht.at[:,:,0].set(0).at[:,:,-1].set(0)
    Ht = jnp.where(abs(Ht)<1e-11,jnp.zeros_like(Ht),Ht)

    # mixed zeta/theta
    HHrt_sph = -lm.ss[None,:,None] * mdot(lm.d1,lm.g2c(HHr,axis=1),axis=1)
    HHrr = rm.g2d(HHr,axis=-1)
    Hrt_sph = latiterp(
        rsrc=rm.zz[:len(intr),1:],fsrc=HHrt_sph[:len(intr),lm.Nm:,1:],
        rdst=ri[:,lm.Nm:],in_axes=(None,1,1),out_axes=1,itype=itype,
    )
    Hrr = latiterp(
        rsrc=rm.zz[:len(intr),1:],fsrc=HHrr[:len(intr),lm.Nm:,1:],
        rdst=ri[:,lm.Nm:],in_axes=(None,1,1),out_axes=1,itype=itype,
    )
    Hrt_sph = jnp.concatenate((-Hrt_sph[:,1:][:,::-1],Hrt_sph),axis=1)
    Hrr = jnp.concatenate((Hrr[:,1:][:,::-1],Hrr),axis=1)
    Hzt = riz*Hrt_sph + ritz*Hr + rit*riz*Hrr
    Hzt = jnp.where(abs(Hzt)<1e-11,jnp.zeros_like(Hzt),Hzt)

    return H,Hz,Ht,Hzt

def eqm_from_H(H,Hz,Ht,Hzt,bp,G,M,nsrf,zz):

    rho= jnp.abs(bp.z2v_lat(H,var='rh',axl=1))/M
    pp = jnp.abs(bp.z2v_lat(H,var='pp',axl=1))/M/M/G
    Gm1= bp.z2v_lat(H,var='G1',axl=1)
    gm = bp.z2v_lat(H,var='gm',axl=1)
    cA2= Gm1 * pp / rho

    drhodH = bp.z2dv_lat(H,var='rh',axl=1)/M
    drh= drhodH * Hz
    drt= drhodH * Ht / rho

    # for rho=0 at surface, d_theta ln rho should asymptote to n_eff*H_zt/Hz
    drt= select(jnp.any(rho[-1,:,-1]==0),
        drt.at[-1,:,-1].set((nsrf*Hzt/Hz)[-1,:,-1]),drt,
    )

    ggz= Hz/M/G
    ggt= Ht/M/G
    rho= select(jnp.any(jnp.abs(rho)[-1,:,-1]<1e-12),rho.at[-1,:,-1].set(0),rho)
    pp = select(jnp.any(jnp.abs(rho)[-1,:,-1]<1e-12),pp.at[-1,:,-1].set(0),pp)
    cA2= select(jnp.any(jnp.abs(rho)[-1,:,-1]<1e-12),cA2.at[-1,:,-1].set(0),cA2)

    AAz= ggz * (1. - Gm1/gm)
    AAt= ggt * (1. - Gm1/gm)

    return rho,pp,Gm1,cA2,gm,ggz,ggt,drh,drt,AAz,AAt

# @jit(static_argnames=("itmax",))
def baroprox(rm,rh1,pp1,Gm1,gm1,Nsi,rtol=1e-11,itmax=20):

    ph0 = compute_sphi(rho=rh1,rm=rm)

    Hc0 = ph0[Nsi-1,-1] - ph0[0,0]
    HH0 = 1. - (ph0 - ph0[0,0])/Hc0

    GG0 = rh1[0,0]/Hc0 # computed --before-- normalizing rho
    rh0 = rh1/rh1[0,0]
    MM0 = jnp.sum(rh0 * rm.zz**2 * rm.zw) * 4 * jnp.pi

    prof= jnp.array([rh0,pp1/Hc0/Hc0/GG0,Gm1,gm1])

    # retain surface point so that it is interpolated, rather than approx.
    ffb =jnp.concatenate(
        (prof[:,:Nsi,1:-1].reshape((4,Nsi*(rm.Nz-2))),prof[:,Nsi-1,-1:]),axis=1,
    )
    zzb = jnp.r_[HH0[:Nsi,1:-1].flatten(),HH0[Nsi-1,-1]]

    # ctol is only required for cleaning up poles, which aren't used here
    ha = build_batch_aaa(
        ffb=ffb,zzb=zzb,batch_axes=(0,None),
        rtol=rtol,ctol=0,itmax=itmax,
    )
    return maprox(
        ha.zz,ha.ff,ha.zj,ha.wj,ha.fj,ha.dfj,
        ha.pol,ha.res,ha.zer,ha.mxe,ha.jdx,
        z0=HH0,f0=prof,
        vax={'rh':0,'pp':1,'G1':2,'gm':3},
        cst={'GG':GG0,'MM':MM0,'Hc':Hc0},
    )

# @jit(static_argnames=("itmax",))
def omprox(rm,Om1d,rtol=1e-11,itmax=10):

    II,r2o = cond(
        jnp.amax(jnp.abs(Om1d-Om1d[0,0]))<1e-13,
        partial(_rigid_II,itmax=itmax),
        partial(_diff_II,itmax=itmax),
        rm,Om1d,
    )
    r2i = build_aaa(ff=II[:,1:-1],zz=rm.zz[:,1:-1],rtol=rtol,ctol=0,itmax=itmax)
    return maprox(
        zz = r2o.zz,
        ff = jnp.array([r2o.ff, r2i.ff]),
        zj = jnp.array([r2o.zj, r2i.zj]),
        wj = jnp.array([r2o.wj, r2i.wj]),
        fj = jnp.array([r2o.fj, r2i.fj]),
        dfj= jnp.array([r2o.dfj,r2i.dfj]),
        pol= jnp.array([r2o.pol,r2i.pol]),
        res= jnp.array([r2o.res,r2i.res]),
        zer= jnp.array([r2o.zer,r2i.zer]),
        mxe= jnp.array([r2o.mxe,r2i.mxe]),
        jdx= jnp.array([r2o.jdx,r2i.jdx]),
        z0 = rm.zz,
        f0 = jnp.array([Om1d,II]),
        vax= {'Om':0,'II':1},
        cst= {},
    )

def _rigid_II(rm,Om1,itmax):
    pad = (0,itmax - 1)
    r2o = aaaProx(
        zz = rm.zz[:,1:-1].flatten(),
        ff = Om1[:,1:-1].flatten(),
        zj = jnp.pad(jnp.array([1.]),pad),
        wj = jnp.pad(jnp.array([1.]),pad),
        fj = jnp.pad(jnp.array([Om1[-1,-1]]),pad),
        dfj= jnp.pad(jnp.array([0.]),pad),
        pol= jnp.pad(jnp.array([-1.0e30 + 0.j]),(0,itmax),constant_values=-1e30),
        res= jnp.pad(jnp.array([-1.0e30 + 0.j]),(0,itmax),constant_values=-1e30),
        zer= jnp.pad(jnp.array([-1.0e30 + 0.j]),(0,itmax),constant_values=-1e30),
        mxe= jnp.pad(jnp.array([0.]),pad),
        jdx= jnp.pad(jnp.array([1]),pad),
    )
    return -0.5*rm.zz**2*Om1**2,r2o

def _diff_II(rm,Om1,itmax):

    r2o = build_aaa(ff=Om1[:,1:-1],zz=rm.zz[:,1:-1],itmax=itmax)

    # TODO: modify to allow analytical specification of potential
    ww = rm.xw[:,:,None] * rm.zz[:,None,:] / 2.
    yy = (1. - rm.xx)[:,:,None] * rm.zz[:,None,:] / 2.
    Omt= r2o.eval(yy).reshape(yy.shape) 
    II1=-jnp.sum(yy * ww * Omt**2,axis=1)
    return II1,r2o

############################################################################
# functions for transferring pre-built models to SPORT grids
############################################################################

def barotransfer_np(
    Ns: int, Nz: int, Nm: int,
    rr0: Union[np.ndarray,Array],
    rh0: np.ndarray,
    pp0: np.ndarray,
    G10: np.ndarray,
    gm0: np.ndarray,
    Om0: np.ndarray,
    lm0: Union[lmesh,None]=None,
    th0: Union[np.ndarray,None]=None,
    mu0: Union[np.ndarray,None]=None,
    srf_idx: Union[np.ndarray,None]=None,
    interpolator: Callable=pchip_interpolate,
    zbasis='cardinal',
    full: bool=True,
    stol: float=1e-5,
    nsrf: Union[None,int]=None,
    **kwargs,
):
    '''
    non-jittable function for transferring 1D barotropic profiles on a 1D or
    2D radial mesh to an lmesh and zmesh
    '''
    if rr0.ndim==2:
        if lm0 is None:
            lm,rr0 = transfer_rlat(Nm,rr0,th0,mu0)
        else:
            lm = lm0
    else:
        lm = jit(build_lmesh,static_argnames=('Nm',))(Nm,0,0)

    # interpret 1D radial grid as spherically symmetric model
    rmid = np.array(rr0) if rr0.ndim==1 else np.array(rr0[:,lm.Nm])
    Nr = rmid.size

    # double points in rr0 interpretted as discontinuities
    dr = np.diff(rmid)
    discty_src = None if np.all(dr!=0) else np.where(dr==0)[0]

    # and set as interface locations:
    if srf_idx is None:
        trgt = np.linspace(rmid[0],rmid[-1],Ns+1)
        if discty_src is not None:
            discty_dst = np.argmin(
                (trgt[:,None] - rmid[discty_src][None,:])**2,axis=0,
            )
            trgt[discty_dst] = rmid[discty_src]
        else:
            discty_src = np.array([])
        srf_idx= np.argmin((trgt[:,None] - rmid[None,:])**2,axis=1)

    else:
        for i in discty_src:
            assert i in srf_idx,f'double grid pt detected at index {i} is' \
                                 'not present in srf_idx'
    assert len(np.unique(srf_idx))==len(srf_idx),'srf_idx indices must be unique'

    rsurf = np.array(rr0[srf_idx])
    if full: rsurf[0] = 0

    if rr0.ndim==1:
        Rp = jnp.array(rsurf)
        rsurf = np.tile(rsurf,lm.Nt).reshape(lm.Nt,rsurf.size).T
        zsurf = np.zeros_like(rsurf)
        SS = jnp.swapaxes(jnp.array([rsurf,zsurf,zsurf]),0,1)

    else:
        # TODO: trade for numpy interpolation/differentiation?
        SS,Rp = diff_surf(lm,rsurf[:,lm.Nm:],stol=stol)

    Sx,Rpx = relax_ext_surf(lm,SS)

    zm,xm,imap,xmap = jit(meshes,static_argnames=('Nz','zbasis'))(
        Nz,lm,SS,Sx,Rp,Rpx,zbasis,
    )

    # interpolation in continuous regions:
    rpd = {'rho':rh0,'pp':pp0,'gm':gm0,'Gm1':G10,'Om':Om0}
    rdst = np.array(imap.rr)
    mask = jnp.ones_like(imap.rr)
    interp_args = fundict(interpolator,**kwargs)
    for key in rpd.keys():
        prf = rpd[key]
        if isinstance(prf,(float,int,np.float64,jnp.float64)):
            nprf = prf
        else:
            nprf = np.empty((0,1,Nz)) if rr0.ndim==1 else np.empty((0,lm.Nm*2+1,Nz))
            isrc = 0

            # interpolate from one discontinuity up to the next one (or surface)
            for jsrc in np.r_[discty_src+1,Nr]:
                jsrc= int(jsrc)
                idst = 0 if isrc==0 else np.where(rmid[isrc]==imap.rr[:,lm.Nm,0])[0][0]
                jdst = np.where(abs(rmid[jsrc-1]-imap.rr[:,lm.Nm,-1])<1e-15)[0][0] + 1

                f0 = prf[isrc:jsrc]

                if rr0.ndim==1:
                    x0 = rmid[isrc:jsrc]
                    xn = np.array(rdst[idst:jdst,lm.Nm])
                    terp = interpolator(x0,f0,xn,**interp_args)[:,None,:]

                else:
                    terp = np.array([
                        interpolator(
                            rr0[isrc:jsrc,j],f0,rdst[idst:jdst,j],**interp_args,
                        ) for j in range(lm.Nm,2*lm.Nm+1) \
                    ])
                    terp = np.moveaxis(np.r_[terp[1:][::-1],terp],0,1)

                nprf = jnp.concatenate((nprf,terp),axis=0)
                isrc = jsrc

        rpd[key] = jnp.array(nprf) * mask

    rho,pp,Gm1,gm = [rpd[k] for k in ['rho','pp','Gm1','gm']]
    if rh0[-1]==0: rho = rho.at[-1,:,-1].set(0)
    if pp0[-1]==0: pp = pp.at[-1,:,-1].set(0)

    Om = rpd['Om'][:,lm.Nm]
    del rpd

    op = jit(omprox,static_argnames=('itmax',))(rm=zm,Om1d=Om,itmax=10)

    lmax = 0 if jnp.all(Om==0) else lm.Nm
    eqm = jit(eqm_from_rhoP,static_argnames=('hlmax','method'))(
        rho,pp,Gm1,gm,zm,xm,lm,imap,xmap,op,lmax,nsrf,'vmap',
    )
    return zm, xm, lm, imap, xmap, eqm, op

def transfer_rlat(
    Nm: int,
    rr0: np.ndarray,
    th0: Union[np.ndarray,None]=None,
    mu0: Union[np.ndarray,None]=None,
):
    '''
    non-jittable function for transferring 2D radial grid from one
    latitudinal mesh to an lmesh
    '''
    if th0 is None:
        assert mu0 is not None,'provide th0 or mu0 grid'
        th0 = np.arccos(mu0)

    lm0 = jit(build_lmesh,static_argnames=('Nm',))(Nm,0,0)
    thalf = jnp.arccos(lm0.mu[lm0.Nm:])

    raaa = batch_aaa_np(ffb=rr0,zzb=th0)
    rrn = jit(vmap(bareval,in_axes=(0,0,None,0)))(raaa.zj,raaa.fj,thalf,raaa.wj)
    rrn = jnp.concatenate(( rrn[:,1:][:,::-1],rrn),axis=1)
    return lm0,rrn

def spheroidal_enthalpy(zm,xm,lm,imap,xmap,rho,op,lmax=None,method='vmap'):

    if lmax is None: lmax = lm.Nm
    jj = jnp.arange(0,lmax+1,2)

    phi= poissolve_spheroidal(zm,xm,imap,xmap,rho,lm,jj,method=method)[0]
    phr= op.z2v_lat(imap.rr*imap.Ss,var='II',axl=1)

    phc= phi[0,lm.Nm,0]
    HHc= (phi + phr)[-1,lm.Nm,-1] - phc

    # output units w/G=M=R_eq=1
    return HHc - (phi - phc + phr)

def eqm_from_rhoP(rho,pp,Gm1,gm,zm,xm,lm,imap,xmap,op,hlmax,nsrf,method='vmap'):

    cA2 = jnp.where(rho==0,0,Gm1 * pp / rho)

    H = spheroidal_enthalpy(
        zm,xm,lm,imap,xmap,rho,op,lmax=hlmax,method=method,
    )

    Rcyl = imap.rr * imap.Ss
    Om = op.z2v_lat(Rcyl,var='Om',axl=1)
    Om = jnp.where(abs(Om-Om[0,0,0])<1e-13,Om[0,0,0]*jnp.ones_like(Om),Om)
    nonrot = jnp.all(Om==0)

    dOR = op.z2dv_lat(Rcyl,var='Om',axl=1)
    dOR = jnp.where(jnp.abs(dOR)<1e-11,0,dOR)
    dOz = imap.rrz * lm.ss[None,:,None] * dOR
    dOt =(imap.rrt * lm.ss[None,:,None] + imap.rr * lm.mu[None,:,None]) * dOR

    ggz = zm.g2d(H,axis=-1)
    ggt =-mdot(lm.d1,lm.g2c(H,axis=1),axis=1) * imap.Ss
    ggt = select(nonrot,jnp.zeros_like(ggt),ggt)

    drh = ggz * rho**2 / gm / pp
    drh = select(jnp.all(pp[-1,:,-1]>0),drh,
        drh.at[-1,:,-1].set(
            linterp(imap.rr[-1,:,:-1],drh[-1,:,:-1],imap.rr[-1,:,-1])
        )
    )
    drt = ggt * rho / gm / pp
    if nsrf is None:
        drt = select(jnp.all(rho[-1,:,-1]>0),drt,
            drt.at[-1,:,-1].set(
                linterp(imap.rr[-1,:,:-1],drt[-1,:,:-1],imap.rr[-1,:,-1])
            )
        )
    else:
        gzt= zm.g2d(ggt,axis=-1)
        drt= select(jnp.all(rho[-1,:,-1]>0),drt,
            drt.at[-1,:,-1].set((nsrf*gzt/ggz)[-1,:,-1]),
        )
    drt = select(nonrot,jnp.zeros_like(drt),drt)

    AAz= ggz * (1. - Gm1/gm)
    AAt= ggt * (1. - Gm1/gm)
    AAt = select(nonrot,jnp.zeros_like(AAt),AAt)
    return build_axiEqm(
        imap,Om,rho,pp,H,Gm1,gm,cA2,ggz,ggt,drh,drt,AAz,AAt,dOz,dOt,
    )

transfer_statics = ('Ns','Nz','zbasis')

def barotransfer(
    Ns: int,
    Nz: int,
    lm: lmesh,
    rr0: Array,
    Om0: Union[Array,float,jnp.float64],
    rh0: Array,
    pp0: Array,
    G10: Array,
    gm0: Array,
    NN0: Union[Array,None]=None,
    full: bool=True,
    stol: float=1e-5,
    fd_acc: int=4,
    zbasis: str='cardinal',
    omaaa_itmax: int=10,
    bpaaa_itmax: int=50,
    hlmax: int=24,
    nsrf: Union[int,float,None]=None,
):
    '''
    Jittable but sub-par transfer from external models

    Inputs
        lm      latitudinal mesh w/Nt points
        rr      radial mesh describing isobars/chores (shape [Nr,Nt])
        Om      barotropic rotation profile, as a func of rr intepretted
                as cylindrical radius rr*sin(theta)
        rh      density values on radial mesh (shape [Nr])
        pp      pressure values on radial mesh (shape [Nr])
        G1      first adiabatic exponent on radial mesh (shape [Nr])
        gm      optional profile of dln P/dln rho (!=G1->stratified, shape [Nr])
        N2      optional profile of squared Brunt-Vaisala frequency (shape [Nr])
        stol    cutoff tolerance for coeffs in expansion of surface radii
        zbasis basis choice for quasi-radial grid
    Outputs
    '''
    # interpret 1D radial grid as spherically symmetric model
    if rr0.ndim==1:
        Nr = rr0.size
        rr0 = jnp.tile(rr0,lm.Nt).reshape(lm.Nt,Nr).T

    if NN0 is None: NN0 = jnp.zeros_like(rh0)

    # set target interfaces uniformly (TODO: allow this to be set manually?)
    targets = jnp.linspace(rr0[0,lm.Nm],rr0[-1,lm.Nm],Ns+1)

    # adjust closest target interfaces to match any discontinuities
    discty_src = discts_idx(rh0,rr0[:,lm.Nm])
    discty_dst = jnp.argmin(
        (targets[:,None] - rr0[discty_src,lm.Nm][None,:])**2,axis=0,
    )
    targets = targets.at[discty_dst].set(rr0[discty_src,lm.Nm])
    surf_idx= jnp.argmin((targets[:,None] - rr0[:,lm.Nm][None,:])**2,axis=1)
    rs = rr0[surf_idx]

    # if working in a full sphere, set innermost point to r=0
    rs = select(full,rs.at[0].set(0),rs)

    SS,Rp = diff_surf(lm,rs[:,lm.Nm:],stol=stol)
    Sx,Rpx = relax_ext_surf(lm,SS)

    zm,xm,imap,xmap = meshes(Nz,lm,SS,Sx,Rp,Rpx,zbasis)

    p0 = jnp.array([rh0,pp0,G10,gm0,NN0])
    rho,pp,Gm1,gm,NN = vmap(transfer_isoprof,(None,0,None,None,None))(
        rr0[:,lm.Nm:],p0,imap.rr[:,lm.Nm:],surf_idx,jnp.arange(Ns+1),
    )

    # TODO: update to permit non-barotropic Omega
    Om0 = Om0 * jnp.ones_like(rr0[:,lm.Nm])
    Om0 = finterp(rr0[:,lm.Nm],Om0,zm.zz)
    Om0 = select(
        abs(Om0-Om0[0,0])<1e-13,Om0[0,0] * jnp.ones_like(zm.zz),Om0,
    )
    op = omprox(rm=zm,Om1d=Om0,itmax=omaaa_itmax)

    eqm = eqm_from_rhoP(
        rho,pp,Gm1,gm,zm,xm,lm,imap,xmap,op,hlmax,nsrf=nsrf,method='vmap',
    )
    return zm, xm, lm, imap, xmap, eqm, op

def discts_idx(ff,rr,thresh=1e1):
    '''
    identifies interior side of discontinuous profiles ff eval on pts rr
    '''
    df = jnp.diff(ff) / jnp.diff(rr,axis=0)
    ddf= jnp.diff(df)

    indicator = jnp.logical_and(
        abs(df[1:-1])>thresh,
        jnp.sign(ddf[:-1])!=jnp.sign(ddf[1:]),
    )

    fill= 2*ddf.size
    return jnp.r_[
        [fill],
        jnp.where(indicator,jnp.arange(1,ddf.size),fill),
        [fill,fill],
    ]

def transfer_isoprof(rr,ff,rn,seg_src,seg_dst,fl_axis=None,itype=1):
    '''
    interpolate ff (shape [Nr]) evaluations on rr (shape [Nr,Nt]) to rn
    (shape [Ns,Nt,Nz]), limiting radial interpolation to regions bounded
    seg_src in rr/ff, and by seg_dst in rn.
    '''
    rp = _pad_mask_segs(rr,seg_src,1)
    fp = _pad_mask_segs(ff,seg_src,1)

    mapfun = partial(latiterp,in_axes=(0,fl_axis,1),out_axes=1,itype=itype)
    fn = vmap(mapfun,in_axes=(0,0,None))(rp,fp,rn)
    del rp,fp

    # elaborate masking is needed to avoid dynamically sized slices along
    # the second axis of fn
    maskc= jnp.arange(fn.shape[1])[None,:]
    lower= seg_dst[:-1,None]
    upper= seg_dst[1:,None]
    mask =((maskc>=lower) & (maskc<upper)).astype(fn.dtype)
    xtra = [1] * (fn.ndim - 2)
    mask = mask.reshape(*fn.shape[:2],*xtra)
    fn = jnp.sum(fn * mask,axis=0)

    # correct rhs discontinuity values (see pad_mask_segs). TODO: generalize
    # for case where rhs pt in discontinuties are included in rr grid
    isrc = seg_src[1:-1]
    idst = seg_dst[1:-1]
    fn = fn.at[idst].set(
        vmap(lambda i,j: vmap(_correx)(rr[i],rn[j],fn[j]))(isrc+1,idst)
    )

    # enforce symmetry and constancy on isocontours
    fn = jnp.concatenate((fn[:,1:][:,::-1],fn),axis=1)
    lat_avg = jnp.mean(fn,axis=1)
    fn = fn.at[:,:,-1].set(lat_avg[:,-1][:,None])
    fn = fn.at[:,:,0].set(lat_avg[:,0][:,None])

    return fn

def _correx(r0,rt,ft):
    mask = r0 < rt
    strt = jnp.where(jnp.any(mask),jnp.argmax(mask),0) + 1

    rl = dynamic_slice(rt,start_indices=(strt,),slice_sizes=(2,))
    fl = dynamic_slice(ft,start_indices=(strt,),slice_sizes=(2,))

    dfdr = jnp.diff(fl)/jnp.diff(rl)

    return select(r0<rt,ft,dfdr * (rt - rl[0]) + fl[0])

def _pad_mask_segs(arr,segs,buffer):
    '''
    Tiles the first axis of an input arr len(segs)-1 times, then pads the
    entries falling outside of the segments bounded by the indices in segs
    with the final entries (on either side)
    '''
    M = len(segs) - 1

    tiler = [1] * arr.ndim
    tiler[0] = M
    arrp = jnp.tile(arr,tiler).reshape((M,*arr.shape))

    ext = jnp.arange(arr.shape[0])
    mask_shape = (*arrp.shape[:2],*[1]*(arrp.ndim-2))
    outer_mask = (ext[None,:]<=segs[1:,None]).reshape(mask_shape)
    outer_fill = jnp.expand_dims(arr[segs[1:]],1)
    arrp = jnp.where(outer_mask*arrp,arrp,outer_fill)

    # if the inner mask uses buffer=1, the padding extends to the last
    # grid point exterior to a discontinuity, rather than rhs grid pt
    # of the discontinuity itself. latiterp will then set rhs segs values
    # to segs + 1 values, which will then be corrected after the fact
    # (this choice is made assuming that both sides of the discontinuity
    # are not included in the input grid, which is the case for, e.g.,
    # a CMS model)
    iseg = jnp.r_[segs[0],segs[1:] + buffer]
    inner_mask = (ext[None,:]>iseg[:-1,None]).reshape(mask_shape)
    inner_fill = jnp.expand_dims(arr[iseg[:-1]],1)
    arrp = jnp.where(inner_mask*arrp,arrp,inner_fill)

    return jnp.moveaxis(arrp,1,-1)

def spheroidal_baroprox(imap,eqm,rtol=1e-13,ctol=1e-13,itmax=50):
    # TODO: modify to be useful for dicontinuous profiles (build aaa in each
    # subdomain, rather than across overall domain); currently omitted from
    # transferred models, since it isn't needed and won't be accurate in the
    # presence of discontinuities

    # G and M in units with rho_c=H_c=R_eq=1
    Hc0 = eqm.HH[0,0,0]
    rh0 = eqm.rho[0,0,0]
    GG0 = rh0 / Hc0
    MM0 = jnp.sum(imap.dV * eqm.rho / rh0)

    # equatorial profiles should be identical to profiles along any other
    # latitude for a barotrope:
    prof= jnp.array([
        eqm.rho[:,imap.Nm] / rh0,
        eqm.pp[:,imap.Nm] / Hc0 / Hc0 / GG0,
        eqm.Gm1[:,imap.Nm],
        eqm.gm[:,imap.Nm],
    ])
    HH0 = eqm.HH[:,imap.Nm]

    # retain surface point
    Ns,Nz = imap.Ns,imap.Nz
    ffb =jnp.concatenate(
        (prof[:,:,1:-1].reshape((4,Ns*(Nz-2))),prof[:,-1,-1:]),axis=1,
    )
    zzb = jnp.r_[HH0[:,1:-1].flatten(),HH0[-1,-1]]

    ha = build_batch_aaa(
        ffb=ffb,zzb=zzb,batch_axes=(0,None),
        rtol=rtol,ctol=ctol,itmax=itmax,
    )
    return maprox(
        ha.zz,ha.ff,ha.zj,ha.wj,ha.fj,ha.dfj,
        ha.pol,ha.res,ha.zer,ha.mxe,ha.jdx,
        z0=HH0,f0=prof,
        vax={'rh':0,'pp':1,'G1':2,'gm':3},
        cst={'GG':GG0,'MM':MM0,'Hc':Hc0},
    )


