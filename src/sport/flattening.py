# Module: flattening
# Purpose: compute flattening for barotropic models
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
from jax.lax import cond,select,scan
from functools import partial
from sport.poisson import compute_axiphi_spherical,build_factor_lap_sequence
from sport.array_utils import mdot,meshg
from sport.interpolation import linterp,vmaaa_laterp

#@jit(static_argnames=("itmax",))
def compute_flattening_spherical(
    rm: 'zmesh',
    lm: 'lmesh',
    bp: 'baroprox',
    II: 'jnp.ndarray',
    lidx: 'jnp.ndarray',
    intr: 'jnp.ndarray',
    Om_dyn: 'bool'=True,
    atol: 'float'=1e-13,
    itmax: 'int'=500,
):
    '''
    Given a 1-dimensional density profile associated with a barotropic 
    equilibrium structure, this function computes a centrifugally flattened,
    rotating structure under the assumption that the flattened
    structure retains the same barotropic relationship between (centrally 
    normalized) density and (centrally normalized) pseudo-enthalpy. 

    Under this assumption, the calculation boils down to the iterative
    solution of Poisson's equation for a new pseudo-enthalpy, followed 
    by the interpolation of a new density profile from the 1D barotrope.
    This implementation uses spherical coordinates, and is therefore only
    suitable for smooth, continuous density profiles. 

    Arguments:
        rm          radial zmesh w/Ns=Ns_intr + Ns_ext,Nz
        lm          latitudinal lmesh w/Nt
        bp          baroprox data class describing the barotrope
        II          rot potential (=-int_0^R x*Om(x)^2 dx, shape [Ns,Nt,Nz])
        lidx        indices for the lmesh degrees used (shape [Nl])
        intr        indices for the interior rmesh segments (shape [Ns_intr])
        itmax       maximum number of iterations used to compute flattening. 
    Outputs:
        itr         number of iterations taken
        err         convergence error for H_cen, G (**not** error for the model)
        rho         2D flattened density profile ([shape [Ns,Nt,Nz])
        HH          2D flattened pseudo-enthalpy profile ([shape [Ns,Nt,Nz])
        Hc          central enthalpy (should converge to 1)
        MM          mass in units with rho_c=H_c=1
        GG          gravitational constant in units with rho_c=H_c=1
    '''
    icen = (0,lm.Nm,0)
    esrf = len(intr) - 1 
    isrf = (esrf,lm.Nm,-1)

    rh0 = jnp.tile(bp.f0[bp.vax['rh']],lm.Nt).reshape(II.shape)
    HH0 = jnp.tile(bp.z0,lm.Nt).reshape(II.shape)
    init= (0,100.,rh0,HH0,bp.cst['Hc'],bp.cst['MM'],bp.cst['GG'])
    dV  = (rm.zz**2*rm.zw)[:,None,:]*lm.mw[None,:,None]*2*jnp.pi

    Llu,Lpv = build_factor_lap_sequence(rm,lm.ll[lidx])

    (itr,_,rho,HH,_,_,_),(err,Hc,MM,GG) = _iterate_flattening(
        init=init,rm=rm,lm=lm,bp=bp,II=II,dyn=Om_dyn,dV=dV,
        Llu=Llu,Lpv=Lpv,lj=lidx,si=isrf,ci=icen,ii=intr,
        atol=atol,itmax=itmax,
    )
    return rho,HH,itr,err,Hc,MM,GG

def _iterate_flattening(init,rm,lm,bp,II,dyn,dV,Llu,Lpv,lj,si,ci,ii,atol,itmax):

    def scan_body(carry,x):

        err = carry[1]
        Hc,M,G = carry[-3:]
        active_check = (err>atol)

        def decoy(carry):
            return carry

        def true(carry):

            itr,err,rho,HH,Hc,MM,GG = carry

            phi = compute_axiphi_spherical(
                rho=rho,zm=rm,lm=lm,lidx=lj,Llu=Llu,Lpv=Lpv,
                G4pi=4*jnp.pi*GG,
            )
            phi_rot = select(dyn,GG*MM*II,II)

            # mollifier slows down initial iterations (needed for diffrot)
            moll = 1. - 0.99*jnp.maximum(1.-itr/10,0)
            phi_tot = phi + phi_rot * moll

            Hc = phi_tot[si] - phi_tot[ci]
            HH = 1. - (phi_tot - phi_tot[ci])/Hc

            rho= rho.at[ii].set(bp.z2v_lat(HH[ii],var='rh',axl=1))
            rho= jnp.where(HH<=0,0,rho)
            rho= rho/rho[ci]
            rho= rho.at[si[0]+1,:,0].set(rho[si[0],:,-1])

            Mn = jnp.sum(dV*rho)
            Gn = GG/Hc
            err= jnp.amax(jnp.array([abs(Mn - MM)/MM,abs(Gn - GG)/GG]))
            return (itr+1,err,rho,HH,Hc,Mn,Gn)

        return cond(active_check,true,decoy,carry),(err,Hc,M,G)

    return scan(scan_body,init,xs=None,length=itmax)

