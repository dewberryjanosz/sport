# Module: equilibria
# Purpose: equilibrim structure pytrees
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
from jax.tree_util import register_pytree_node_class
from jax.lax import select
from .array_utils import meshg
from .poisson import poissolve_spheroidal
from .lmeshes import build_lmesh

eqm_vars = {
   'rho':'$\\rho_0$',
   'cA2':'$c_A^2$',
   'Om' :'$\\Omega$',
   'drh':'$\\partial_\\zeta\\rho_0$',
   'drt':'$\\partial_\\theta\\ln\\rho_0$',
   'ggz':'$\\rho_0^{-1}\\partial_\\zeta P_0$',
   'ggt':'$\\rho_0^{-1}\\partial_\\theta P_0$',
   'AAz':'$\\mathcal{A}_\\zeta$',
   'AAt':'$\\mathcal{A}_\\theta$',
   'dOz':'$\\partial_\\zeta\\Omega$',
   'dOt':'$\\partial_\\theta\\Omega$',
}

@register_pytree_node_class
class axiEqm:
    '''
    pytree container for NCCs associated with axisymmetric, rotating 
    equilibrium structure. Fields are saved in shape [Ns,Nt,Nz]
    '''
    def __init__(self,Om,rho,pp,HH,Gm1,gm,cA2,ggz,ggt,drh,drt,AAz,AAt,dOz,dOt):

        self.Om = Om
        self.rho= rho
        self.pp = pp
        self.HH = HH
        self.Gm1= Gm1
        self.gm = gm
        self.cA2= cA2
        self.ggz= ggz # covariant cpts of effective grav = grad(P)/rho
        self.ggt= ggt
        self.drh= drh # zeta derivative of density
        self.drt= drt # theta derivative of ln(density)
        self.AAz= AAz # covariant cpts of Schwarzschild discriminant
        self.AAt= AAt
        self.dOz= dOz # covariant cpts of grad(Om)
        self.dOt= dOt

    def tree_flatten(self):
        children = (
            self.Om,self.rho,self.pp,self.HH,self.Gm1,self.gm,self.cA2,
            self.ggz,self.ggt,self.drh,self.drt,self.AAz,self.AAt,self.dOz,self.dOt,
        )
        return (children,{})

    @classmethod
    def tree_unflatten(cls,aux_data,children):
        return cls(*children, **aux_data)

    def replace_field(self,**kwargs):
        leaves = {
            'Om':self.Om,'rho':self.rho,'pp':self.pp,'HH':self.HH,
            'Gm1':self.Gm1,'gm':self.gm,'cA2':self.cA2,
            'ggz':self.ggz,'ggt':self.ggt,'drh':self.drh,'drt':self.drt,
            'AAz':self.AAz,'AAt':self.AAt,'dOz':self.dOz,'dOt':self.dOt,
        }
        leaves.update(kwargs)
        aux_data = {}
        return axiEqm(**{**leaves,**aux_data})

def build_axiEqm(imap,Om,rho,pp,HH,Gm1,gm,cA2,ggz,ggt,drh,drt,AAz,AAt,dOz,dOt):

    # stratification cleaning
    AAz = jnp.where(jnp.abs(AAz)<1e-14,0,AAz)
    AAt = jnp.where(jnp.abs(AAz)<1e-14,0,AAt)

    # enforced equatorial antisymmetry
    ggt = ggt.at[:,imap.Nm].set(0).at[:,:imap.Nm].set(
        -ggt[:,imap.Nm+1:][:,::-1]
    ).at[:,:,0].set(0).at[:,:,-1].set(0)
    ggt = ggt.at[:,:,0].set(0)
    ggt = ggt.at[:,:,-1].set(jnp.where(rho[:,:,-1]!=0,0,ggt[:,:,-1]))

    drt = drt.at[:,imap.Nm].set(0).at[:,:imap.Nm].set(
        -drt[:,imap.Nm+1:][:,::-1]
    )
    drt = drt.at[:,:,0].set(0)
    drt = drt.at[:,:,-1].set(jnp.where(rho[:,:,-1]!=0,0,drt[:,:,-1]))

    AAt = AAt.at[:,imap.Nm].set(0).at[:,:imap.Nm].set(
        -AAt[:,imap.Nm+1:][:,::-1]
    )

    dOt = dOt.at[:,imap.Nm].set(0).at[:,:imap.Nm].set(
        -dOt[:,imap.Nm+1:][:,::-1]
    )
    dOz = select(jnp.all(Om==0),dOz*0,dOz)

    # enforce spherical symmetry for non-rotating equilibria:
    zer = jnp.zeros_like(rho)
    nonrot = jnp.all(Om==0)
    rho = select(nonrot,rho.at[...].set(rho[:,imap.Nm][:,None]),rho)
    pp  = select(nonrot,pp.at[...].set(pp[:,imap.Nm][:,None]),pp)
    HH  = select(nonrot,HH.at[...].set(HH[:,imap.Nm][:,None]),HH)
    Gm1 = select(nonrot,Gm1.at[...].set(Gm1[:,imap.Nm][:,None]),Gm1)
    gm  = select(nonrot,gm.at[...].set(gm[:,imap.Nm][:,None]),gm)
    cA2 = select(nonrot,cA2.at[...].set(cA2[:,imap.Nm][:,None]),cA2)
    ggz = select(nonrot,ggz.at[...].set(ggz[:,imap.Nm][:,None]),ggz)
    drh = select(nonrot,drh.at[...].set(drh[:,imap.Nm][:,None]),drh)
    AAz = select(nonrot,AAz.at[...].set(AAz[:,imap.Nm][:,None]),AAz)
    ggt = select(nonrot,zer,ggt)
    drt = select(nonrot,zer,drt)
    AAt = select(nonrot,zer,AAt)
    dOz = select(nonrot,zer,dOz)
    dOt = select(nonrot,zer,dOt)

    rigid = jnp.amax(jnp.abs(Om-Om[0,0,0]))<1e-13
    dOz = select(rigid,zer,dOz)
    dOt = select(rigid,zer,dOt)

    return axiEqm(Om,rho,pp,HH,Gm1,gm,cA2,ggz,ggt,drh,drt,AAz,AAt,dOz,dOt)

