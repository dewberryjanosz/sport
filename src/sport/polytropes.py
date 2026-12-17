# Module: polytropes
# Purpose: 1D Lane-Emden solver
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
from jax import vmap
from jax.lax import select,scan,cond
from jax.scipy.linalg import lu_factor
from functools import partial
from .poisson import build_cmat_1d
from .zmeshes import build_chebyshev_zmesh

# @jit(static_argnames=("Ns","Nz"))
def poly1d(
    n: 'jnp.float64',
    Ns: 'int'=10,
    Nz: 'int'=16,
    conv_tol: 'float'=1e-14,
    itmax: 'int'=20,
):
    zm = build_chebyshev_zmesh(Nz=Nz,interfaces=jnp.linspace(0,1.,Ns+1))

    lm0 = jnp.pi
    th0 = jnp.cos(lm0*zm.zz/2.)
    init= (0,100.,lm0,zm.g2c(th0),th0)

    def scan_body(carry,x):

        def decoy(carry):
            return carry

        true = partial(poly_itersolve,zm=zm,n=n)

        err,lm = carry[1:3]
        return cond(err>conv_tol,true,decoy,carry),(err,lm)

    (_,_,_,cf,th),(err,lm) = scan(scan_body,init,length=itmax)

    H = th.at[-1,-1].set(0)
    M = jnp.sum(4*jnp.pi*zm.zz**2*zm.zw*H**n)
    G,R = (lm[-1])**2/4/jnp.pi,1.

    rho= H**n*R**3/M # units of M/R^3
    pp = H*rho*R**4/G/M/(n + 1.) # G*M^2/R^4
    return zm,pp,rho,H,lm,err

def poly_itersolve(carry,n,zm):

    itr,err,lm,cf,th = carry

    # local solutions:
    A,ff = build_loc_polymats(zm,n,lm,cf,th)
    cl = vmap(vmap(jnp.linalg.solve),(None,0))(A,ff)
    dl = vmap(zm.c2d)(cl)
    sl = vmap(zm.c2g)(cl)

    # global solution:
    nbc,dbc = jnp.array([1.,0]),jnp.array([0,1.])
    M,f= build_cmat_1d(zm,dl,sl,nbc,dbc)
    M,f= M.at[0,0].set(1.),f.at[0].set(0)
    PP = jnp.linalg.solve(M,f).T
    dc = PP[:-1,None] * cl[0] + PP[1:,None] * cl[1] + cl[2]

    # normalized s.t. theta(r=0)=1
    cfn= (cf + dc)/(zm.d0[0,0] @ (cf + dc)[0])
    dc = cfn - cf
    thn= zm.c2g(cfn)

    # mass-weighted evalue shift computed independently of sol correction 
    II = (ff[-1] - vmap(jnp.dot)(A,dc))/(2*lm*zm.zz*abs(th)**n)
    II = II.at[0,0].set(0).at[-1,-1].set(0)
    dM = zm.zw*zm.zz**2*abs(th)**n
    dl = jnp.sum(dM*II)/jnp.sum(dM)

    # convergence error (!= solution error)
    cf_err  = jnp.amax(jnp.abs(dc))
    res_err = jnp.amax(jnp.abs(ff[-1]))
    conv_err= jnp.amax(jnp.array([dl,cf_err,res_err]))

    return itr+1,conv_err,lm+dl,cfn,thn

def build_loc_polymats(zm,n,lm,cf,th):

    L = zm.zz[...,None]*zm.d2 + 2.*zm.d1

    # linearized correction eqn for Newton-Kantorovich iteration 
    ncc= lm**2 * n * zm.zz * jnp.abs(th)**(n - 1)
    A = L + ncc[...,None]*zm.d0
    A = A.at[:, 0].set(zm.d0[:, 0])
    A = A.at[:,-1].set(zm.d0[:,-1])
    A = select(zm.zz[0,0]==0,A.at[0,0].set(zm.d1[0,0]),A)

    # inhomogeneous RHS set by residual of solution:
    fp =-vmap(jnp.dot)(L,cf) - lm**2*zm.zz*abs(th)**n
    fp = fp.at[:, 0].set(0)
    fp = fp.at[:,-1].set(0)

    # homogeneous RHS vectors:    
    fh = jnp.zeros((zm.Ns,zm.Nz))
    fl = select(zm.zz[0,0]==0,fh.at[1:,0].set(1.),fh.at[:,0].set(1.))
    fr = fh.at[:,-1].set(1.)
    del L,ncc,fh

    return A,jnp.array((fl,fr,fp))

