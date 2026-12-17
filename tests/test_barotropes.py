import jax.numpy as jnp
from test_utils import fun_testime
from sport.zmeshes import *
from sport.lmeshes import *
from sport.flattening import *
from sport.barotropes import baroflatten,baroprox,omprox
from sport.plotting import plot_eqm,plt
from jax import jit,vmap
from jax.lax import select
from time import perf_counter

Nz,Ns,Nm,Om = 16,10,100,0.5

def rho_fun(rm,lm):
    Zz = rm.zz[:,None,:] * jnp.ones_like(lm.mu)[None,:,None]
    rho = select(Zz<=1.,jnp.sinc(Zz),jnp.zeros_like(Zz))
    return rho / (4./jnp.pi)

if __name__=="__main__":

    interfaces = jnp.r_[
        jnp.linspace(0,1.,Ns+1),jnp.linspace(1.,2.,3)[1:],
    ]
    rm = build_chebyshev_zmesh(Nz=Nz,interfaces=interfaces)
    lm = jit(build_lmesh,static_argnames=('Nm',))(Nm,0,0)

    rho_1d = rho_fun(rm,lm)[:,lm.Nm,:]
    pp_1d = 0.63661977 * rho_1d**2
    Gm_1d = jnp.ones_like(rho_1d)*2.
    gm_1d = jnp.ones_like(rho_1d)*2.
    Om_1d = jnp.ones((rm.Ns,rm.Nz))*Om

    bp = baroprox(
        rm=rm,rh1=rho_1d,pp1=pp_1d,Gm1=Gm_1d,gm1=gm_1d,
        Nsi=Ns,rtol=1e-13,ctol=1e-13,itmax=10,
    )
    op = omprox(rm=rm,Om1d=Om_1d,itmax=10)

    zm, xm, lm0, imap, xmap, eqm = baroflatten(
        Nz=Nz,Ns=Ns,
        rm=rm,lm=lm,
        bp=bp,op=op,
        lidx=jnp.arange(0,Nm,2),
        intr=jnp.arange(Ns),
        nsrf=1.,
    )[:6]
    ax1 = plot_eqm(imap,eqm,plot_type='1D',ion=False)
    ax2 = plot_eqm(imap,eqm,plot_type='2D',ion=False)
