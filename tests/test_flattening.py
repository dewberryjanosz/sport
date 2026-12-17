import jax.numpy as jnp
from test_utils import fun_testime
from sport.zmeshes import *
from sport.lmeshes import *
from sport.flattening import *
from sport.barotropes import baroprox,omprox
from jax import jit,vmap
from jax.lax import select
from time import perf_counter
try:
    import polyrot
except:
    raise ValueError(
        'polyrot (https://github.com/dewberryjanosz/polyrot) installation not found'
    )

Nz,Ns,Nm,Om = 16,10,30,0.5

def rho_fun(rm,lm):
    Zz = rm.zz[:,None,:] * jnp.ones_like(lm.mu)[None,:,None]
    rho = select(Zz<=1.,jnp.sinc(Zz),jnp.zeros_like(Zz))
    return rho / (4./jnp.pi)

interfaces = jnp.r_[
    jnp.linspace(0,1.,Ns+1),
    jnp.linspace(1.,2.,3)[1:],
]
rm = build_chebyshev_zmesh(Nz=Nz,interfaces=interfaces)

lm = jit(build_lmesh,static_argnames=('Nm',))(Nm,0,0)

Om_1d = jnp.ones((rm.Ns,rm.Nz)) * Om
rho_1d = rho_fun(rm,lm)[:,lm.Nm,:]
pp_1d = 0.63661977 * rho_1d**2
Gm_1d = jnp.ones_like(rho_1d)*2.
gm_1d = jnp.ones_like(rho_1d)*2.

bp = baroprox(
    rm=rm,rh1=rho_1d,pp1=pp_1d,Gm1=Gm_1d,gm1=gm_1d,
    Nsi=Ns,rtol=1e-13,ctol=1e-13,itmax=10,
)
op = omprox(rm=rm,Om1d=Om_1d,itmax=10)
II = op.z2v_lat(rm.zz[:,None,:]*lm.ss[None,:,None],var='II',axl=1)

tic= perf_counter()
prs= polyrot.polyStar(n=1.,Nr=Nz*Ns,Nm=Nm,No=30,Om=Om,plot=False,verbose=False)
toc= perf_counter()
print(f'Flattening time for polyrot: {toc - tic:.4e}s')

r0,rh0 = jnp.array(prs.ri),jnp.array(prs.rho)
rh_cpr = jnp.swapaxes(
    vmap(jnp.interp,(None,None,1))(rm.zz,r0,rh0/rh0[0,0]),0,1,
)

@jit
def n1poly_flattening(rm,lm,bp,II,intr):
    rh = compute_flattening_spherical(
        rm=rm,lm=lm,bp=bp,II=II,lidx=jnp.arange(0,lm.Nm,2),intr=intr,itmax=500,
    )[0][:,lm.Nm:]
    return rh/rh[0,0,0]

functions = [
    n1poly_flattening,
]
answers = [
    rh_cpr,
]
tolerances = [
    1e-2,
]

if __name__=="__main__":

    print('\n############################################################')
    print(f'testing flattening calc (n=1,Ns*Nz={Ns*Nz},Om={Om:.1f})')
    print('############################################################\n')

    passfail = []
    for fun,ans,tol in zip(functions,answers,tolerances):
        passfail.append(
            fun_testime(fun,ans,tol=tol,rm=rm,lm=lm,bp=bp,II=II,intr=jnp.arange(Ns))
        )

    npass = len([i for i in passfail if i==True])
    print(f'\n{npass}/{len(passfail)} tests passed\n')
