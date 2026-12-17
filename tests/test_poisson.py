from test_utils import *
from sport.poisson import *
from sport.zmeshes import *
from sport.lmeshes import *
from jax import jit

Nz,Ns,Nm = 16,10,100
limx = 100 
step = 2

zm = build_cardinal_zmesh(
    Nz=Nz,
    interfaces=jnp.r_[
        jnp.linspace(0,1.,Ns+1),
        jnp.linspace(1.,2.,3)[1:],
    ],
)

lmbuilder = jit(build_lmesh,static_argnames=('Nm',))
lm = lmbuilder(Nm,0,0)
ll_idx = jnp.arange(0,limx,step)
Nl = len(ll_idx)

def rho_fun(zm,lm):
    Zz = zm.zz[:,None,:] * jnp.ones_like(lm.mu)[None,:,None]
    rho = lax.select(Zz<=1.,jnp.sinc(Zz),jnp.zeros_like(Zz))
    return rho / (4./jnp.pi)

def phi_fun(zm,lm):
    Zz = zm.zz[:,None,:] * jnp.ones_like(lm.mu)[None,:,None]
    return lax.select(Zz<=1.,-jnp.sinc(Zz)-1.,-1./Zz)

@jit
def spherical_poissolve(zm,lm,lidx):
    return compute_axiphi_spherical(
        rho=rho_fun(zm,lm),zm=zm,lm=lm,Llu=None,Lpv=None,lidx=ll_idx,
    )

functions = [
    spherical_poissolve,
]
answers = [
    phi_fun(zm,lm),
]
tolerances = [
    1e-10,
]

if __name__=="__main__":

    print('\n############################################################')
    print(f'testing 2D spherical poisson solver (Ns*Nz={Ns*Nz},Nl={Nl})')
    print('############################################################\n')

    passfail = []
    for fun,ans,tol in zip(functions,answers,tolerances):
        passfail.append(
            fun_testime(
                fun,ans,tol=tol,zm=zm,lm=lm,lidx=ll_idx,
            )
        )

    npass = len([i for i in passfail if i==True])
    print(f'\n{npass}/{len(passfail)} tests passed\n')


