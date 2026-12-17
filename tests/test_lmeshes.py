from test_utils import *
from sport.lmeshes import *
from sport.legendre import Plm,dPlm
from jax import jit,vmap
import jax.numpy as jnp
import matplotlib.pyplot as plt

Nm = 128
Nt = 2*Nm + 1
mms= jnp.arange(10)
mg = 0
lshift = 10 
Nmm = len(mms)

@jit(static_argnames=('Nm',))
def legendre_norm(Nm,mms):
    def body(m):
        lm = build_lmesh(Nm,m,m)
        return jnp.einsum(
            'j,jg,jh',
            2*jnp.pi*lm.mw,
            lm.d0[:,:Nm],
            lm.d0[:,:Nm],
        )
    return vmap(body)(mms)

@jit(static_argnames=('Nm',))
def legendre_norm_mg(Nm,mms):
    def body(m):
        lm = build_lmesh(Nm,m,mg)
        return jnp.einsum(
            'j,jg,jh',
            2*jnp.pi*lm.mw,
            lm.d0[:,:Nm],
            lm.d0[:,:Nm],
        )
    return vmap(body)(mms)

@jit(static_argnames=('Nm',))
def legendre_g2c(Nm,mms):
    def body(m):
        lm = build_lmesh(Nm,m,m)
        return lm.g2c(Plm(lm.mu,m+lshift,m))
    return vmap(body)(mms)

@jit(static_argnames=('Nm',))
def legendre_g2c_mg(Nm,mms):
    def body(m):
        lm = build_lmesh(Nm,m,mg)
        return lm.g2c(Plm(lm.mu,m+lshift,m))
    return vmap(body)(mms)

@jit(static_argnames=('Nm',))
def legendre_g2c2g(Nm,mms):
    def body(m):
        lm = build_lmesh(Nm,m,m)
        return lm.c2g(lm.g2c(Plm(lm.mu,m+lshift,m))) - lm.d0[:,lshift]
    return vmap(body)(mms)

@jit(static_argnames=('Nm',))
def legendre_g2c2g_mg(Nm,mms):
    def body(m):
        lm = build_lmesh(Nm,m,mg)
        return lm.c2g(lm.g2c(Plm(lm.mu,m+lshift,m))) - lm.d0[:,lshift]
    return vmap(body)(mms)

@jit(static_argnames=('Nm',))
def legendre_transfun(Nm,mms):
    def body(m):
        lm = build_lmesh(Nm,m,m)
        lmg= build_lmesh(Nm,m,mg)
        tf = Plm(lm.mu,m+lshift,m)
        return lm.transfun(tf,lmg.mu) - lmg.d0[:,lshift] 
    return vmap(body)(mms)

functions = [
    legendre_norm,
    legendre_norm_mg,
    legendre_g2c,
    legendre_g2c_mg,
    legendre_g2c2g,
    legendre_g2c2g_mg,
    legendre_transfun,
]

answers = [
    jnp.eye(Nm)[None,:,:]*jnp.ones(Nmm)[:,None,None],
    jnp.eye(Nm)[None,:,:]*jnp.ones(Nmm)[:,None,None],
    jnp.zeros((Nmm,Nt)).at[:,lshift].set(1.),
    jnp.zeros((Nmm,Nt)).at[:,lshift].set(1.),
    jnp.zeros((Nmm,Nt)),
    jnp.zeros((Nmm,Nt)),
    jnp.zeros((Nmm,Nt)),
]

tolerances = [
    1e-11,1e-11,1e-14,1e-7,1e-14,1e-7,1e-14,
]

if __name__=="__main__":

    print('\n########################################')
    print('testing legendre pytrees and quadrature')
    print('########################################\n')

    passfail = []
    for fun,ans,tol in zip(functions,answers,tolerances):
        passfail.append(fun_testime(fun,ans,tol=tol,Nm=Nm,mms=mms))

    npass = len([i for i in passfail if i==True])
    print(f'\n{npass}/{len(passfail)} tests passed\n')
