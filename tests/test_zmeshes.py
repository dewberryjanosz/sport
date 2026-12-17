from test_utils import *
from sport.zmeshes import *
from jax import jit,vmap
import jax.numpy as jnp

Nz = 16
ifc= jnp.linspace(0,1.,11)

def tff(xx):
    return jnp.cos(10*xx)*jnp.exp(-10*xx**2)

def tdf(xx):
    return -10*(jnp.sin(10*xx) + 2*xx*jnp.cos(10*xx))*jnp.exp(-10*xx**2)

def tdf2(xx):
    return (
        200*xx*(jnp.sin(10*xx) + 2*xx*jnp.cos(10*xx)) \
        -10*(12*jnp.cos(10*xx) - 20*xx*jnp.sin(10*xx)) 
    )*jnp.exp(-10*xx**2)

@jit(static_argnames=('Nz',))
def chebyshev_zmesh_integration(Nz,ifc):
    zm = build_chebyshev_zmesh(Nz=Nz,interfaces=ifc)
    return jnp.sum(zm.zw * tff(zm.zz)) 

@jit(static_argnames=('Nz',))
def chebyshev_zmesh_g2c2g(Nz,ifc):
    zm = build_chebyshev_zmesh(Nz=Nz,interfaces=ifc)
    ff = tff(zm.zz)
    ft = zm.c2g(zm.g2c(ff))
    return ff - ft

@jit(static_argnames=('Nz',))
def chebyshev_zmesh_g2d(Nz,ifc):
    zm = build_chebyshev_zmesh(Nz=Nz,interfaces=ifc) 
    df = tdf(zm.zz)[:,:,None] * zm.zz[:,None,:]**3
    dft= zm.g2d(tff(zm.zz)[:,:,None] * zm.zz[:,None,:]**3,axis=1)
    return df - dft

@jit(static_argnames=('Nz',))
def cardinal_zmesh_integration(Nz,ifc):
    zm = build_cardinal_zmesh(Nz=Nz,interfaces=ifc)
    return jnp.sum(zm.zw * tff(zm.zz)) 

@jit(static_argnames=('Nz',))
def cardinal_zmesh_g2c2g(Nz,ifc):
    zm = build_cardinal_zmesh(Nz=Nz,interfaces=ifc) 
    ff = tff(zm.zz)
    ft = zm.c2g(zm.g2c(ff))
    return ff - ft

@jit(static_argnames=('Nz',))
def cardinal_zmesh_g2d(Nz,ifc):
    zm = build_cardinal_zmesh(Nz=Nz,interfaces=ifc) 
    df = tdf(zm.zz)[:,:,None] * zm.zz[:,None,:]**3
    dft= zm.g2d(tff(zm.zz)[:,:,None] * zm.zz[:,None,:]**3,axis=1)
    return df - dft

functions = [
    chebyshev_zmesh_integration,
    chebyshev_zmesh_g2c2g,
    chebyshev_zmesh_g2d,
    cardinal_zmesh_integration,
    cardinal_zmesh_g2c2g,
    cardinal_zmesh_g2d,
]

answers = [
    0.0230053378655962,
    0,
    0,
    0.0230053378655962,
    0,
    0,
]

tolerances = [
    1e-14,
    1e-14,
    1e-12,
    1e-14,
    1e-14,
    1e-12,
]

if __name__=="__main__":
    
    print('\n############################################')
    print('testing Chebyshev and cardinal zmesh pytrees')
    print('############################################\n')

    passfail = []
    for fun,ans,tol in zip(functions,answers,tolerances):
        passfail.append(fun_testime(fun,ans,tol=tol,Nz=Nz,ifc=ifc))
   
    npass = len([i for i in passfail if i==True])
    print(f'\n{npass}/{len(passfail)} tests passed\n')

   
