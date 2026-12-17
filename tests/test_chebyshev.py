from test_utils import *
from sport.chebyshev import *
from sport.array_utils import meshg
from jax import jit,vmap
import jax.numpy as jnp

N = 100

ccf = ccf_dct # ccf_vmap

@jit
def chebyshev_integration(ww,ff):
    return jnp.sum(ww*ff)

@jit
def chebyshev_differentiation(d0,dd,ff):
    return dd @ ccf(ff)

@jit
def chebyshev_coeffmult(d0,f1,f2):
    return d0 @ MC(ccf(f1)) @ ccf(f2)

@jit
def cardinal_differentiation(dd,ff):
    return dd @ ff

if __name__=="__main__": 

    print('\n###################################################')
    print('testing Chebyshev and cardinal function derivatives')
    print('###################################################\n')

    print('initializing pseudospectral grids and weights')
    xx = glb_grid(N)
    xw = glb_wght(N)
    nn = jnp.arange(N)
    XX,NN= meshg(xx,nn)
    d0 = Tn(XX,NN)
    d1 = dTn(XX,NN)
    d2 = d2Tn(XX,NN)
    d1c= dCn(XX,NN)
    d2c= d2Cn(XX,NN)

    ff = jnp.cos(10*xx)*jnp.exp(-10*xx**2)
    dfdx = -10*(jnp.sin(10*xx) + 2*xx*jnp.cos(10*xx))*jnp.exp(-10*xx**2)
    d2fdx2 = (
        200*xx*(jnp.sin(10*xx) + 2*xx*jnp.cos(10*xx)) \
        -10*(12*jnp.cos(10*xx) - 20*xx*jnp.sin(10*xx)) 
    )*jnp.exp(-10*xx**2)

    functions = [
        chebyshev_integration,
        chebyshev_differentiation,
        chebyshev_differentiation,
        chebyshev_coeffmult,
        cardinal_differentiation,
        cardinal_differentiation,
    ]

    arguments =[
        {'ww':xw,'ff':xx**4},
        {'d0':d0,'dd':d1,'ff':ff},
        {'d0':d0,'dd':d2,'ff':ff},
        {'d0':d0,'f1':xx**2,'f2':ff},
        {'dd':d1c,'ff':ff},
        {'dd':d2c,'ff':ff},
    ]

    answers = [
        0.4,
        dfdx,
        d2fdx2,
        ff*xx**2,
        dfdx,
        d2fdx2,
    ]

    # error increases with increasing number of differentiations:
    tolerances = [
        1e-14,
        1e-11,
        1e-8,
        1e-14,
        1e-11,
        1e-8,
    ]

    passfail = []
    for fun,arg,ans,tol in zip(
        functions,arguments,answers,tolerances,
    ):
        passfail.append(fun_testime(fun,ans,tol=tol,**arg))
   
    npass = len([i for i in passfail if i==True])
    print(f'\n{npass}/{len(passfail)} tests passed\n')


