import sport
import jax.numpy as jnp
from jax import jit,vmap
from sport.schur import *
from test_utils import fun_testime
from jax.random import key,uniform

seed = 3
N = 10
H = uniform(key(seed),(N,N),minval=-1.,maxval=1.) + 0.j
for i in range(N): H = H.at[i+2:,i].set(0)

@jit
def hesschur_decomp(H):
    Q,T,err = hesschur(H)

    ev0 = jnp.linalg.eigvals(H)
    evs = jnp.diagonal(T)
    idx = jnp.argmin(abs(ev0[None,:] - evs[:,None]),axis=0)
    ev_err = jnp.linalg.norm(evs[idx] - ev0)

    qq_err = jnp.linalg.norm(jnp.conj(Q).T @ H @ Q - T)
    return ev_err + qq_err

funs = [hesschur_decomp]
answ = [0]
tols = [1e-14*N]

if __name__=="__main__":

    passfail = []
    for fun,ans,tol in zip(funs,answ,tols):
        passfail.append(fun_testime(fun,ans,tol=tol,H=H))

    npass = len([i for i in passfail if i==True])
    print(f'\n{npass}/{len(passfail)} tests passed\n')
