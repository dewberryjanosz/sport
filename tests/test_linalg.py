import numpy as np
import jax.numpy as jnp
from jax import jit
from jax.random import key,uniform
from sport.linalg import *
from sport.array_utils import block_diags
from test_utils import fun_testime
from time import perf_counter

M,N = 100,2*5*16
seeds = jnp.arange(5)*7

def thomas_iteration(seed,M,N):
    b = uniform(key(seed),(M,N))
    D = uniform(key(seed+10),(M,N,N))
    L = uniform(key(seed+20),(M-1,N,N))
    U = uniform(key(seed+30),(M-1,N,N))
    A = constitrid(D,L,U)

    An,bn = np.array(A),np.array(b.flatten())
    tic= perf_counter()
    xn = np.linalg.solve(An,bn)
    toc= perf_counter()
    print(f'\ntime for numpy solve with full matrix: {toc-tic:.4e}s')

    Dn,bn,Ln,Un = np.array(D),np.array(b),np.array(L),np.array(U)
    tic= perf_counter()
    xnt= tridiag_solve_np(D=Dn,b=bn,L=Ln,U=Un).flatten()
    toc= perf_counter()
    print(f'time for numpy solve with Thomas iteration: {toc-tic:.4e}s')
    np_err = np.linalg.norm(xn - xnt)/np.linalg.norm(xn)
    print(f'error in numpy tridiagonal solve: {np_err:.4e}')

    tic= perf_counter()
    x0 = jit(jnp.linalg.solve)(A,b.flatten())
    _ = x0.block_until_ready()
    toc= perf_counter()
    print(f'time for jax solve with full matrix: {toc-tic:.4e}s')

    tic= perf_counter()
    xx = jit(tridiag_solve)(b=b,D=D,L=L,U=U).flatten()
    _ = xx.block_until_ready()
    toc= perf_counter()
    print(f'time for jax solve with Thomas iteration: {toc-tic:.4e}s')
    jax_err = jnp.linalg.norm(x0 - xx) / jnp.linalg.norm(xx)
    print(f'error in jax tridiagonal solve: {jax_err:.4e}')
    return jax_err

functions = [thomas_iteration]*seeds.size
answers = [0]*seeds.size
tolerances = [1e-9]*seeds.size

if __name__=="__main__":

    passfail = []
    for fun,ans,tol,seed in zip(functions,answers,tolerances,seeds):
        passfail.append(
            fun_testime(fun,ans,tol=tol,seed=seed,M=M,N=N,ntest=1),
        )

    npass = len([i for i in passfail if i==True])
    print(f'\n{npass}/{len(passfail)} tests passed\n')


