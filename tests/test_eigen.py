import sport
import jax.numpy as jnp
import numpy as np
from jax import jit,vmap,log_compiles
from jax.tree_util import Partial
from sport.eigen import *
from test_utils import fun_testime
from sport.array_utils import meshg
from scipy.linalg import eig
from time import perf_counter

N = 100
seed = 10
Nsrch = 200
Nk = 20
Nr = 1
etol = 1e-9

def sisolve(x,shift,A,B):
    return jnp.linalg.solve(A - shift*B,B @ x)

if __name__=="__main__":

    ii = jnp.arange(N)
    I,J = meshg(ii,ii)
    window = jnp.exp(-abs(I - J)**2 / N)
    A = uniform(key(seed),(N,N)) * window
    B = uniform(key(seed + 10),(N,N)) * window

    An= np.array(A)
    Bn= np.array(B)
    tic = perf_counter()
    w,x = eig(An,Bn)
    toc = perf_counter()
    print(f'{toc - tic:.4e}s for numpy eig')
    num_real = len(w[(abs(w.imag)<1e-14)])

    srch = np.linspace(np.amin(w.real)-0.1,np.amax(w.real)+0.1,Nsrch)

    lms = np.array([],dtype=np.complex128)
    vvs = np.zeros((0,N),dtype=np.complex128)
    for s in srch:
        matvec = Partial(sisolve,A=A,B=B,shift=s)

        tic = perf_counter()
        with log_compiles(True):
            lm,vv,res = jit(eigx,static_argnames=('Nk','NN','Nr',))(
                matvec=matvec,NN=N,Nk=Nk,Nr=Nr,
            )
        lm = 1./np.array(lm.block_until_ready()) + s
        vv = np.array(vv.block_until_ready())
        res = np.array(res.block_until_ready())
        toc = perf_counter()
        print(f'{toc-tic:.4e}s for eigx solve')

        for i,l in enumerate(lm):
            if (len(lms)==0 or np.amin(abs(lms - l))>etol) and res[i]<1e-14:
                lms = np.r_[lms,l]
                vvs = np.r_[vvs,vv[:,i][None,:]]

    lms = np.array(lms)
    vvs = np.array(vvs).T

    num_real_found = len(lms[(abs(lms.imag)<1e-14)])
    print(f'{num_real_found}/{num_real} eigen-pairs w/real frequencies found')
    nearest = np.argmin(abs(lms[:,None] - w[None,:]),axis=1)
    freq_err = np.abs(lms - w[nearest])
    print(f'avg frequency_error: {np.mean(freq_err):.4e}')

    efnc_err = np.linalg.norm(np.abs(vvs) - np.abs(x[:,nearest]),axis=0)
    print(f'avg eigenfunc error: {np.mean(efnc_err):.4e}')
