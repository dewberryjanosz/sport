import sport
import jax.numpy as jnp
from jax import jit,vmap,random
from jax.scipy.special import gamma
from test_utils import fun_testime
from sport.aaa import build_aaa
from sport.chebyshev import glb_grid
import matplotlib.pyplot as plt
plt.ioff()

N = 100
Nh = 1001
itm= 100

xx = glb_grid(N)[1:-1]

@jit(static_argnames=('Nh',))
def aaa_gamma_eval(xx,Nh,zlim=jnp.array([-3,3])):
    zz = zlim[0] + (1 - xx)*(zlim[-1]-zlim[0])/2.
    zh = jnp.linspace(zlim[0],zlim[-1],Nh + 2)[1:-1]
    aaa = build_aaa(gamma(zz),zz,itmax=itm)

    # exclude values at poles:
    tst = gamma(zh)
    singular = jnp.isnan(tst) + jnp.isinf(tst) + (abs(zh)<1e-15)
    diff= jnp.where(
        singular,0,aaa.eval(zh) - gamma(zh),
    )
    return diff

@jit(static_argnames=('Nh',))
def aaa_gamma_poles(xx,Nh,zlim=jnp.array([-3,3])):
    zz = zlim[0] + (1 - xx)*(zlim[-1]-zlim[0])/2.
    zh = jnp.linspace(zlim[0],zlim[-1],Nh + 2)[1:-1]
    aaa= build_aaa(gamma(zz),zz,itmax=itm)
    return jnp.array([
        aaa.pol[jnp.argmin(abs(aaa.pol + 3))],
        aaa.pol[jnp.argmin(abs(aaa.pol + 2))],
        aaa.pol[jnp.argmin(abs(aaa.pol + 1))],
        aaa.pol[jnp.argmin(abs(aaa.pol))],
    ])

@jit(static_argnames=('Nh',))
def aaa_heaviside_eval(xx,Nh,zlim=jnp.array([-1,1])):
    xx = jnp.linspace(-1,1,501)[1:-1]
    zz = zlim[0] + (1 - xx)*(zlim[-1]-zlim[0])/2.
    zh = jnp.linspace(zlim[0],zlim[-1],Nh + 2)[1:-1]
    aaa = build_aaa(jnp.heaviside(zz,0),zz,itmax=itm)
    return aaa.eval(zh) - jnp.heaviside(zh,0)

@jit(static_argnames=('Nh',))
def aaa_sinc_eval(xx,Nh,zlim=jnp.array([0,1])):
    zz = zlim[0] + (1 - xx)*(zlim[-1]-zlim[0])/2.
    zh = jnp.linspace(zlim[0],zlim[-1],Nh + 2)[1:-1]
    aaa = build_aaa(jnp.sinc(zz),zz,itmax=itm)
    return aaa.eval(zh) - jnp.sinc(zh)

@jit(static_argnames=('Nh',))
def aaa_sinc_deriv(xx,Nh,zlim=jnp.array([0,1])):
    zz = zlim[0] + (1 - xx)*(zlim[-1]-zlim[0])/2.
    zh = jnp.linspace(zlim[0],zlim[-1],Nh + 2)[1:-1]
    aaa = build_aaa(jnp.sinc(zz),zz,itmax=itm)
    return aaa.diff(zh) - (jnp.cos(jnp.pi*zh) - jnp.sinc(zh))/zh

functions = [
    aaa_gamma_eval,
    aaa_gamma_poles,
    aaa_heaviside_eval,
    aaa_sinc_eval,
    aaa_sinc_deriv,
]

answers = [
    jnp.zeros(Nh),
    jnp.array([-3.,-2.,-1.,0]),
    jnp.zeros(Nh),
    jnp.zeros(Nh),
    jnp.zeros(Nh),
]

tolerances = [1e-10] * 5

def aaa_pole_cleaning(N):
    xx = random.uniform(random.key(0),(N,))*8 - 4.
    yy = random.uniform(random.key(10),(N,))*2 -1. + xx**3/16.
    zz = xx + 1.j*yy
    ff = jnp.sqrt(2. + zz**2)/(zz - 4.)
    aaa_uncleaned = build_aaa(ff,zz,itmax=100,rtol=0,ctol=0)
    aaa_cleaned = build_aaa(ff,zz,itmax=100,rtol=0,ctol=1e-10)

    poluted = aaa_uncleaned.pol
    cleaned = aaa_cleaned.pol

    f,ax = plt.subplots()
    ax.scatter(xx,yy,c=abs(ff),label='Data')
    ax.plot(poluted.real,poluted.imag,'ro',label='Uncleaned poles')
    ax.plot(cleaned.real,cleaned.imag,'o',label='Cleaned poles')
    ax.set(
        xlim=(-6,6),ylim=(-6,6),
        xlabel='$Re[$pole$]$',ylabel='$Im[$pole$]$',
    )
    ax.legend(fontsize=14,loc='upper left')
    plt.tight_layout()
    plt.show()

if __name__=="__main__":

    print('\n##################################')
    print('testing AAA function approximation')
    print('##################################\n')

    passfail = []
    for fun,ans,tol in zip(functions,answers,tolerances):
        passfail.append(fun_testime(fun,ans,tol=tol,xx=xx,Nh=Nh))

    npass = len([i for i in passfail if i==True])
    print(f'\n{npass}/{len(passfail)} tests passed\n')

    print('\n#############################################')
    print('testing cleanup on chebfun moustache example!')
    print('#############################################\n')
    aaa_pole_cleaning(2000)
