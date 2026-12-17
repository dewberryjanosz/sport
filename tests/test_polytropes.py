import os
# # uncomment to check CPU performance:
# os.environ["JAX_PLATFORMS"]="cpu"
from test_utils import *
from sport.polytropes import *
from sport.zmeshes import *
from sport.orbs import polytropic_orb
from jax import jit,devices
print('computing on',devices())

Ns,Nz,Nm,Gm1 = 10,16,100,2.
zbt = 'cardinal'
lmax= 100
Oms = jnp.linspace(0,0.9,10)
nns = jnp.linspace(0.5,4.,8)

@jit
def polytrope_1d(n):
    return poly1d(n=n,Ns=Ns,Nz=Nz)[2]

@jit(static_argnames=('Ns','Nz','Nm','lmax'))
def polytrope_2d(n,Om,Ns=Ns,Nz=Nz,Nm=Nm,Gm1=Gm1,zbt=zbt,lmax=lmax):
    orb,err = polytropic_orb(
        poly_n=n,Ns=Ns,Nz=Nz,Nm=Nm,
        Om=Om,Gm1=Gm1,zbasis=zbt,
    )
    return orb.virial_err(lmax=lmax)

fun1 = [polytrope_1d,polytrope_1d]
zm = poly1d(n=1,Ns=Ns,Nz=Nz)[0]
ans1 = [
    jnp.sinc(zm.zz) * jnp.pi / 4.,
    jnp.ones_like(zm.zz) * 0.23873241463784292,
]
tol1 = [1e-14,1e-14,1e-5,1e-7,1e-7]
nval1 = [1.,0.]

Ntst = nns.size*Oms.size
fun2 = [polytrope_2d for _ in range(Ntst)]
ans2 = [0 for _ in range(Ntst)]
tol2 = [1e-4 for _ in range(Ntst)]
pars = [(n,O) for n in nns for O in Oms]

if __name__=="__main__":

    print('\n########################################')
    print('testing polytropic model building')
    print('########################################\n')

    passfail = []
    for fun,ans,tol,nval in zip(fun1,ans1,tol1,nval1):
        passfail.append(fun_testime(fun,ans,tol=tol,n=nval))

    print(f'\nbuilding flattened models with Ns={Ns},Nz={Nz},Nm={Nm}:')

    for fun,ans,tol,(nval,Omval) in zip(fun2,ans2,tol2,pars):
        print(f'\n\nn={nval},Om={Omval:.2f}')
        passfail.append(
            fun_testime(fun,ans,tol=tol,n=nval,Om=Omval))

    npass = len([i for i in passfail if i==True])
    print(f'\n{npass}/{len(passfail)} tests passed\n')
