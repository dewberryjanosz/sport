import os
import jax.numpy as jnp
# # uncomment to check CPU performance:
# os.environ["JAX_PLATFORMS"]="cpu"
from sport.io import *
from sport.orbs import polytropic_orb,orb_stat,ORB
from jax import jit,tree_util

Ns,Nz,Nm,Gm1,n,Om = 10,16,100,2.,1.,0.6

if __name__ == "__main__":

    orb,err = jit(polytropic_orb,static_argnames=orb_stat)(
        poly_n=n,Ns=Ns,Nz=Nz,Nm=Nm,Om=Om,Gm1=Gm1,
    )

    # Write and read in orb
    write_orb(orb,'test.hdf5')
    testorb = read_orb(ORB,'test.hdf5')

    # Compare orbs
    for key, object in testorb.__dict__.items():
        print('comparing',key+'s')
        if tree_util.tree_structure(object).num_nodes > 1:
            c1, aux1 = testorb.__dict__[key].tree_flatten()
            c2, aux2 = orb.__dict__[key].tree_flatten()
            if key not in ['bprx','oprx']:
                for cc1,cc2 in zip(c1,c2):
                    print(jnp.linalg.norm(cc1 - cc2))
            for akey in aux1.keys():
                print(akey,aux1[akey],aux2[akey])
        else:
            print(key, object)
    os.remove('test.hdf5')
