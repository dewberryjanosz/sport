import jax
import jax.numpy as jnp
from sport.waves import shear_stress
from sport.coordinates import metric
from sport.chebyshev import glb_grid

Gb = 1024**3
def mem_status():
    devices = jax.local_devices()
    for dev in devices:
        stat = dev.memory_stats()
        if stat is not None:
            print('memory status for',dev,':')
            print(stat['bytes_in_use']/Gb,'/',stat['bytes_limit']/Gb,'Gb in use')

@jax.jit
def visc_dissipation(idx,om,orb,lm,jj,jt,mus):
    jis = -1.j * om * shear_stress(idx,orb.tide,orb.zmi,orb.mapi,lm,jj,jt)
    gij = metric(orb.mapi)
    sij = jnp.einsum('ki...,jk...->ji...',gij,jnp.einsum('jk...,ki...->ji...',gij,jis))
    S2 = jnp.sum(jnp.sum(jnp.conj(sij)*jis,axis=1),axis=0).real
    return jnp.sum(mus*S2*orb.mapi.dV)

@jax.jit
def fric_dissipation(idx,om,orb,gm):
    xi = orb.tidal_displacement(idx)
    return jnp.sum(
        jnp.abs(jnp.sum(jnp.conj(xi)*xi,axis=0))*orb.mapi.dV*orb.eqm.rho,
    ) * gm * om**2/ 2.


