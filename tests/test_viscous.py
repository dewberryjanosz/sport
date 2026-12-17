import sport
import jax
import numpy as np
from sport.viscous import *
from sport.fdiff import fd_mat

i = 4
nu= 1e-3
fdacc = 4
orb = sport.osc_rot_body(Ns=10,Nz=16,Nm=100,poly_n=1.,Om0=0,G10=2.)
orb = orb.compute_modes(sg_srch=1.22,mm=2,lmin=2,lmax=2,par=1,stol=10,Nsrch=1)

lm,jj,jt = sport.wave_lbasis(orb.Nm,2,2,2,par=1)
abc = jnp.swapaxes(jnp.array(np.array(orb.mode.cf[0,:3,i,:len(jj)])),0,1)

zm = jax.tree_util.tree_map(lambda x: x[i],orb.zmi)
imap = jax.tree_util.tree_map(lambda x: x[i],orb.mapi)
eqm = jax.tree_util.tree_map(lambda x: x[i],orb.eqm)

# check operator for generating grid-pt evals:
d0  = d0_op(zm,imap,lm,jj,jt)
d0_mat = op_to_mat(d0)
xi_con = jnp.swapaxes((d0_mat @ abc.flatten()).reshape(lm.Nt,3,orb.Nz),0,1)

# check operator for generating first derivatives:
d1 = d1_op(zm,imap,lm,jj,jt,d0)
xi_z = jnp.swapaxes((op_to_mat(d1[0]) @ abc.flatten()).reshape(lm.Nt,3,zm.Nz),0,1)
xi_t = jnp.swapaxes((op_to_mat(d1[1]) @ abc.flatten()).reshape(lm.Nt,3,zm.Nz),0,1)
xi_p = jnp.swapaxes((op_to_mat(d1[2]) @ abc.flatten()).reshape(lm.Nt,3,zm.Nz),0,1)

# check operator for generating divergence:
div= div_op(imap,d0,d1)
DD = (op_to_mat(div) @ abc.flatten()).reshape(lm.Nt,zm.Nz)

# check operator for generating stress tensor components:
jsi = mixed_strain_op(zm,imap,lm,jj,jt)
jsi_mats= jax.vmap(op_to_mat)(jsi)
jsi_grid = jnp.array([
    jnp.swapaxes((jsi_mats[0] @ abc.flatten()).reshape(lm.Nt,3,orb.Nz),0,1),
    jnp.swapaxes((jsi_mats[1] @ abc.flatten()).reshape(lm.Nt,3,orb.Nz),0,1),
    jnp.swapaxes((jsi_mats[2] @ abc.flatten()).reshape(lm.Nt,3,orb.Nz),0,1),
])

rr,rrt,rrz = imap.rr,imap.rrt,imap.rrz
rrzz,rrtz,rrtt = imap.rrzz,imap.rrtz,imap.rrtt
rtri2=-imap.gtz*imap.rrz
rtri = rtri2*imap.rr
rinv = jnp.where(rr==0,0,1./rr)
Ss = imap.Ss
Cc = lm.mu[:,None]

jsi_sph = jnp.array([
    [
        2*xi_z[0] - 2.*DD/3.,
        xi_t[0] + rr**2*xi_z[1],
        xi_p[0] + (rr*Ss)**2 * xi_z[2],
    ],
    [
        rinv**2*xi_t[0] + xi_z[1],
        2*(xi_t[1] + rinv*xi_con[0]) - 2.*DD/3.,
        Ss**2*xi_t[2] + xi_p[1],
    ],
    [
        (rinv/Ss)**2 * xi_p[0] + xi_z[2],
        xi_t[2] + xi_p[1] / Ss**2,
        2*(xi_p[2] + rinv*xi_con[0] + (Cc/Ss)*xi_con[1]) - 2.*DD/3.,
    ],
])
print('error in jsi operator:',jnp.linalg.norm(jsi_grid - jsi_sph))

