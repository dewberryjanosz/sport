import os
import jax
import jax.numpy as jnp
import numpy as np
import sport
import argparse
import matplotlib.pyplot as plt
from sport.plotting import context
from sport.matrices import glob_osc_mats
from sport.tides import proj_ftide,compute_tides
from sport.linalg import tridiag_solve,tridiag_solve_np,constitrid
from time import perf_counter
plt.rcParams.update(context)

parser = argparse.ArgumentParser(description="Ns scaling example args")
parser.add_argument("-z","--Nz",type=int,default=16,help="Chebyshev resolution")
parser.add_argument("-m","--Nm",type=int,default=100,help="Legendre quadrature res")
parser.add_argument("-n","--mus",type=float,default=None,help="Kinematic shear viscosity")
parser.add_argument("-g","--gm",type=float,default=None,help="Frictional damping coeff")
parser.add_argument("-s","--seed",type=float,default=100,help="random seed")
args = parser.parse_args()

def tide_time(Ns_vals,lmaxes,Nz,Nm,mus,gm,seed,OMP):

    if mus is not None:
        outdir = f'./Ns_scale_Nz{Nz}Nm{Nm}_mus{mus:1e}_OMP{OMP}/'
        Nlmax = 1024
    elif gm is not None:
        outdir = f'./Ns_scale_Nz{Nz}Nm{Nm}_gm{gm:1e}_OMP{OMP}/'
        Nlmax = 1024
    else:
        outdir = f'./Ns_scale_Nz{Nz}Nm{Nm}_inviscid_OMP{OMP}/'
        Nlmax = 2048

    os.makedirs(outdir,exist_ok=True)
    np.save(outdir + 'Ns_vals.npy',Ns_vals)
    np.save(outdir + 'lmaxes.npy',lmaxes)

    dtshp = (len(lmaxes),len(Ns_vals))
    dt_vmap,dt_scan,dt_trij,dt_trid,dt_fulj,dt_full = [np.zeros(dtshp) for _ in range(6)]

    for j,Ns in enumerate(Ns_vals):
        print(f'\nNs={Ns}')
        orb = sport.osc_rot_body(Ns=Ns,Nz=Nz,Nm=Nm,Om0=0.5,poly_n=1.,G10=5./3)
        mu_s= None if mus is None else mus * jnp.ones_like(orb.eqm.rho)

        for i,lmax in enumerate(lmaxes):

            print(f'\nlmax={lmax}')
            Nl = int((lmax - 2)/2) + 1
            lm,jj,jt = sport.wave_lbasis(Nm,2,2,lmax,1)

            fp = jax.jit(proj_ftide)(orb.mapi,lm,jj,jnp.array([0]))

            # pre-compute global mats, both for method=='vmap' and for LU decomp
            if Ns*lmax<=Nlmax:
                Ag,Bg,Cg,*_ = jax.jit(glob_osc_mats)(
                    zm=orb.zmi,imap=orb.mapi,eqm=orb.eqm,lm=lm,jj=jj,jt=jt,
                    Om=None,gm=gm,mus=mu_s,mub=None,
                )
            else:
                Ag,Bg,Cg = [None]*3

            for method,dt,save in zip(
                ['vmap','scan'] if Ns*lmax<=Nlmax else ['scan'],
                [dt_vmap,dt_scan] if Ns*lmax<=Nlmax else [dt_scan],
                ['dt_vmap','dt_scan'] if Ns*lmax<=Nlmax else ['dt_scan'],
            ):
                # warm-up vmap calculation
                tic = perf_counter()
                sgs,cfg,cgx = jax.jit(compute_tides,static_argnames=('method',))(
                    sgs=1.,gm=gm,mus=mu_s,mub=None,zm=orb.zmi,xm=orb.zmx,
                    imap=orb.mapi,xmap=orb.mapx,eqm=orb.eqm,
                    lm=lm,jj=jj,jt=jt,jtide=jnp.array([0]),Om=None,
                    Ag=Ag,Bg=Bg,Cg=Cg,Lg=None,Ug=None,fp=fp,
                    method=method,
                )
                _ = [a.block_until_ready() for a in (sgs,cfg,cgx)]
                toc = perf_counter()
                print(f'{toc-tic:.4e}s for warm-up SPORT '+method+' calculation')

                # log-compiles flag is to ensure that JAX is not hitting a cache miss
                tic = perf_counter()
                with jax.log_compiles(True):
                    sgs,cfg,cgx = jax.jit(compute_tides,static_argnames=('method',))(
                        sgs=1.,gm=gm,mus=mu_s,mub=None,zm=orb.zmi,xm=orb.zmx,
                        imap=orb.mapi,xmap=orb.mapx,eqm=orb.eqm,
                        lm=lm,jj=jj,jt=jt,jtide=jnp.array([0]),Om=None,
                        Ag=Ag,Bg=Bg,Cg=Cg,Lg=None,Ug=None,fp=fp,
                        method=method,
                    )
                _ = [a.block_until_ready() for a in (sgs,cfg,cgx)]
                toc = perf_counter()
                print(f'{toc-tic:.4e}s for timed SPORT '+method+' calculation')
                dt[i,j] = toc - tic
                np.save(outdir + save + '.npy',dt)

            if Ns*lmax<=Nlmax:
                # Thomas iteration solves with JAX
                D = (Ag + Bg + Cg).block_until_ready()
                del Ag,Bg,Cg
                L = jax.random.uniform(jax.random.key(seed),D.shape)[1:].block_until_ready()
                U = jax.random.uniform(jax.random.key(seed*2),D.shape)[:-1].block_until_ready()
                fp= fp.reshape(Ns,Nl*5*Nz)
                _ = jax.jit(tridiag_solve)(D,fp,L,U).block_until_ready()
                with jax.log_compiles(True):
                    tic = perf_counter()
                    _ = jax.jit(tridiag_solve)(D,fp,L,U).block_until_ready()
                    toc = perf_counter()
                print(f'{toc-tic:.4e}s for timed JAX tridiagonal solve')
                dt_trij[i,j] = toc - tic
                np.save(outdir + 'dt_trij.npy',dt_trij)

                Dn,fn,Ln,Un = np.array(D),np.array(fp),np.array(L),np.array(U)
                tic = perf_counter()
                _ = tridiag_solve_np(Dn,fn,Ln,Un)
                toc = perf_counter()
                dt_trid[i,j] = toc - tic
                print(f'{toc-tic:.4e}s for numpy tridiagonal solve')
                np.save(outdir + f'dt_trid.npy',dt_trid)

                # direct LU-decompositions for the equivalent full matrix
                if Ns*Nz*5*Nl<=40000:
                    M = constitrid(D,L,U).block_until_ready()
                    del D,L,U
                    _ = jax.jit(jnp.linalg.solve)(M,fp.flatten())
                    with jax.log_compiles(True):
                        tic = perf_counter()
                        _ = jax.jit(jnp.linalg.solve)(M,fp.flatten()).block_until_ready()
                        toc = perf_counter()
                    print(f'{toc-tic:.4e}s for timed JAX full solve')
                    dt_fulj[i,j] = toc - tic
                    np.save(outdir + 'dt_fulj.npy',dt_fulj)

                    Mn = np.array(M)
                    del M
                    tic = perf_counter()
                    _ = np.linalg.solve(Mn,fn.flatten())
                    toc = perf_counter()
                    print(f'{toc-tic:.4e}s for numpy full solve')
                    dt_full[i,j] = toc - tic
                    np.save(outdir + f'dt_full.npy',dt_full)
                else:
                    del D,L,U

if __name__=="__main__":

    for k in args.__dict__.keys(): print(k+'=',args.__dict__[k])
    tide_time(
        Ns_vals=np.array([4,8,16,32,64]),
        lmaxes=np.array([4,8,16,32,64]),
        Nz=args.Nz,Nm=args.Nm,mus=args.mus,gm=args.gm,
        seed=args.seed,
        OMP=int(os.environ["OMP_NUM_THREADS"]),
    )
