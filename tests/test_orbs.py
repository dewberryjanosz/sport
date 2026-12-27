import sport
import numpy as np
import jax.numpy as jnp
from test_utils import fun_testime
import argparse
import jax

parser = argparse.ArgumentParser(description="ORB test inputs")
parser.add_argument(
    "-i","--iter_method",type=str,default='scipy',
    help="iteration method used for mode calc ('scipy' or 'jax')",
)
parser.add_argument(
    "-zb","--zbasis",type=str,default='cardinal',
    help="zeta basis ('cardinal' or 'chebyshev')"
)
parser.add_argument("-s","--Ns",type=int,default=10,help="Number of subdomains")
parser.add_argument("-z","--Nz",type=int,default=16,help="Chebyshev resolution")
parser.add_argument("-m","--Nm",type=int,default=30,help="Legendre quadrature res")

args = parser.parse_args()
Ns,Nz,Nm,method,zbasis = args.Ns,args.Nz,args.Nm,args.iter_method,args.zbasis

def isentropic_n1nr_fmode(Ns,Nz,Nm,method,zbasis):
    # reference: Lai 2021
    orb = sport.osc_rot_body(Ns=Ns,Nz=Nz,Nm=Nm,poly_n=1.,G10=2.,Om0=0.)
    orb = orb.compute_modes(
        sg_srch=1.227,mm=2,lmin=2,lmax=2,par=1,Nsrch=1,
        verbose=False,iter_method=method,zbasis=zbasis,
    )
    return jnp.array(abs(np.array(orb.mode.sg)[0] - 1.22695))

def n3_flattened_rosette(Ns,Nz,Nm,method,zbasis):
    # reference: Ballot 2012
    orb = sport.osc_rot_body(Ns=Ns,Nz=Nz,Nm=Nm,poly_n=3.,G10=5./3.,Om0=0.379)
    orb = orb.compute_modes(
        sg_srch=1.915,mm=0,lmin=1,lmax=25,par=-1,Nsrch=1,
        verbose=False,iter_method=method,zbasis=zbasis,
    )
    return jnp.array(abs(np.array(orb.mode.sg)[0] - 1.915))

def n3_unflattened_rosette(Ns,Nz,Nm,method,zbasis):
    # reference: Takata & Saio (2013)
    orb = sport.osc_rot_body(Ns=Ns,Nz=Nz,Nm=Nm,poly_n=3.,G10=5./3.,Om0=0.)
    orb = orb.compute_modes(
        sg_srch=1.72,mm=0,lmin=1,lmax=25,par=-1,Nsrch=1,Om=0.2,
        verbose=False,iter_method=method,zbasis=zbasis,
    )
    return jnp.array(abs(np.array(orb.mode.sg)[0] - 1.7195))

def isentropic_n1_imode(Ns,Nz,Nm,method,zbasis):
# reference: Dewberry & Lai (2022) 
    orb = sport.osc_rot_body(Ns=Ns,Nz=Nz,Nm=Nm,poly_n=1.,G10=2.,Om0=0.3)
    orb = orb.compute_modes(
        sg_srch=-1.14*0.3,mm=2,lmin=2,lmax=16,par=1,Nsrch=1,
        verbose=False,iter_method=method,zbasis=zbasis,
    )
    return jnp.array(abs(np.array(orb.mode.sg)[0] + 1.141*0.3))

functions = [
    isentropic_n1nr_fmode,
    n3_flattened_rosette,
    n3_unflattened_rosette,
    isentropic_n1_imode,
]
Ntst = len(functions)
answers = [0] * Ntst
tolerances = [1e-3] * Ntst

if __name__=="__main__":

    print('\n#############################')
    print('testing ORB init/calculations')
    print('#############################\n')

    passfail = []
    for fun,ans,tol in zip(functions,answers,tolerances):
        passfail.append(
            fun_testime(
                fun,ans,tol=tol,Ns=Ns,Nz=Nz,Nm=Nm,method=method,zbasis=zbasis,
            ),
        )

    npass = len([i for i in passfail if i==True])
    print(f'\n{npass}/{len(passfail)} tests passed\n')
