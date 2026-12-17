import numpy as np
import matplotlib.pyplot as plt
import jax
import sport
try:
    from rubis.api import deform
    from rubis.rotation_profiles import solid
    from rubis.config import (
        CompositePolytropeConfig,
        DeformationConfig,
        RotationConfig,
        SolverOptions,
    )
except:
    raise ValueError('this script requires an installation of RUBIS ' \
                    +'(https://github.com/pierrehoudayer/RUBIS/)')

def rubis_cpoly(Om,Nr,Nm,rDl,lPs,nns,verbose=True):

    config = DeformationConfig(
        model=CompositePolytropeConfig(
            indices=nns,target_pressures=lPs,density_jumps=rDl,
            radius=1.0,mass=1.0,n_points=Nr,
        ),
        rotation=RotationConfig(profile=solid,target=Om),
        solver=SolverOptions(
            method="auto",max_degree=2*Nm+1,angular_resolution=2*Nm+1,
            full_rate=1,mapping_precision=1.0e-10,spline_order=5,
            lagrange_order=2,external_domain_res=101,verbose=verbose,
        ),
    )

    model, vacuum, info = deform(config)
    assert vacuum is not None
    if verbose:
        print(f"\nMethod          : {info.method}")
        print(f"Material domains: {model.n_domains}")
        print(f"Material points : {model.n_points}")
        print(f"Vacuum points   : {vacuum.n_points}")
        print(f"Polar radius    : {info.polar_radius_history[-1]:.10f}")
        print(f"Final error     : {info.error:.3e}")

    return model

def rubis_cpoly_orb(
    Ns,Nz,Nm,
    Om: float=0.,
    Nr: int=501,
    rDl: tuple=(1./1.648721270700128,),
    lPs: tuple=(-0.5056372477506632,-np.inf),
    poly_ns: tuple=(3.,1.5),
    verbose: bool=True,
    Gm1=5./3,
    interfaces=None,
):
    model = rubis_cpoly(Om,Nr,Nm,rDl,lPs,poly_ns,verbose)

    # default RUBIS polytropes are already in units of G=M=R=1
    rr0,rh0,pp0 = model.r2d,model.rho,model.p
    rh0[-1] = 0
    pp0[-1] = 0

    if interfaces is None:
        interfaces = np.linspace(0,1.,Ns+1)
    req = rr0[:,Nm]

    if len(rDl)>0:
        dr = np.sum(np.diff(rr0,axis=0),axis=1)

        # explicitly set radii on either side of discties to dupes
        discts_idx = np.where(abs(dr)<=1./Nr/100)[0]
        rr0[discts_idx+1] = rr0[discts_idx]

        bot = 0
        gm0 = np.array([])
        for ii,top in enumerate(np.r_[discts_idx+1,Nr]):
            gm0 = np.r_[gm0,(1. + 1./poly_ns[ii])*np.ones(top-bot)]
            bot = top

        # set closest interface to match discts_idx
        closest = np.argmin(
            np.abs(interfaces[:,None] - req[discts_idx][None,:]),axis=0,
        )
        interfaces[closest] = req[discts_idx]

    else:
        gm0 = (1. + 1./poly_ns[0])*np.ones_like(rh0)

    srf_idx = np.argmin(np.abs(interfaces[:,None] - req[None,:]),axis=1)

    lm0 = jax.jit(sport.build_lmesh,static_argnames=('Nm',))(Nm,0,0)
    assert np.amax(abs(lm0.mu - model.t))<1e-14,'mu-grid mismatch'

    return sport.osc_rot_body(Ns=Ns,Nz=Nz,Nm=Nm,lm0=lm0,
        rr0=rr0,rh0=rh0,pp0=pp0,G10=Gm1,gm0=gm0,Om0=Om,
        surf_n=poly_ns[-1],srf_idx=srf_idx,
    )

