# Stellar and Planetary Oscillations including Rotation and Tides (SPORT)

## Introduction
SPORT is an open-source, GPU-accelerated package for computing the free oscillation modes and externally driven waves of rapidly rotating, centrifugally flattened planets and stars.

- **Status:** Active Development
- **Latest Version:** `v0.1.0`
- **License:** GPL-3.0  

## Local installation
SPORT can be installed locally with `pip` or [uv](https://docs.astral.sh/uv/).

1. **Ensure that pip or uv is installed:**
    uv installation instructions can be found [here.](https://docs.astral.sh/uv/getting-started/installation/)

2. **Clone the respository:**
    ```
    git clone git@github.com:dewberryjanosz/sport
    cd sport
    ```

3. **Install**
    Local installation with pip should simply require
    ```
    pip install .
    ```

## GPU support

To enable GPU acceleration, pre-install JAX for your accelerator of choice (e.g., "jax[cuda13]" for NVIDIA GPUs; supported platforms and installation instructions are available [here.](https://docs.jax.dev/en/latest/installation.html#supported-platforms)).

## Getting Started

The SPORT module primarily consists of a set of functions and data classes (all registered as `pytrees` in JAX) that hold arrays describing rotating equilibria and wave solution data. For user convenience, SPORT also includes an interface `ORB` (Oscillating and Rotating Body) class (also registered as a pytree). `ORB` instances can be built in a few ways: (1) by specifying polytropic index and rotation profile, (2) by providing background profiles for a 1D non-rotating model (for which SPORT will calculate rotational flattening assuming that the barotropic relationship between pressure and density is conserved), or (3) providing a 2D pre-flattened model. Note that for options (2) and (3), SPORT doesn't currently check how well your input model satisfies hydrostatic equilibrium. Errors in an input model will propagate through a flattening and wave calculation.

The following initializes an n=1.5, isentropic polytropic ORB rotating at 60% of its dynamical frequency, and plots profiles of its 2D flattened background state:

```
import sport

Om = 0.6 # rotation rate divided by dynamical frequency sqrt[G*M/R_eq^3]

orb = sport.osc_rot_body(
    Ns=20,         # number of quasiradial subdomains
    Nz=16,         # number of Gauss-Lobatto points in each subdomain
    Nm=30,         # number of Gauss-Legendre quadrature points in latitude
    poly_n=1.5,    # optional polytropic index
    Om0=Om,        # optional float or 1D profile of ang. velocity eval on cylindrical rr1
    rr0=None,      # optional 1D (option 2) or 2D (option 3) profile of spherical radius
    G10=5./3,      # float or 1D profile of first adiabatic exponent eval on rr0
    rh0=None,      # optional 1D profile of density evaluated on rr0
    pp0=None,      # optional 1D profile of pressure evaluated on rr0
    gm0=None,      # optional 1D profile of dln pp0/dln rh0 eval on rr0
    lm0=None,      # optional latitudinal basis (for option 3)
    filename=None, # optional hdf5 filename from previously built and saved ORB
    oblate=True,   # optional flag to avoid flattening an input set of profiles
)

orb.plot_eqm(
    plot_type='2D' # '1D' would plot radial profiles at several latitudes
)

```

Note that the first time an ORB is built with a given set of resolutions (Ns,Nz,Nm), SPORT's use of JAX's just-in-time compilation will take a while. Subsequent initializations of ORBs of the same type and with the same resolutions should reuse the cached compiled functions and consequently run much more quickly. The JAX [documentation](https://docs.jax.dev/en/latest/501/compilation-cache.html) has more information about how compilation caching can be tweaked.

ORBs include a variety of self-diagnostic and plotting methods, but their primary function lies in the methods
`compute_modes` and `compute_tides`. The following computes an plots an inertial mode for the ORB we just built:

```
om_srch = -1.16*Om
orb = orb.compute_modes(
    sg_srch=om_srch,    # target search frequency (rotating frame for rigid rotators,
                        # inertial frame for differential rotators)
    mm=2,               # azimuthal wavenumber
    lmin=2,             # minimum spherical harmonic degree in expansion of solution
    lmax=20,            # maximum spherical harmonic degree in expansion of solution
    par=1,              # equatorial parity of solution
)

orb.plot_mode(
    idx=0,              # index of  saved mode
    gridplot_type='2D', # 1D or 2D plots of grid-space perturbed variables
    specplot_type='1D', # 1D or 2D plots of spectral data
)

```

The `examples` directory includes scripts that demonstrate intended use patterns for SPORT, and produce the figures included in the code release paper (which itself is provided in the `paper` directory).

## Citation

The release paper for SPORT has been submitted to the American Astronomical Society Journals. If you use SPORT for your work in the meantime, please cite this repository and the arXiv pre-print.

```
@software{dewberryjanosz_2026_25312174,
  author       = {dewberryjanosz},
  title        = {dewberryjanosz/sport: Initial public release},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v0.1.0},
  doi          = {10.5281/zenodo.25312174},
  url          = {https://doi.org/10.5281/zenodo.25312174},
}
```

## Contact

* **Janosz Dewberry** - Developer ([@dewberryjanosz](https://github.com/dewberryjanosz))

Copyright (C) 2026, Janosz Dewberry (jdewberry@umass.edu)
