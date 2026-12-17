# How does SPORT work on the back end?

**For interested users, we provide basic notes on the structure of the code below as a starting point. For advanced users (e.g., people who might want to add their modifications to SPORT), we strongly recommend reading [Dewberry et al. (2026)]() for details.**

## General notes about SPORT:

SPORT has two main steps: (1) set up a model (of a rotating object, like a planet or star), and (2) calculate the oscillation modes for the model. Most of the modules in SPORT are designed to support these two steps, by, e.g., setting up grids for the model, or implementing function interpolation methods.

SPORT defines seven primary classes in the form of [pytrees](https://docs.jax.dev/en/latest/pytrees.html#working-with-pytrees), which are nested container-like structures that can be passed through JAX transformations and JIT compilation.
* `zmesh` -- 1D mesh with an arbitrary number of segmentations ["subdomains"] across a domain (in SPORT, this is usually used for the radial/quasiradial domain)
* `lmesh` -- 1D mesh with some number of subdomains across a domain -- however, unlike `zmesh`, `lmesh` doesn't allow for arbitrary segmentation (in SPORT, this is usually used for the latitudinal domain)
* `sphMap` -- mapping between arbitrary spheroidal coordinates (i.e., the coordinates referenced by a zmesh and lmesh) and spherical coordinates
* `axiEqm` -- axisymmetric, rotating equilibrium structure (defines variables like rotation rate, density, effective gravity, Schwarzschild discriminants to describe stable stratification, Coriolis force, etc.), evaluated on a given zmesh/lmesh/sphMap
* `waveSol` -- stores output wave solutions; see [Calculate oscillation modes from model](#calculate-oscillation-modes-from-model)
* `ORB` -- Oscillating and Rotating Body; interface class for easily building models, storing solutions, and user I/O
* `aaaProx` -- AAA approximator for a 1D function (or a collection of functions that are functions of the same variable); see [Interpolation functions](#interpolation-functions)

---

## Miscellaneous functions:

* `array_utils.py` -- includes useful array functions (e.g., contracting, slicing, shifting array blocks above/below diagonal)

## Setup for 1D radial calculations:

* `chebyshev.py` -- functions describing grid points, weights, and evaluations of basis (Chebyshev and cardinal Gauss-Lobatto) functions

* `zmeshes.py` -- defines `zmesh` pytrees using either Chebyshev (glbChebZmesh) or Cardinal (glbCardZmesh) on Gauss-Lobatto nodes mapped to each subdomain (glbChebZmesh is primarily used for solving Poisson's equation during model building, and glbCardZmesh is used for mode/wave calculations)

## Setup for 1D latitudinal calculations:

* `gegenbauer.py` -- functions for computing Gegenbauer polynomials (and their quadrature nodes/weights), which are a superset of both Chebyshev and Legendre polynomials

* `legendre.py` -- similar to `chebyshev.py`, but for Legendre polynomials; wraps gegenbauer.py to calculate Legendre polynomials

* `lmeshes.py` -- defines an `lmesh`; similar to `zmeshes.py`, but for Legendre polynomials

## Interpolation functions:

* `aaa.py` -- defines `aaaProx` class, implementing the [AAA method](https://ui.adsabs.harvard.edu/abs/2018SJSC...40A1494N/abstract) for accurately approximating functions on an arbitrary grid
    -  Note that building the AAA function is probably the slowest part of the code! But once built, evaluating the interpolation is relatively fast.
    - `aaa.py` also includes optional numpy (non-JAX) version, though using numpy means not being able to take advantage of JAX's autodifferentiability

* `fdiff.py` -- implements the [Fornberg finite difference algorithm](https://people.sc.fsu.edu/~jburkardt/m_src/differ_arbitrary/fornberg.pdf) for interpolation or differentiation.
    - As an interpolation method, this is faster than AAA, but slower than linear interpolation; it may not work in some special cases (e.g., if multiple gridpoints have same value)

* `interpolation.py` -- wraps functions for interpolating (linear, Fornberg, AAA); also includes 2D interpolation method called `latiterp()`, which is used when there are two radial grids that share a latitudinal grid

## Model building:

* `coordinates.py` -- defines and builds `sphMap` class

* `equilibria.py` -- defines and builds `axiEqm` class

* `poisson.py` -- solves Poisson's equation across a set of subdomains in one of three ways: (1) in 1D spherical symmetry, (2) in 2D axial symmetry using spherical coordinates, or (3) in 2D axial symmetry using general spheroidal coordinates

* `flattening.py` -- calculates equilibrium structure of a rotating barotropic model in spherical coordinates, following the general steps:
    1. start from a "barotropic approximator" (that is, an `aaaProx` for a collection of variables like density, pressure, and adiabatic indices, as functions of pseudo-enthalpy)
    2. from the density profile, solve Poisson's equation (calling `poisson.py` in 2D axisymmetric mode with spherical coordinates) to get a new gravitational potential
    3. compute a pseudo-enthalpy from this potential
    4. calculate a density profile from the pseudo-enthalpy (using the barotropic approximator)
    5. iterate steps ii-iv until convergence

* `surfaces.py` -- helps accurately map from spherical coordinates to spheroidal coordinates; it does this by extracting surfaces of constant pseudo-enthalpy in spherical coordinates

* `barotropes.py` -- this is the main model-building module in SPORT, and it has a few key functions:
    - `baroprox()` generates a barotropic approximator: it calculates the total potential (calling 1D spherical `poisson.py`), calculates the pseudo-enthalpy, and uses the pseudo-enthalpy to generate the approximator
    - `omprox()` generates a "rotation approximator" (that is, an `aaaProx` for the rotation profile and rotation potential, as functions of cylindrical radius)
    - `baroflatten()` calculates flattening for equilibrium barotropic model, following the general steps:
        1. calculate equilibrium structure in spherical coordinates using `flattening.py`
        2. calculate coordinate mapping using `surfaces.py` and `coordinates.py`
        3. transfer enthalpy from spherical to spheroidal coordinates
        4. use barotropic approximator to approximate variables of interest (density, pressure, adiabatic indices)
        5. return an `axiEqm` pytree and other useful metadata
    - `barotransfer_np()` (a non-jittable version of the deprecated `barotransfer`) takes an input model that has already been flattened, then follows the general steps:
        1. map from the user input mapping to SPORT's spheroidal mapping; as part of this process, interpolating within regions bounded by discontinuities in density in the input model. Currently, discontinuities *must be identified by double points in the input rr0*.
        2. calls the general spheroidal mode of `poisson.py` to calculate a pseudo-enthalpy for the model
        3. computes a pseudo-enthalpy using by solving Poisson's equation in spheroidal coordinates, and uses this to compute other equilibrium quantities
        4. return an `axiEqm` pytree and other useful metadata

    `barotransfer_np()` is the only way to deal with models that have density discontinuities. Future iterations will include more functionality for discontinuous models.

* `polytropes.py` -- solves the 1D Lane-Emden equation to compute non-rotating polytropic solutions.

## Calculate oscillation modes/driven waves from a model:

* `projection.py` -- functions to do projections onto spherical harmonics

* `operators.py` -- functions for initializing operators that map spectral coefficients to grid-point evaluations (on both `zmesh` and `lmesh` grid-points)

* `viscous.py` -- functions for computing and projecting operators describing viscous forces

* `matrices.py` -- creates system matrices for the boundary value or eigenvalue problem for an input model (this input includes `zmesh`, `lmesh`, `sphMap` for interior of object, and `axiEqm`; plus harmonic indices to be included in solution), following the general steps:
    1. use `projection.py` to to project differential operators onto spherical harmonics
    2. place products into matrix, in a strategic way that makes the matrix diagonally-dominated
    3. set up boundary conditions and RHS vectors (e.g., forcing) for computing local discrete boundary Green's functions

    System matrices can be set up locally (for one subdomain at a time) or globally (across all subdomains simultaneously). The global option enables fast, parallelized but memory intensive solves, while the local option is used for slower but more memory-efficient solves

* `solver.py` -- given the usual inputs (meshes, mappings, equilibrium model, and harmonic indices), plus wave frequency (`sg`) and optional forcing (`fp`), directly solves boundary value problems describing local Green's functions for each subdomain (can either use global method `'vmap'` or local method `'scan'`), then stitches them together

* `tides.py` -- generates and projects a RHS forcing term for a tidal potential from a point mass, and defines `compute_tides()` function that wraps the relevant solvers from `solver.py`

* `eigen.py` -- provides `compute_modes()` and `compute_modes_scipy()` functions that compute free oscillation modes using Arnoldi iterative methods (implemented in transformable/jittable JAX, and using a matvec operator passed to `scipy`'s `scipy.sparse.linalg.eigs`, respectively). Also includes functions for approximating eigenvalues from AAA poles

* `waves.py` -- defines `waveSol` pytrees that store spectral data for wave solutions (in host-pinned rather than device memory), and provides functions for computing grid-space wave evaluations and auditing solution resolvedness

## User interface:

* `orbs.py` -- defines `ORB` (Oscillating and Rotating Body) interface, which in turn includes wrappers for all other functionality

* `io.py` -- functions for writing/reading `ORB` class into/from hdf5 files

* `plotting.py` -- routines for plotting stuff, including:
    - `plot_eqm()` plots equilibrium model (either 1D or 2D)
    - `plot_wave()` plots a single wave (cross-sectional maps, power spectra - also either 1D or 2D)
    - `plot_wave_field()`
