# Module: orbs
# Purpose: ORB pytree definition and initialization functions
# Copyright (C) 2026 Janosz Dewberry

# This file is part of SPORT. SPORT is free software: you can redistribute
# it and/or modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation, version 3.
# 
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
# 
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_pytree_node_class,Partial
from typing import Union,Callable
from time import perf_counter
from scipy.interpolate import pchip_interpolate
from . import waves,plotting as splt
from .barotropes import baroflatten,barotransfer,barotransfer_np,baroprox,omprox
from .zmeshes import build_chebyshev_zmesh
from .lmeshes import build_lmesh,lmesh,ell_indices,wave_lbasis,ell_effective
from .interpolation import finterp
from .polytropes import poly1d
from .aaa import aaaProx
from .poisson import poissolve_spheroidal
from .tides import compute_tides,proj_ftide
from .eigen import compute_modes,compute_modes_scipy,mode_map
from .io import write_orb,read_orb

@register_pytree_node_class
class ORB:
    '''
    Oscillating, Rotating Body (ORB)=user interface to SPORT operations.
    '''
    def __init__(self,
        zmi,zmx,lm0,mapi,mapx,eqm,bprx,oprx,tide,mode,poly_n,
        Ns,Nz,Nm,zbasis,
    ):
        self.zmi = zmi
        self.zmx = zmx
        self.lm0 = lm0
        self.mapi= mapi
        self.mapx= mapx
        self.eqm = eqm
        self.bprx= bprx
        self.oprx= oprx
        self.tide= tide
        self.mode= mode
        self.poly_n = poly_n

        self.Ns = Ns
        self.Nz = Nz
        self.Nm = Nm
        self.zbasis = zbasis

    def tree_flatten(self):
        children = (
            self.zmi,self.zmx,self.lm0,self.mapi,self.mapx,
            self.eqm,self.bprx,self.oprx,
            self.tide,self.mode,
            self.poly_n,
        )
        aux_data = {
            'Ns':self.Ns,'Nz':self.Nz,'Nm':self.Nm,'zbasis':self.zbasis,
        }
        return (children,aux_data)

    @classmethod
    def tree_unflatten(cls,aux_data,children):
        return cls(*children, **aux_data)

    def replace_leaf(self,**kwargs):
        '''
        "setter" for replacing dynamic leaves, primarily intended for updates
        to "wave" and "tide" with new wave solutions. Returns a new ORB 
        instance, rather than updating in-place
        '''
        leaves = {
            'zmi':self.zmi,'zmx':self.zmx,'lm0':self.lm0,
            'mapi':self.mapi,'mapx':self.mapx,
            'eqm':self.eqm,'bprx':self.bprx,'oprx':self.oprx,
            'tide':self.tide,'mode':self.mode,
            'poly_n':self.poly_n,
        }
        leaves.update(kwargs)
        aux_data = {
            'Ns':self.Ns,'Nz':self.Nz,'Nm':self.Nm,'zbasis':self.zbasis,
        }
        return ORB(**{**leaves,**aux_data})

    def filename(self):
        Omeq = self.eqm.Om[-1,self.Nm,-1]
        if jnp.all(self.eqm.dOz==0) and jnp.all(self.eqm.dOt==0):
            rdiff = 'rigid'
        else:
            rdiff = 'diff'
        return f'Ns{self.Ns}Nz{self.Nz}Nm{self.Nm}_zb' + self.zbasis + '_' \
                +f'polyn{self.poly_n}_Om{Omeq:.4f}_' + rdiff + '.hdf5'

    def write(self,filename=None,directory='./',verbose=False):
        if filename is None: filename = self.filename()
        write_orb(
            saveorb=self,
            filename=filename,
            directory=directory,
            verbose=verbose,
        )

    def mem(self):
        return np.sum(np.asarray([
            a.nbytes / 1024**3 for a in jax.tree.flatten(self)[0]
        ]))

    ########################################################################
    ################ ORB methods for computing volume-integrated diagnostics
    ########################################################################

    def total_mass(self):
        '''
        Computes the total mass of the ORB, by integrating over density. If
        the ORB is accurately computed and normalized, this should equal 1
        '''
        return jnp.sum(self.mapi.dV*self.eqm.rho)

    def total_am(self):
        '''
        Calculates total angular momentum.
        '''
        R = self.mapi.rr*self.mapi.Ss
        return jnp.sum(self.mapi.dV*self.eqm.rho*self.eqm.Om*R**2)

    def total_ke(self):
        '''
        Calculates total kinetic energy
        '''
        R = self.mapi.rr*self.mapi.Ss
        return jnp.sum(self.mapi.dV*self.eqm.rho*self.eqm.Om**2*R**2) / 2.

    def total_ie(self):
        '''
        Computes total internal energy
        '''
        return 3 * jnp.sum(self.mapi.dV * self.eqm.pp)

    def grav_pot(self,lmax=None,method='vmap'):
        '''
        Computes gravitational potential from the ORB's eqm, by solving
        Poisson's equation in the spheroidal coordinates defined by its
        coordinate mappings mapi and mapx.

        Args:
            lmax        Static argument specifying the maximum spherical
                        harmonic degree included in the expansion of the
                        potential (defaults to self.Nm). Reducing lmax will
                        reduce runtime, but may lead to a loss in accuracy
                        if the solution is unresolved.

            method      Static argument specifying the JAX transformation
                        used to compute the solution. "vmap" is usually the
                        fastest, but requires more RAM. "scan" is slower
                        but less memory intensive.

        Outputs
            phi         Grid-point (shape [Ns,Nt,Nz]) values of potential
        '''
        if lmax is None: lmax = self.Nm
        lmax = min(self.Nm,lmax)
        if lmax%2!=0: lmax+=1

        return jax.jit(poissolve_spheroidal,static_argnames=('method',))(
            zm=self.zmi,xm=self.zmx,imap=self.mapi,xmap=self.mapx,
            rho=self.eqm.rho,lm=self.lm0,jj=jnp.arange(0,lmax+1,2),
            method=method,
        )[0]

    def total_ge(self,phi=None,**kwargs):
        '''
        Computes total gravitational energy
        '''
        if phi is None:
            phi = self.grav_pot(**kwargs)
        return jnp.sum(self.mapi.dV*self.eqm.rho*phi) / 2.

    def virial_err(self,**kwargs):
        '''
        Computes Virial error quantifying the accuracy of the model [1].
        Values closer (farther) from zero indicate more (less) accurate
        models.

        [1] Rieutord M, Espinosa Lara F, Putigny B. 2016, J. Comp. Phys.,
        318, 277
        '''
        T = self.total_ke()
        U = self.total_ie()
        W = self.total_ge(**kwargs)
        return 1. + (2*T + U)/W

    ###########################################################################
    ################################################## wave calculation methods
    ###########################################################################

    def default_wave_par(self,foblate,mm,lmin,lmax,par,Om,stol,mus,mub,verbose):

        imap = self.mapi if jnp.any(self.eqm.Om!=0) or foblate else None

        if imap is not None:
            assert lmax - lmin <=self.Nm,'lmax must be <=Nm + lmin for oblate models'

        lmin,lmax = (int(v) for v in ell_effective(mm,lmin,lmax,par))
        Nl = (lmax - lmin)//(1 if par==0 else 2) + 1
        assert Nl <= self.Nm, f'Nl={Nl} exceeds waveSol storage (Nm={self.Nm})'

        if Om is None:
            if jnp.all(self.eqm.Om==0): stol = 10.
        else:
            assert isinstance(Om,(float,jnp.float64,np.float64)), \
                    'input Om should be a float or None'
            if jnp.any(self.eqm.Om!=0):
                print(
                    'input "Om" is intended for applying the Coriolis force ' \
                    +'in spherically symmetric models, and will be ignored ' \
                    +'for calculations involving centrifugally flattened ORBs'
                )
                Om = None

        if mub is not None:
            mub = mub * jnp.ones_like(self.mapi.rr)
        if mus is not None:
            assert jnp.all(self.eqm.dOz==0) and jnp.all(self.eqm.dOt==0), \
                    'shear viscosity is only supported for rigid rotators'
            mus = mus * jnp.ones_like(self.mapi.rr)

        if verbose:
            if imap is None:
                print('ignoring centrifugal flattening')
                if Om is None:
                    print('ignoring rotation entirely')
                elif isinstance(Om,(float,jnp.float64,np.float64)):
                    print(f'applying Coriolis force with rigid Omega={Om:.4f}')
            else:
                if Om is not None:
                    print(
                        'WARNING: input "Om" will be ignored for flattened ' \
                       +'ORBs, or with input "foblate=True"'
                    )
                Omeq = self.eqm.Om[-1,self.Nm,-1]
                print(f'including flattening, Omega(r=R_eq)={Omeq:.4f}')

            if mub is not None:
                mubeq = mub[-1,self.Nm,-1]
                print(f'including bulk viscosity (mu_b(R_eq)={mubeq:.4e})')

            if mus is not None:
                museq = mus[-1,self.Nm,-1]
                print(f'including shear viscosity (mu_s(R_eq)={museq:.4e})')

        return imap,lmin,lmax,Om,stol,mus,mub

    def compute_tides(self,
        sgf: Union[float,jax.Array],
        mm: int,
        lmin: int,
        lmax: int,
        par: int,
        ltide: int,
        ltmax: Union[int,None]=None,
        Om: Union[None,float]=None,
        gm: Union[float,None]=None,
        mus: Union[float,jax.Array,None]=None,
        mub: Union[float,jax.Array,None]=None,
        Ag: Union[jax.Array,None]=None,
        Bg: Union[jax.Array,None]=None,
        Cg: Union[jax.Array,None]=None,
        Lg: Union[jax.Array,None]=None,
        Ug: Union[jax.Array,None]=None,
        Xg: Union[jax.Array,None]=None,
        method: str='scan',
        foblate: bool=False,
        verbose: bool=True,
    ):
        if verbose:
            print(f'\nComputing tidal wave(s) with freq(s)')
            print(sgf,'\n')

        imap,lmin,lmax,Om,_,mus,mub = self.default_wave_par(
            foblate,mm,lmin,lmax,par,Om,None,mus,mub,verbose,
        )

        sub_inertial = np.any(
            [jnp.any(self.eqm.Om>=jnp.abs(s)/2.) for s in jnp.atleast_1d(sgf)]
        )
        if gm is None and mub is None and mus is None and sub_inertial:
            raise ValueError('tides require input "gm","mus", or "mub" for '\
                     +'frequencies in the sub-inertial (|om|<=2*Om) regime')

        lmm,jj,jt = wave_lbasis(self.Nm,mm,lmin,lmax,par)

        if ltmax is None: ltmax = ltide
        jtide = ell_indices(mm,ltide,ltmax,par)[0]
        fp = jax.jit(proj_ftide)(self.mapi,lmm,jj,jtide)

        tic = perf_counter()
        sgs,cfg,cgx = jax.jit(compute_tides,static_argnames=('method',))(
            sgs=sgf,gm=gm,mus=mus,mub=mub,zm=self.zmi,xm=self.zmx,
            imap=imap,xmap=self.mapx,eqm=self.eqm,
            lm=lmm,jj=jj,jt=jt,jtide=jtide,Om=Om,
            Ag=Ag,Bg=Bg,Cg=Cg,Lg=Lg,Ug=Ug,fp=fp,
            method=method,
        )
        _ = [a.block_until_ready() for a in (sgs,cfg,cgx)]
        toc = perf_counter()
        if verbose: print(f'\n{toc-tic:0.4e}s for tide calculation\n')

        # coeffs and frequencies all stored as jnp.complex128
        Nw = sgs.size
        new_tide = waves.add_waves(self.tide,
            cf =cfg + 0.j,
            cfx=cgx + 0.j,
            sg =sgs + 0.j,
            mm =jnp.array([mm]*Nw),
            lmn=jnp.array([lmin]*Nw),
            lmx=jnp.array([lmax]*Nw),
            par=jnp.array([par]*Nw),
            nrm=jnp.array([0]*Nw),
        )
        return self.replace_leaf(tide=new_tide)

    def remove_tide(self,idx):
        return self.replace_leaf(tide=waves.remove_wave(self.tide,idx))

    def sort_tides(self):
        return self.replace_leaf(tide=waves.sort_waves(self.tide))

    def tidal_displacement(self,idx):
        return jax.jit(waves.displacement)(idx,
            wave=self.tide,
            zm=self.zmi,
            imap=self.mapi,
        )

    def tidal_scalar_field(self,idx,var):
        assert var in ['DD','ph'],'scalar options: var="DD","ph"'
        return jax.jit(waves.scalar_field)(idx,
            wave=self.tide,
            zm=self.zmi,
            sid=jnp.int64({'DD':3,'ph':4}[var]),
        )

    def find_modes(self,
        mm: int,lmin: int,lmax: int,par: int,
        rframe_interval: Union[tuple,None]=None,
        iframe_interval: Union[tuple,None]=None,
        Om: Union[float,None]=None,
        gm: Union[float,None]=None,
        mus: Union[float,jax.Array,None]=None,
        mub: Union[float,jax.Array,None]=None,
        foblate: bool=False,
        verbose: bool=True,
        ftol: Union[float,None]=None,
        **kwargs,
    ):
        rigid = jnp.all(self.eqm.dOz==0) and jnp.all(self.eqm.dOt==0)
        if rigid:
            # for rigid rotators, frequencies are computed in the rotating frame
            if iframe_interval is None:
                assert rframe_interval is not None, \
                    'rframe_interval or iframe_interval required'
                itrvl = tuple(float(f) for f in rframe_interval)
            else:
                if Om is not None and bool(jnp.all(self.eqm.Om==0)):
                    Om_frame = float(Om)
                else:
                    Om_frame = float(self.eqm.Om[0,0,0])
                itrvl = tuple(float(sg) - mm*Om_frame for sg in iframe_interval)
            frame = 'rotating'
        else:
            # for differential rotators, inertial frame is the only option
            if iframe_interval is None:
                raise ValueError('iframe_interval required for differential rotators')
            itrvl = tuple(float(f) for f in iframe_interval)
            frame = 'inertial'

        assert len(itrvl)==2,'expected length 2 tuple for frequency interval'

        if verbose:
            msg = 'identifying ' + frame \
                 + f' frame frequencies between {itrvl[0]:.4f} and {itrvl[1]:4f}'
            print(msg)

        imap,lmin,lmax,Om,stol,mus,mub = self.default_wave_par(
            foblate,mm,lmin,lmax,par,Om,None,mus,mub,verbose,
        )

        lmm,jj,jt = wave_lbasis(self.Nm,mm,lmin,lmax,par)

        if ftol is None: ftol = (itrvl[1] - itrvl[0])/100

        return mode_map(interval=itrvl,zm=self.zmi,xm=self.zmx,
            imap=imap,xmap=self.mapx,eqm=self.eqm,lm=lmm,jj=jj,jt=jt,
            Om=Om,gm=gm,mus=mus,mub=mub,ftol=ftol,**kwargs,
        )

    def compute_modes(self,
        sg_srch: Union[float,jax.Array],
        mm: int,
        lmin: int,
        lmax: int,
        par: int,
        Om: Union[float,None]=None,
        gm: Union[float,None]=None,
        mus: Union[float,jax.Array,None]=None,
        mub: Union[float,jax.Array,None]=None,
        mvec_method: str='lu',
        iter_method: str='scipy',
        scipy_callback: bool=False,
        Nk: int=20,
        Nr: int=1,
        Nsrch: int=10,
        rtol: float=1e-4,
        wtol: float=1e-4,
        stol: float=1e-3,
        otol: float=1e-3,
        ftol: float=1e-6,
        foblate: bool=False,
        verbose: bool=True,
        **kwargs,
    ):
        if verbose: print(f'\nSearching for modes near freq={sg_srch:.4f}')

        imap,lmin,lmax,Om,stol,mus,mub = self.default_wave_par(
            foblate,mm,lmin,lmax,par,Om,stol,mus,mub,verbose,
        )

        lmm,jj,jt = wave_lbasis(self.Nm,mm,lmin,lmax,par)

        tic = perf_counter()
        if iter_method=='scipy':
            sg,cfg,cgx,res = compute_modes_scipy(
                sg_srch=sg_srch,zm=self.zmi,xm=self.zmx,
                imap=imap,xmap=self.mapx,eqm=self.eqm,
                lm=lmm,jj=jj,jt=jt,Om=Om,gm=gm,mus=mus,mub=mub,
                method=mvec_method,Nk=Nsrch-1,Nr=Nr,rtol=rtol,
            )

        elif iter_method=='jax':
            statics = ('method','scipy_callback','Nk','Nr')
            sg,cfg,cgx,res = jax.jit(compute_modes,static_argnames=statics)(
                sg_srch=sg_srch,zm=self.zmi,xm=self.zmx,
                imap=imap,xmap=self.mapx,eqm=self.eqm,
                lm=lmm,jj=jj,jt=jt,Om=Om,gm=gm,mus=mus,mub=mub,
                scipy_callback=scipy_callback,method=mvec_method,
                Nk=Nk,Nr=Nr,rtol=rtol,
            )

        else:
            raise ValueError('"iter_method" must be "scipy" or "jax"')

        _ = [a.block_until_ready() for a in (sg,cfg,cgx,res)]
        toc = perf_counter()
        if verbose: print(f'{toc-tic:0.4e}s for mode calculation')

        # resolvedness check, w/first cut based on residual from krylov
        if verbose: print('\nauditing candidate solutions')
        to_add,rer,ses,oer,fdf = jax.jit(waves.audit_wave_sols)(
            wave=self.mode,cf=cfg,sg=sg,zm=self.zmi,imap=imap,eqm=self.eqm,
            par=par*jnp.ones(sg.size,dtype=jnp.int64),lmm=lmm,jj=jj,jt=jt,
            Om=Om,gm=gm,mub=mub,mus=mus,incl_mask=(res < rtol),
            wtol=wtol,stol=stol,ftol=ftol,otol=otol,
        )

        if verbose:
            for incl,freq,resid,resr,specr,oscr,frdif in \
                    zip(to_add,sg,res,rer,ses,oer,fdf):

                if incl==True:
                    print(f'adding mode with sg={freq:.4e}\n')

                else:
                    print(f'rejecting mode with sg={freq:.4e}')
                    msg = '    (reason: '
                    if resid >=rtol:
                        msg+=f'krylov residual={resid:.4e}>={rtol:.2e})'
                    elif resr >=wtol:
                        msg+=f'residual error={resr:.4e}>={wtol:.2e})'
                    elif specr>=stol:
                        msg+=f'spectral error={specr:.4e}>=stol={stol:.2e})'
                    elif oscr>=otol:
                        msg+=f'grid-scale oscillation error={oscr:.4e}>=otol={otol:.2e})'
                    elif frdif<=ftol:
                        msg+=f'min. freq. diff ={frdif:.4e}<=ftol={ftol:.2e})'
                    elif jnp.abs(freq)<=ftol:
                        msg+=f'frequency ={freq:.4e}<=ftol={ftol:.2e})'
                    else:
                        msg+='unknown)'
                    print(msg)

        Nw = sg[to_add].size
        new_mode = waves.add_waves(self.mode,
            cf=cfg[to_add],cfx=cgx[to_add],sg=sg[to_add],
            mm =jnp.array([mm]*Nw,dtype=jnp.int64),
            lmn=jnp.array([lmin]*Nw,dtype=jnp.int64),
            lmx=jnp.array([lmax]*Nw,dtype=jnp.int64),
            par=jnp.array([par]*Nw,dtype=jnp.int64),
            nrm=jnp.array([0]*Nw,dtype=jnp.int64),
            normfun=waves.xi_norm,lm=lmm,jj=jj,jt=jt,
            zm=self.zmi,imap=self.mapi,eqm=self.eqm,
        )
        return self.replace_leaf(mode=new_mode)

    def remove_mode(self,idx):
        return self.replace_leaf(mode=waves.remove_wave(self.mode,idx))

    def sort_modes(self):
        return self.replace_leaf(mode=waves.sort_waves(self.mode))

    def mode_displacement(self,idx):
        return jax.jit(waves.displacement)(idx,
            wave=self.mode,
            zm=self.zmi,
            imap=self.mapi,
        )

    def mode_scalar_field(self,idx,var):
        assert var in ['DD','ph'],'scalar options: var="DD","ph"'
        return jax.jit(waves.scalar_field)(idx,
            wave=self.mode,
            zm=self.zmi,
            sid=jnp.int64({'DD':3,'ph':4}[var]),
        )

    def variational_freq(self,idx):
        assert jnp.all(self.eqm.dOz==0) and jnp.all(self.eqm.dOt==0), \
               'variational_freq is currently limited to rigid rotation'
        assert jnp.all(self.eqm.pp[-1,:,-1]==0) and jnp.all(self.eqm.rho[-1,:,-1]==0), \
               'variational_freq is currently limited to surface p=rho=0'
        return jax.jit(waves.variational_freq)(
            idx,self.mode,self.zmi,self.zmx,self.mapi,self.mapx,self.eqm,
        )

    #########################################################################
    ######################################################## plotting methods
    #########################################################################

    def plot_eqm(self,plot_type='1D',**kwargs):
        splt.plot_eqm(imap=self.mapi,eqm=self.eqm,plot_type=plot_type,**kwargs)

    def plot_tide(self,idx,gridplot_type='2D',specplot_type='1D',**kwargs):
        splt.plot_wave(
            wave=self.tide,imap=self.mapi,zm=self.zmi,idx=idx,
            gridplot_type=gridplot_type,specplot_type=specplot_type,
            **kwargs
        )

    def plot_tidal_field(self,idx,var,**kwargs):
        wave_idx = jax.jit(waves.fetch_wave)(self.tide,idx)
        _ = splt.plot_wave_field(iw=wave_idx,imap=self.mapi,zm=self.zmi,
            vid={'xi_r':0,'xi_t':1,'xi_p':2,'DD':3,'ph':4}[var],**kwargs,
        )
        splt.plt.show()


    def plot_mode(self,idx,gridplot_type='2D',specplot_type='1D',**kwargs):
        splt.plot_wave(
            wave=self.mode,imap=self.mapi,zm=self.zmi,idx=idx,
            gridplot_type=gridplot_type,specplot_type=specplot_type,
            **kwargs
        )

    def plot_modal_field(self,idx,var,**kwargs):
        wave_idx = jax.jit(waves.fetch_wave)(self.mode,idx)
        _ = splt.plot_wave_field(iw=wave_idx,imap=self.mapi,zm=self.zmi,
            vid={'xi_r':0,'xi_t':1,'xi_p':2,'DD':3,'ph':4}[var],**kwargs,
        )
        splt.plt.show()


#############################################################################
########################################################## ORB user functions
#############################################################################

orb_stat = (
    'Nz','Ns','Nm','zbasis','bprx_itmax','oprx_itmax','flat_itmax',
)

def osc_rot_body(
    Ns: Union[int,None]=None,
    Nz: Union[int,None]=None,
    Nm: Union[int,None]=None,
    lm0: Union[lmesh,None]=None,
    th0: Union[np.ndarray,jax.Array,None]=None,
    mu0: Union[np.ndarray,jax.Array,None]=None,
    poly_n: Union[float,int,None]=None,
    rr0: Union[np.ndarray,jax.Array,None]=None,
    rh0: Union[np.ndarray,jax.Array,None]=None,
    pp0: Union[np.ndarray,jax.Array,None]=None,
    G10: Union[np.ndarray,jax.Array,None,aaaProx]=None,
    gm0: Union[np.ndarray,jax.Array,None]=None,
    NN0: Union[np.ndarray,jax.Array,None]=None,
    Om0: Union[np.ndarray,jax.Array,float,int,aaaProx]=0,
    surf_n: Union[float,None]=None,
    filename: Union[str,None]=None,
    oblate: bool=True,
    device=jax.devices()[0],
    **kwargs,
) -> ORB:

    if filename is not None:
        return read_orb(ORB,filename)

    method = check_inputs(
        Ns,Nz,Nm,poly_n,lm0,th0,mu0,
        rr0,rh0,pp0,G10,gm0,NN0,Om0,
        surf_n,oblate,
    )

    if method=='polytrope':

        if isinstance(Om0,(np.ndarray,jax.Array)):
            Omj = jnp.asarray(Om0,device=device)
        else:
            Omj = Om0

        lidx = jnp.array([0]) if jnp.all(Omj==0) else None

        if isinstance(G10,(np.ndarray,jax.Array)):
            Gmj = jnp.asarray(G10,device=device)
        else:
            Gmj = G10

        orb,err = jax.jit(polytropic_orb,static_argnames=orb_stat)(
            Ns=Ns,Nz=Nz,Nm=Nm,poly_n=poly_n,Om=Omj,G10=Gmj,lidx=lidx,**kwargs,
        )

    else:
        if method=='flatten':

            rrj,rhj,ppj,Gmj,gmj,Omj = [
                jnp.asarray(a,device=device) for a in [rr0,rh0,pp0,G10,gm0,Om0]
            ]
            lidx = jnp.array([0]) if jnp.all(Omj==0) else None

            orb,err = jax.jit(barotropic_orb,static_argnames=orb_stat)(
                Ns,Nz,Nm,rrj,rhj,ppj,Gmj,gmj,Omj,nsrf=surf_n,lidx=lidx,**kwargs,
            )

        elif method=='transfer':
            orb = transfer_orb_np(
                Ns,Nz,Nm,rr0,rh0,pp0,G10,gm0,Om0,lm0,th0,mu0,**kwargs,
            )
            err = [0,]

    check_orb(orb,err,**kwargs)
    return orb

def check_inputs(
    Ns,Nz,Nm,poly_n,lm0,th0,mu0,rr0,rh0,pp0,G10,gm0,NN0,Om0,surf_n,oblate,
):

    assert isinstance(Ns,(int,np.int64)),'expected integer input Ns'
    assert isinstance(Nz,(int,np.int64)),'expected integer input Nz'
    if Nm is not None:
        assert isinstance(Nm,(int,np.int64)),'expected integer input Nm'

    if rr0 is not None:
        if rh0 is None or pp0 is None or G10 is None or gm0 is None:
            raise ValueError('input rr0 requires input rh0,pp0,G10,gm0')
        if poly_n is not None:
            raise ValueError('input rr0 requires poly_n')
        if (rh0[-1]==0 or pp0[-1]==0) and np.any(Om0!=0) and surf_n is None:
            raise ValueError('surface rh0==0 or pp0==0 requires surf_n')

        Nr = rr0.shape[0]
        for arr,key in zip([rh0,pp0],['rh0','pp0']):
            assert isinstance(arr,(jax.Array,np.ndarray)), \
                'input '+key+' should be an array of shape [rr0.shape[0]]'
            assert arr.ndim==1,key+f'.ndim ({arr.ndim})!=1'
            msg = f'rr0.shape[0] ({Nr})!='+key+f'.size ({arr.size})'
            assert arr.size==Nr,msg

        for arr,key in zip([Om0,G10,gm0],['Om0','G10','gm0']):
            if isinstance(arr,(np.ndarray,jax.Array)):
                assert arr.shape[0]==Nr,key+f'.shape[0] ({arr.shape[0]})!=Nr ({Nr})'
            else:
                assert isinstance(arr,(float,int)), \
                    key+'should be a float, int, np.ndarray, for jax.Array for rr0!=None'

        if NN0 is not None:
            assert NN0.ndim==1,f'NN0.ndim ({NN0.ndim})!=1'
            assert NN0.size==Nr,f'NN0.size ({NN0.size})!=Nr ({Nr})'

        if rr0.ndim==2:
            Nt = rr0.shape[1]
            if lm0 is None:
                raise ValueError('lm0 must be specified for barotropes w/2D rr0')
            assert Nt==lm0.Nt,f'rr0.shape[1] ({Nt}) should=lm0.Nt ({lm0.Nt})'

            if isinstance(Om0,(np.ndarray,jax.Array)) and Om0.ndim==2:
                assert Om0.shape[1]==Nt,f'Om0.shape[1] ({Om0.shape[1]})!=Nt ({Nr})'

            build_method = 'transfer'

        elif rr0.ndim==1:
            assert Nm is not None,'Nm must be specified for barotropes w/1D rr0'
            if oblate==True and np.any(Om0!=0):
                build_method = 'flatten'
            else:
                build_method = 'transfer'

            if build_method=='flatten':
                dr = np.diff(rr0)
                assert np.all(dr!=0),'SPORT currently only flattens models '\
                  + 'with smooth density profiles. Pre-flattened models '\
                  + 'with discontinuities must be passed with a 2D rr0'
        else:
            raise ValueError('input rr0 must have shape [Nr] or [Nr,Nm]')

    elif poly_n is not None:
        assert Nm is not None,'Nm must be specified for polytropes'
        assert G10 is not None,'G10 must be specified for polytropes'
        assert isinstance(G10,(float,int,aaaProx)), \
                'G10 should be a float, int, or aaaProx for poly_n!=None'
        assert isinstance(Om0,(float,int,aaaProx)), \
                'Om0 should be a float, int, or aaaProx for poly_n!=None'
        build_method = 'polytrope'

    else:
        msg = 'ORBs require a poly_n value or rr0,rh0,pp0,G10,gm0 arrays'
        raise ValueError(msg)

    return build_method

def check_orb(orb,err,**kwargs):

    ggr = orb.eqm.ggz / orb.mapi.rrz
    if jnp.any(ggr[:,:,1:] > 0):
        raise ValueError('break-up rotation exceeded (g_eff > 0)')

    for key in orb.eqm.__dict__.keys():
        if isinstance(orb.eqm.__dict__[key],(jnp.ndarray,jax.Array)):
            if jnp.any(jnp.isnan(orb.eqm.__dict__[key])):
                raise ValueError('nan ' + key + ' detected in output ORB')

            if jnp.any(jnp.isinf(orb.eqm.__dict__[key])):
                raise ValueError('inf ' + key + ' detected in output ORB')

    for key,var in zip(
            ['rho','cA2','pp'],['density','sound speed','pressure']
        ):
        if jnp.any(orb.eqm.__dict__[key]<0):
            print('WARNING: negative ' + var + ' detected in output ORB')

    flattol = 1e-13 if 'flattol' not in kwargs else kwargs['flattol']
    flitmax = 500 if 'flat_itmax' not in kwargs else kwargs['flat_itmax']
    if err[-1]>flattol:
        msg = f'flattening did not converge after {flitmax} iterations.'
        raise ValueError(msg + ' try increasing flat_itmax')

    if jnp.amax(jnp.abs(orb.mapi.rrt))>1.:
        raise ValueError('bad surface radius derivatives detected')
    
    if orb.bprx is not None:
        if jnp.any(orb.bprx.wj[:,-1]!=0):
            raise ValueError(
                'baroprox weights did not converge (increase bprx_itmax ' \
               +'or decrease bprx_rtol)',
            )

    if orb.oprx is not None:
        if jnp.any(orb.oprx.wj[:,-1]!=0):
            raise ValueError(
                'omprox weights did not converge (increase oprx_itmax ' \
               +'or decrease oprx_rtol)',
            )

#############################################################################
############################################################## ORB generators
#############################################################################

# @jit(static_argnames=('Ns','Nm',*baro_stat))
def polytropic_orb(
    Ns: int,Nz: int,Nm: int,
    poly_n: Union[float,int],
    Om: Union[float,aaaProx]=0,
    G10: Union[float,aaaProx]=5./3,
    lidx: Union[None,jax.Array]=None,
    bprx_itmax: int=20,
    oprx_itmax: int=10,
    zbasis='cardinal',
    **kwargs,
) -> ORB:

    rm1,pp0,rh0,*_ = poly1d(n=poly_n,Ns=Ns,Nz=Nz)
    pp0 = jnp.pad(pp0,((0,2),(0,0)))
    rh0 = jnp.pad(rh0,((0,2),(0,0)))

    ifcs = jnp.r_[jnp.linspace(0,1.,Ns+1),jnp.linspace(1.,2.,3)[1:]]
    rm = build_chebyshev_zmesh(Nz=Nz,interfaces=ifcs)

    if isinstance(G10,aaaProx):
        Gam = G10.eval(rm.zz)
    else:
        Gam = jnp.ones_like(pp0) * G10
    gm0 = jnp.ones_like(pp0) * (1. + 1./poly_n)
    bprx= baroprox(rm,rh0,pp0,Gam,gm0,Ns,itmax=bprx_itmax)

    if isinstance(Om,aaaProx):
        Om0 = Om.eval(rm.zz)
    else:
        Om0 = Om * jnp.ones_like(pp0)
    oprx = omprox(rm=rm,Om1d=Om0,itmax=oprx_itmax)

    lm0 = build_lmesh(Nm=Nm,mm=0,mg=0)
    if lidx is None: lidx=jnp.arange(0,Nm,2)

    zmi, zmx, lm0, mapi, mapx, eqm, bprx, oprx, err,Hc,GG,MM = baroflatten(
        Ns=Ns,Nz=Nz,rm=rm,lm=lm0,bp=bprx,op=oprx,nsrf=poly_n,
        lidx=lidx,intr=jnp.arange(Ns),
        zbasis=zbasis,**kwargs,
    )
    tide = waves.init_waveSol(zmi,lm0,zmx)
    mode = waves.init_waveSol(zmi,lm0,zmx)
    return ORB(
        zmi,zmx,lm0,mapi,mapx,eqm,bprx,oprx,tide,mode,poly_n,
        Ns,Nz,Nm,zbasis,
    ),err

def barotropic_orb(
    Ns: int,Nz: int,Nm: int,
    rr0: jax.Array,
    rh0: jax.Array,
    pp0: jax.Array,
    G10: jax.Array,
    gm0: jax.Array,
    Om0: Union[jax.Array,float,int]=0,
    interfaces: Union[jax.Array,None]=None,
    lidx: Union[jax.Array,None]=None,
    zbasis: str='cardinal',
    bprx_itmax: int=10,
    bprx_rtol: float=1e-10,
    oprx_itmax: int=10,
    oprx_rtol: float=1e-10,
    **kwargs,
) -> ORB:

    if interfaces is None:
        interfaces = jnp.r_[
            jnp.linspace(0,1.,Ns+1),jnp.linspace(1.,2.,3)[1:],
        ]
    rm = build_chebyshev_zmesh(Nz=Nz,interfaces=interfaces)

    rh0,pp0,G10,gm0 = [
        finterp(rr0,arr,rm.zz,**kwargs) for arr in [rh0,pp0,G10,gm0]
    ]
    rh0,pp0 = [arr.at[Ns:].set(0) for arr in [rh0,pp0]]

    Om0 = Om0 * jnp.ones_like(rr0)
    Om0 = finterp(rr0,Om0,rm.zz,**kwargs)
    Om0 = jax.lax.select(
        abs(Om0-Om0[0,0])<1e-13,Om0[0,0] * jnp.ones_like(rm.zz),Om0,
    )

    bprx = baroprox(rm,rh0,pp0,G10,gm0,Ns,rtol=bprx_rtol,itmax=bprx_itmax)
    oprx = omprox(rm,Om0,rtol=oprx_rtol,itmax=oprx_itmax)

    lm0 = build_lmesh(Nm=Nm,mm=0,mg=0)
    if lidx is None: lidx = jnp.arange(0,Nm,2)

    zmi, zmx, lm0, mapi, mapx, eqm, bprx, oprx, err, *_ = baroflatten(
        Ns=Ns,Nz=Nz,rm=rm,lm=lm0,bp=bprx,op=oprx,
        Om_dyn=True,lidx=lidx,intr=jnp.arange(Ns),
        zbasis=zbasis,**kwargs,
    )
    tide = waves.init_waveSol(zmi,lm0,zmx)
    mode = waves.init_waveSol(zmi,lm0,zmx)
    return ORB(
        zmi,zmx,lm0,mapi,mapx,eqm,bprx,oprx,tide,mode,None,
        Ns,Nz,Nm,zbasis,
    ), err

def transfer_orb_np(
    Ns: int, Nz: int, Nm: int,
    rr0: Union[np.ndarray,jax.Array],
    rh0: np.ndarray,
    pp0: np.ndarray,
    G10: np.ndarray,
    gm0: np.ndarray,
    Om0: np.ndarray,
    lm0: Union[lmesh,None]=None,
    th0: Union[np.ndarray,None]=None,
    mu0: Union[np.ndarray,None]=None,
    srf_idx: Union[np.ndarray,None]=None,
    interpolator: Callable=pchip_interpolate,
    zbasis: str='cardinal',
    **kwargs,
):
    zmi,zmx,lm0,mapi,mapx,eqm,oprx = barotransfer_np(
        Ns,Nz,Nm,rr0,rh0,pp0,G10,gm0,Om0,lm0,th0,mu0,srf_idx,
        interpolator,zbasis,**kwargs,
    )
    return ORB(
        zmi,zmx,lm0,mapi,mapx,eqm,None,oprx,
        tide=waves.init_waveSol(zmi,lm0,zmx),
        mode=waves.init_waveSol(zmi,lm0,zmx),
        poly_n=None,Ns=Ns,Nz=Nz,Nm=Nm,zbasis=zbasis,
    )

def transfer_orb(
    Ns: int,Nz: int,Nm: int,
    lm0: lmesh,
    rr0: Union[jax.Array,np.ndarray],
    rh0: Union[jax.Array,np.ndarray],
    pp0: Union[jax.Array,np.ndarray],
    G10: Union[jax.Array,np.ndarray],
    gm0: Union[jax.Array,np.ndarray],
    Om0: Union[jax.Array,np.ndarray,float],
    NN0: Union[jax.Array,None]=None,
    zbasis='cardinal',
    **kwargs,
):
    if lm0 is None: lm0 = build_lmesh(Nm=Nm,mm=0,mg=0)
    zmi,zmx,lm0,mapi,mapx,eqm,oprx = barotransfer(
        Ns,Nz,lm0,rr0,Om0,rh0,pp0,G10,gm0,NN0,zbasis=zbasis,**kwargs,
    )
    return ORB(
        zmi,zmx,lm0,mapi,mapx,eqm,None,oprx,
        tide=waves.init_waveSol(zmi,lm0,zmx),
        mode=waves.init_waveSol(zmi,lm0,zmx),
        poly_n=None,Ns=Ns,Nz=Nz,Nm=Nm,zbasis=zbasis,
    )

