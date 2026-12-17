# Module: plotting
# Purpose: functions for plotting equilibrium, mapping, and wave profiles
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

import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from jax import jit,device_get
from jax.typing import ArrayLike
from jax.tree_util import tree_map
from copy import copy
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import LogNorm,SymLogNorm
from sport.equilibria import axiEqm
from sport.coordinates import sphMap
from sport.array_utils import meshg
from sport.lmeshes import wave_lbasis
from sport.waves import fetch_wave,_state_vec,wave_vars
from sport.equilibria import eqm_vars

context = {
    'font.size':14,
    'lines.linewidth':2,
    'xtick.major.size':6,
    'xtick.major.width':1,
    'xtick.direction':'in',
    'xtick.top':'true',
    'ytick.major.size':6,
    'ytick.major.width':1,
    'ytick.direction':'in',
    'ytick.right':'true',
}

############################################################################
# primary plotting methods:
############################################################################

def plot_wave(
    wave,imap,zm,idx,
    gridplot_type='2D',
    specplot_type='2D',
    save=None,
    cmg='plasma',
    cms=None,
    logg=9e1,
    logs=9e1,
    dpi=100,
    title_suffix='',
    saturation=0.75,
    savedpi=200,
    savefmt='png',
    **kwargs,
):
    if idx>=wave.sg.size:
        raise ValueError('requested wave index > num. waves computed')
    iw = jit(fetch_wave)(wave,idx)
    lm,jj,jt = wave_lbasis(iw.Nm,iw.mm,iw.lmn,iw.lmx,iw.par)
    ffs = jit(_state_vec)(iw,zm,imap)

    diss = (jnp.any(iw.cf.imag!=0) or iw.sg.imag!=0)
    nrow = 2
    if diss:
        if gridplot_type=='2D': nrow+=1
        if specplot_type=='2D': nrow+=1
    f,ax = plt.subplots(nrow,iw.Nv,figsize=(4*iw.Nv,4.4*nrow),dpi=dpi)

    for v,cf,ff in zip(np.arange(iw.Nv),jnp.moveaxis(iw.cf,-2,0),ffs):
        plot_wave_field(iw,imap,zm,
            vid=v,lm=lm,jj=jj,jt=jt,ffs=ffs,ax=ax[:,v],
            gridplot_type=gridplot_type,
            specplot_type=specplot_type,
            dpi=dpi,save=save,
            cmg=cmg,cms=cms,
            logg=logg,logs=logs,
            title_suffix='',
            saturation=saturation,
            adjust=False,
            **kwargs,
        )

    ttl = f'wave index={idx}: '
    ttl+= '$\\sigma/\\Omega_{{dyn}}='
    if iw.sg.imag!=0:
        ttl+= f'({iw.sg.real:.6f},{iw.sg.imag:.6e}i)$'
    else:
        ttl+= f'{iw.sg.real:.6f}$'
    plt.suptitle(ttl + title_suffix)

    if gridplot_type=='1D' and specplot_type=='1D':
        plt.subplots_adjust(
            top=0.91,left=0.04,bottom=0.07,right=0.98,hspace=0.25,wspace=0.2,
        )
    elif gridplot_type=='2D' and specplot_type=='1D':
        plt.subplots_adjust(
            left=0.04,bottom=0.06,right=0.98,wspace=0.2,
            top=0.93 if diss else 0.9,
            hspace=0.17 if diss else 0.1,
        )
    elif gridplot_type=='1D' and specplot_type=='2D':
        plt.subplots_adjust(
            left=0.04,bottom=0.06,right=0.98,wspace=0.25,hspace=0.24,
            top=0.94 if diss else 0.91,
        )
    elif gridplot_type=='2D' and specplot_type=='2D':
        plt.subplots_adjust(right=0.98,top=0.9,wspace=0.25,
            left=0.04 if diss else 0.03,
            bottom=0.04 if diss else 0.08,
            hspace=0.25 if diss else 0.1,
        )

    if save is not None:
        f.savefig(save,dpi=savedpi,format=savefmt)
        plt.close()
    else:
        plt.show()

def plot_wave_field(
    iw,imap,zm,vid,
    lm=None,jj=None,jt=None,ffs=None,
    ax=None,
    gridplot_type='2D',
    specplot_type='2D',
    save=None,
    cmg='plasma',
    cms=None,
    logg=9e1,
    logs=9e1,
    dpi=100,
    title_suffix='',
    saturation=0.75,
    adjust=True,
    **kwargs,
):
    phase = jnp.cos(iw.mm*jnp.pi)

    # latitudinal basis init:
    if lm is None or jj is None or jt is None:
        lm,jj,jt = wave_lbasis(iw.Nm,iw.mm,iw.lmn,iw.lmx,iw.par)
    Nl = jj.size

    # grid-space state vector:
    if ffs is None: ffs = jit(_state_vec)(iw,zm,imap)
    ff = ffs[vid]
    cf = iw.cf[:,:Nl,vid]

    # row determination
    nrow = 2
    diss = (jnp.any(iw.cf.imag!=0) or iw.sg.imag!=0)
    if diss:
        if gridplot_type=='2D': nrow+=1
        if specplot_type=='2D': nrow+=1

    # ax checking
    if ax is None:
        f,ax = plt.subplots(nrow,1,figsize=(4,3.3*nrow),dpi=dpi)
    else:
        assert len(ax)==nrow,f'expected len(ax)={nrow} for sg.imag={iw.sg.imag}'

    # subplot titles:
    ttl = wave_vars[vid]
    rttl= ['$Re[$'+t+'$]$' for t in ttl]
    ittl= ['$Im[$'+t+'$]$' for t in ttl]

    # colorbars?
    cb1 = (vid==0  or gridplot_type=='2D')
    cb2 = (vid==0 and specplot_type=='1D')

    if gridplot_type=='2D':
        rtt = rttl[1] if (vid!=2 or diss) else ittl[1]
        ffr = ff.real if (vid!=2 or diss) else ff.imag
        mx = jnp.amax(jnp.abs(ffr))*saturation

        ax[0] = plot_segmesh(imap.rr,imap.Mu[0,:,0],ffr,ffr*phase,
            ax=ax[0],cblab=rtt,vmin=-mx,vmax=mx,cmap=cmg,**kwargs,
        )
        if diss:
            mxi = jnp.amax(jnp.abs(ff.imag)) * saturation
            ax[1] = plot_segmesh(
                imap.rr,lm.mu,ff.imag,ff.imag*phase,ax=ax[1],
                cblab=ittl[1],vmin=-mxi,vmax=mxi,cmap=cmg,
                **kwargs,
            )

    elif gridplot_type=='1D':
        ax[0] = plot_segslice(imap.rr,lm.mu,ff.real,
            title=ttl[1],ax=ax[0],cbar=True if vid==0 else False,
            log=logg,cmap=cmg,cbloc='upper left',**kwargs,
        )
        if diss or vid==2:
            ax[0] = plot_segslice(imap.rr,lm.mu,ff.imag,
                ax=ax[0],log=logg,cbar=False,cmap=cmg,linestyle='--',**kwargs,
            )

        ax[0].set_xlabel('$r/R_{\\rm eq}$')

    else:
        err_msg = 'unrecognized "gridplot_type" (expected "2D" or "1D")'
        raise ValueError(err_msg)

    # latitudinal spectral metadata:
    ll = lm.ll[jt if vid==iw.vid+2 else jj]
    ll_tiks = ['' for j in range(Nl)]
    for j in range(0,Nl,max(int(Nl/5),1)): ll_tiks[j] = f'{ll[j]}'

    # quasi-radial spectral metadata:
    zbasis = 'card' if jnp.all((zm.d0[0]-jnp.eye(zm.Nz))==0) else 'cheby'
    spxlab = 'Chebyshev $n$' if zbasis=='cheby' else '$\\zeta$'

    if specplot_type=='2D':
        xseg = zm.zz if zbasis=='card' else zm.nn
        rloc = -2 if diss else -1
        rmax = np.array(jnp.amax(abs(cf.real)))

        ax[rloc] = plot_segmat(
            Mseg=cf.real,
            ax=ax[rloc],
            xseg=xseg,
            ytik=jnp.arange(-1,len(jj)),ytiklab=['',*ll_tiks],
            log=logs,
            cbar=True,
            cmap='RdBu_r' if cms is None else cms,
            vmin=-rmax,vmax=rmax,
            **kwargs,
        )
        ax[rloc].set(
            xlabel=spxlab,title='$Re[$'+ttl[0]+'$]$',ylim=(-0.5,jj.size-0.5),
        )
        if vid==0: ax[rloc].set_ylabel('$\\ell$')

        if diss:
            ax[-1] = plot_segmat(
                Mseg=cf.imag,
                ax=ax[-1],
                xseg=xseg,
                ytik=jnp.arange(-1,len(jj)),ytiklab=['',*ll_tiks],
                log=logs,
                cbar=True,
                cmap='RdBu_r' if cms is None else cms,
                vmin=-rmax,vmax=rmax,
                **kwargs,
            )
            ax[-1].set(
                title='$Im[$' + ttl[0] + '$]$',ylim=(-0.5,jj.size-0.5),
            )
            if vid==0: ax[-1].set_ylabel('$\\ell$')

    elif specplot_type=='1D':
        Zz = imap.Zz * jnp.ones_like(ll)[None,:,None]
        ax[-1] = plot_segslice(Zz,ll,cf.real,
            title=ttl[0],
            ax=ax[-1],
            cbar=True if vid==0 else False,
            j0=0,mstep=1,ctiklab=ll_tiks,
            cblab='$\\ell$',cbloc='upper left',
            cmap='YlGnBu_r' if cms is None else cms,
            log=logs,
            **kwargs,
        )
        if diss:
            ax[-1] = plot_segslice(
                Zz,ll,cf.imag,
                ax=ax[-1],
                j0=0,mstep=1,cbar=False,
                cmap='YlGnBu_r' if cms is None else cms,
                linestyle='--',
                **kwargs,
            )
    else:
        err_msg = 'unrecognized "specplot_type" (expected "2D" or "1D")'
        raise ValueError(err_msg)

    ax[-1].set_xlabel(spxlab)
    if adjust:
        if gridplot_type=='1D' and specplot_type=='1D':
            plt.subplots_adjust(
                top=0.94,left=0.15,bottom=0.08,right=0.98,hspace=0.3,
            )
        elif gridplot_type=='2D' and specplot_type=='1D':
            plt.subplots_adjust(left=0.15,right=0.98,hspace=0.1,
                top=0.94 if diss else 0.92,bottom=0.06 if diss else 0.08,
            )
        elif gridplot_type=='1D' and specplot_type=='2D':
            plt.subplots_adjust(left=0.175,right=0.92,hspace=0.275,
                top=0.96 if diss else 0.94,bottom=0.06 if diss else 0.08,
            )
        elif gridplot_type=='2D' and specplot_type=='2D':
            plt.subplots_adjust(left=0.2,right=0.92,
                top=0.96 if diss else 0.92,
                hspace=0.275 if diss else 0.1,
                bottom=0.04 if diss else 0.08,
            )
    return ax

def plot_eqm(
    imap: sphMap,
    eqm: axiEqm,
    plot_type: str ='2D',
    dglob: bool = True,
    save: 'str | None'=None,
    ion='on',
    **kwargs,
):

    f,axs = plt.subplots(3,4,figsize=(6.4*1.4,6*1.2),sharex=True)
    axs = axs.ravel()

    for i,var in enumerate(eqm_vars):

        ff = eqm.__dict__[var]
        title = eqm_vars[var]

        # partials wrt local coords!=partials wrt global sphericals:
        if dglob and (var in ['drh','ggz','AAz','dOz']):
            ff = ff/imap.rrz
            tsplit = title.split('\\zeta')
            title = tsplit[0] + 'r' + tsplit[1]

        elif dglob and (var in ['ggt','AAt','dOt']):
            ff = ff - imap.rrt*eqm.__dict__[var[:-1] + 'z']/imap.rrz
            title = title + '(w.r.t. $\\theta_{\\rm spherical}$)'

        elif dglob and var=='drt':
            ff = ff*eqm.rho - imap.rrt*eqm.drh/imap.rrz
            if jnp.any(eqm.rho[-1,:,-1]==0):
                ff = ff.at[-1,:,-1].set(ff[-1,:,-2])
            title = '$\\partial_\\theta\\rho_0$ (w.r.t. $\\theta_{\\rm spherical}$)'

        if plot_type=='2D':
            axs[i] = plot_segmesh(
                imap.rr,imap.Mu[0,:,0],ff,cblab=title,ax=axs[i],**kwargs,
            )

        elif plot_type=='1D':
            axs[i] = plot_segslice(
                imap.rr,imap.Mu[0,:,0],ff=ff,title=title,ax=axs[i],
                cbar=True if i==0 else False,**kwargs,
            )

    if plot_type=='2D':
        plt.subplots_adjust(
            top=0.92,left=0,bottom=0,right=1,hspace=0.25,wspace=0,
        )
    elif plot_type=='1D':
        plt.subplots_adjust(
            top=.95,left=0.075,bottom=.09,right=.99,hspace=.225,wspace=.35,
        )

        for i in range(4): axs[-i-3].set_xlabel('$\\zeta$')

    for ax in axs[-2:]:
        plt.sca(ax)
        plt.axis('off')

    if save is not None:
        f.savefig(save)
        plt.close()
    else:
        plt.show()

def plot_grid(
    imap,
    xmap=None,
    ax=None,
    eid=None,
    **kwargs,
):

    if eid is None:
        for i in jnp.arange(imap.Ns):
            ax = plot_elem_grid(imap.rr[i],imap.Mu[0,:,0],ax,**kwargs)

        if xmap is not None:
            for i in jnp.arange(xmap.Ns):
                ax = plot_elem_grid(xmap.rr[i],xmap.Mu[0,:,0],ax,**kwargs)
    else:
       ax = plot_elem_grid(imap.rr[eid],imap.Mu[0,:,0],ax,**kwargs)

    plt.subplots_adjust(top=1.,left=0,right=1,bottom=0)

    return ax

############################################################################
# sub-plotting methods:
############################################################################

def plot_segslice(
    rr: ArrayLike,
    mu: ArrayLike,
    ff: ArrayLike,
    j0: 'int | None'=None,
    mstep: 'int | None'=None,
    ctiklab=None,
    cblab='$\\theta$',
    **kwargs,
):
    kw = copy(kwargs)

    Ns,Nt,Nz = rr.shape
    if j0 is None: j0 = int(Nt/2)

    if jnp.all(jnp.abs(jnp.diff(ff,axis=1))<1e-12):
        mstep = 1
        xslice= jnp.array([rr[:,j0,:].flatten()]).T
        yslice= jnp.array([mu[j0]])
        fslice= jnp.array([ff[:,j0,:].flatten()]).T 
    else:
        if mstep is None: mstep = int(Nt/16)
        xslice= jnp.swapaxes(rr,1,2).reshape((Ns*Nz,Nt))[:,j0:][:,::mstep]
        yslice= mu[j0:][::mstep]
        fslice= jnp.swapaxes(ff,1,2).reshape((Ns*Nz,Nt))[:,j0:][:,::mstep]

    midval = jnp.arccos(mu[j0 + 4*mstep])
    if ctiklab is None:
        if mstep>=6:
            ctiklab = ['$\\pi/2$','','','',f'{midval:.2f}','','','','0']
        else:
            ctiklab = [f'{t:.2f}' for t in jnp.arccos(yslice)]
    return sliceplot(xslice,yslice,fslice,ctiklab=ctiklab,cblab=cblab,**kw)

def plot_segmat(
    Mseg: ArrayLike,
    xseg: ArrayLike,
    sat=1.,
    **kwargs,
):
    Ns,Nl,Nz = Mseg.shape
    step = max(int(Ns/4),1)
    return matplot(
        M=np.array(jnp.swapaxes(Mseg,1,2).reshape((Ns*Nz,Nl)).T),
        xtiklab=[f'{x:.2f}' for x in xseg[:,-1][::step]],
        xtik=jnp.arange(1,Ns+1)[::step]*Nz,
        **kwargs,
    )

def plot_segmesh(
    rr,mu,ff,
    fi=None,
    sat=1.,
    square=True,
    join_poles=True,
    **kwargs,
):

    if fi is None: fi = ff

    kw = copy(kwargs)
    if 'vmin' not in kw or 'vmax' not in kw:
        kw['vmin'] = jnp.amin(ff)*sat
        kw['vmax'] = jnp.amax(ff)*sat
        if kw['vmin']==kw['vmax']:
            kw['vmin'] = kw['vmin'] - 1.
            kw['vmax'] = kw['vmax'] + 1.

    for i in range(rr.shape[0]):
        kw['ax'] = plot_elemesh(
            rr[i],mu,ff[i],fi[i],square=square,join_poles=join_poles,**kw,
        )
        kw['cbar'] = False # turns off after adding to first axis

    return kw['ax']

def plot_elemesh(
    rr,mu,ff,fi,
    square=True,
    show_axes=False,
    join_poles=True,
    **kwargs,
):
    if 'ctr' in kwargs and kwargs['ctr']>0: join_poles = False

    if square==True and len(rr.shape)==1:
        x,z = meshg(rr,mu)
    elif join_poles==True:
        x,z= _cart_quadmesh(rr,mu)
    else:
        ss= jnp.sqrt(1. - mu**2)
        x = (rr*ss[:,None]).T
        z = (rr*mu[:,None]).T

    return colorplot(x,z,ff.T,fi.T,**kwargs)

def plot_elem_grid(
    rr,mu,
    ax=None,
    bdry_col='k',
    intr_col='C0',
    xscale=1,
    zstep=1,
    lstep=1,
    square=False,
    show_axes=False,
    show_pts=False,
    join_poles=False,
):

    if square==True and len(rr.shape)==1:
        x,z = meshg(rr,mu)
    elif join_poles==True:
        x,z= _cart_quadmesh(rr,mu)
    else:
        ss= jnp.sqrt(1. - mu**2)
        x = (rr*ss[:,None]).T
        z = (rr*mu[:,None]).T
    x = x * xscale

    if ax is None: f,ax = plt.subplots(figsize=(6,6))

    # interior:
    for i in range(1,rr.shape[0]-1,zstep):
        ax.plot(x[i],z[i],color=intr_col)
        if show_pts: ax.plot(x[i],z[i],'o',color=intr_col)

    for j in range(1,mu.size-1,lstep):
        ax.plot(x[:,j],z[:,j],color=intr_col)
        if show_pts: ax.plot(x[:,j],z[:,j],'o',color=intr_col)

    # boundary:
    for i in [0,-1]:
        ax.plot(x[i],z[i],color=bdry_col)
        ax.plot(x[:,i],z[:,i],color=bdry_col) 
        if show_pts: 
            ax.plot(x[i],z[i],'o',color=bdry_col)
            ax.plot(x[:,i],z[:,i],'o',color=bdry_col) 

    plt.sca(ax)
    plt.axis('equal')

    if show_axes==True:
        ax.set(
            xlabel='$x/R_{\\rm eq}$',
            ylabel='$z/R_{\\rm eq}$',
        )
    else:
        plt.axis('off')

    return ax

@jit
def _cart_quadmesh(rc,muc):

    rr = jnp.pad(
        0.25 * (rc[:-1,:-1] + rc[1:,:-1] + rc[:-1,1:]  + rc[1:,1:]),
        pad_width=((1,1),(1,1)),
    )

    mu = jnp.pad(
        0.5 * (muc[1:] + muc[:-1]),
        pad_width=((1,1)),
    ).at[0].set(-1).at[-1].set(1.)
    ss = jnp.sqrt(1. - mu**2)

    # poles:
    rr = rr.at[0].set(2 * rr[1] - rr[2])
    rr = rr.at[-1].set(2 * rr[-2] - rr[-3])

    # inner/outer edges:
    rr = rr.at[:, 0].set(jnp.maximum(2 * rr[:,1] - rr[:,2],0))
    rr = rr.at[:,-1].set(2 * rr[:,-2] - rr[:,-3])
    return (rr * ss[:,None]).T, (rr * mu[:,None]).T

############################################################################
# base calls to matplotlib
############################################################################

def matplot(
    M,
    ax=None,
    xlab='',
    ylab='',
    title='',
    ytik=None,
    ytiklab=None,
    xtik=None,
    xtiklab=None,
    log=None,
    rstep=None,
    cstep=None,
    gridcol='k',
    cbar=False,
    abval=False,
    **kwargs,
):
    '''
    wrapper for matplotlib.pyplot.imshow to illustrate a matrix M prettily

    Inputs:
        M           2D array representing a matrix
        ax          optional matplotlib axis
        xlab        x-label string (default '')
        ylab        y-label string (default '')
        title       title string (default '')
        ytik        optional list of y-ticks
        ytiklab     optional list of y-tick label strings
        xtik        optional list of x-ticks
        xtiklab     optional list of x-tick label strings
        log         optional int specifying norm for min of log-scaled plots
        rstep       optional int specifying width of horizontal grid-lines
        cstep       optional int specifying width of vertical grid-lines
        gridcol     color of vertical/horizontal grid-lines (default black)
        cbar        boolean indicating colorbar usage (default False)
        abval       boolean indicating if abs should be taken (default False)
        **kwargs    additional kwargs passed to plt.imshow and plt.colorbar
    '''
    if abval!=False:
        M = abs(M)
        if title!='': title = '|' + title + '|'

    if log is not None:
        vmx = kwargs.pop('vmax') if 'vmax' in kwargs else np.amax(M)
        vmn = kwargs.pop('vmin') if 'vmin' in kwargs else np.amin(M)
        if abval or (vmn>0 and vmx>0):
            kwargs['norm'] = LogNorm(vmin=vmx/log,vmax=vmx)
        else:
            if vmx==0: vmx = 1e-10
            if vmn==0: vmn =-1e-10
            kwargs['norm'] = SymLogNorm(
                vmin=vmn,vmax=vmx,linthresh=max(abs(vmx),abs(vmn))/log,
            )

    if ax is None: f,ax = plt.subplots(figsize=(6,6))

    im = ax.imshow(M,aspect='auto',**kwargs)

    if cbar!=False: plt.colorbar(im,ax=ax,**kwargs)

    if rstep is not None:
        for r in range(1,M.shape[0]//rstep):
            ax.plot(
                [0,M.shape[1]],
                [r*rstep-.5,r*rstep-.5],
                color=gridcol,
            )

    if cstep is not None:
        for c in range(1,M.shape[1]//cstep):
            ax.plot(
                [c*cstep,c*cstep],
                [-.5,M.shape[0]-.5],
                color=gridcol,
            )

    if ytik is not None:    ax.set_yticks(ytik)
    if xtik is not None:    ax.set_xticks(xtik)
    if ytiklab is not None: ax.set_yticklabels(ytiklab)
    if xtiklab is not None: ax.set_xticklabels(xtiklab)

    ax.set(
        xlim=[0,M.shape[1]-1],
        ylim=[-0.5,M.shape[0]-0.5],
        xlabel=xlab,
        ylabel=ylab,
        title=title,
    )
    return ax

def colorplot(
    xx,yy,ff,
    fi=None,
    ctr=0,
    scatter=False,
    ax=None,
    cbar=True,
    cax=None,
    cblab='',
    cbloc='top',
    cbori='horizontal',
    shading='flat',
    log=False,
    abval=False,
    **kwargs,
):
    '''
    wrapper for plt.pcolormesh, plt.scatter, or plt.contourf to illustrates
    a scalar field ff(xx,zz)

    Inputs:
        xx,zz   rectangular coordinate meshes (shape [Nx,Nz] or [Nx+1,Nz+1])
        ff      field for colormap (shape [Nx,Nz])
        fi      optional field values at inverted x->-x (default None->ff)
        ctr     optional contours to pass to contourf
        scatter bool indicating usage of plt.scatter rather than pcolormesh
        ax      optional matplotlib Axes
        cbar    bool indicating colorbar usage (default True)
        cax     optional colorbar axis
        cblab   colorbar label (default '')
        cbloc   colorbar location (default 'top')
        cbori   colorbar orientation (default 'horizontal')
        shading shading option used in 
        log     optional int for log-scaling (ignored if scatter=True)
        abval   bool specifying absolute value of ff and fi
    '''
    if fi is None: fi = ff

    if abval:
        ff,fi = abs(ff),abs(fi)
        if cblab!='': cblab = '|' + cblab + '|'

    if ax is None: f,ax = plt.subplots(figsize=(6,6))

    if scatter!=False:
        plotfun = lambda x,y,f,**kw: plt.scatter(x,y,c=f,**kw)
    else:
        if ctr!=0 and log==False:
            plotfun = plt.contourf
            kwargs['levels'] = ctr
        else:
            plotfun = plt.pcolormesh
            kwargs['shading']= shading

        if log:
            kwargs = copy(kwargs)
            vmx = kwargs.pop('vmax') if 'vmax' in kwargs else jnp.amax(ff)
            vmn = kwargs.pop('vmin') if 'vmin' in kwargs else jnp.amin(ff)
            if abval or (vmn>0 and vmx>0):
                kwargs['norm'] = LogNorm(vmin=vmx/log,vmax=vmx)
            else:
                kwargs['norm'] = SymLogNorm(
                    vmin=vmn,vmax=vmx,linthresh=max(abs(vmx),abs(vmn))/log,
                )

    plt.sca(ax)
    ims = [plotfun(xx,yy,ff,**kwargs),plotfun(-xx,yy,fi,**kwargs)]

    if scatter==False:
        for image in ims: image.set_edgecolor('face')

    ax.set_aspect('equal')
    mxx = jnp.amax(xx)
    ax.set(xlim=[-1.1*mxx,1.1*mxx],ylim=[-1.1*mxx,1.1*mxx])
    plt.axis('off')

    if cbar==True:
        if cax is None:
            div = make_axes_locatable(ax)
            cax = div.append_axes("top", size="4%",pad="2%")
            assert cbloc=='top' or cbloc=='bottom', \
                "cax must be provided if cbloc!='top' or 'bottom'"

        cbr = plt.colorbar(
            ims[0],cax=cax,
            orientation=cbori,
            label=cblab,
            location=cbloc,
        )
        cax.xaxis.set_ticks_position("top")
        cax.xaxis.set_label_position("top")

    plt.subplots_adjust(top=.9,bottom=0.01,left=0,right=1.)

    return ax

def sliceplot(
    xx,yy,ff,
    fi=None,
    ax=None,
    cmap='inferno',
    cbar=True,
    cblab=None,
    cbloc='upper right',
    ctiklab=None,
    xlab=None,
    ylab=None, 
    title=None,
    log=False,
    abval=False,
    linestyle='-',
    **kwargs,
):
    '''
    wrapper for plt.plot to illustrate slices of a field ff(xx,yy) at varying
    varying values of yy

    Inputs:
        xx:      2D coordinate mesh (shape [Nx,Ny])
        yy:      1D coordinate mesh (shape [Ny])
        ff:      2D array of field values to be plotted (shape [Nx,Ny])
        fi:      2D array of field values to be plotted w/dashed lines
        ax:      axis for plotting
        cmap:    colormap to use for different mu-values:
        cbar:    include inset colorbar? (boolean)
        cblab:   set x-label for color-bars?
        cbloc:   location for inset colorbar
        ctiklab: tick-labels for colorbar
        xlab:    label for x-axis
        ylab:    label for y-axis
        title:   suptitle for axis
        log:     plot on log-scale?
        abval:   plot absolute value?
    '''
    if abval!=False:
        ff = abs(ff)
        if fi is not None: fi = abs(fi)
        if title is not None: title = '|' + title + '|'

    with plt.rc_context(context):

        if ax is None: f,ax = plt.subplots(figsize=(6.4,6))

        cols = plt.get_cmap(cmap)(np.linspace(0,0.95,len(yy)))

        for j,y in enumerate(yy):

            lab = '__nolegend__' if cblab is None else cblab + f'$={y}$'

            ax.plot(xx[:,j],ff[:,j],ls=linestyle,color=cols[j],label=lab)
            if fi is not None: ax.plot(xx[:,j],fi[:,j],'--',color=cols[j])

        if cbar==True:
            if len(yy)<=3:
                ax.legend(fontsize=12)
            else:
                cax = inset_axes(ax,width="70%", height="1.75%", loc=cbloc)
                cbr = ColorbarBase(cax,
                    cmap=plt.get_cmap(cmap),
                    values=yy,ticks=yy,
                    orientation='horizontal',
                )
                if ctiklab is None: ctiklab = [f'{y:.2f}' for y in yy]
                cbr.ax.set_xticklabels(ctiklab,fontsize=12)
                if cblab is not None: cbr.ax.set_xlabel(cblab,fontsize=14)

        if log:
            if abval!=False:
                ax.set_yscale('log')
            else:
                ax.set_yscale('symlog',linthresh=np.array(np.amax(abs(ff)+1e-16))/log)

        if xlab is not None:  ax.set_xlabel(xlab)
        if ylab is not None:  ax.set_ylabel(ylab)
        if title is not None: ax.set_title(title)

    return ax
