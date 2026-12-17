import sport
import numpy as np
import matplotlib.pyplot as plt
from sport.interpolation import aaaterp_np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import ConnectionPatch
from matplotlib import colormaps as cm
from sport.plotting import context
plt.rcParams.update(context)

try:
    import pygyre as pg
    cpr = True
except:
    print('skipping comparison with GYRE calculations because pygyre ' \
         +'installation not found')
    cpr = False

Ns,Nz,Nm = 10,16,30
fob = False
arrs = ['rr','rho','pp','gm','Gm1','gg']
rr,rh,pp,gm,G1,gg = [np.load('./n3_15_' + s + '.npy') for s in arrs]

# aaaterp_np gives highly accurate functional approximation, but it can take
# forever for non-1D models
orb = sport.osc_rot_body(Ns,Nz,Nm,
    rr0=rr,rh0=rh,pp0=pp,G10=G1,gm0=gm,Om0=np.zeros_like(rr),
    interpolator=lambda x0,f0,xn: aaaterp_np(x0,f0,xn,rtol=1e-10,itmax=1000),
)

# # a straightforward grid-search works here:
# for sg in np.logspace(0,1.,3):
#     orb = orb.compute_modes(sg_srch=sg,mm=2,lmin=2,par=1,lmax=2,foblate=fob)

# Alternatively, AAA approximations to the poles of "random scalarized
# resolvents" (Bruno+2026) can be used to identify promising target frequencies:
srch = orb.find_modes(2,2,2,1,rframe_interval=(0.5,10.))

# since these frequencies are already close, mode calculations using a smaller
# number of Krylov iterations (Nk,Nr=10,0 vs 20,2) in native JAX are sufficient
for sg in srch.real: # N.B.: complex srch freq -> more expensive calculations
    orb = orb.compute_modes(
        sg_srch=sg,mm=2,lmin=2,lmax=2,par=1,iter_method='jax',Nk=10,Nr=0,
    )


# transfer coefficients and mode frequencies to numpy arrays (stored in
# orb.mode pytree as jax arrays with pinned host memory -> slicing normally
# does not work before transfer)
cf = np.array(orb.mode.cf)
sg = np.array(orb.mode.sg)

#orb.plot_mode(0,specplot_type='1D')

if cpr:
    # Read GYRE summary file
    s = pg.read_output('./gyre_output/summary.h5')

    # Get SPORT modes that match GYRE modes
    sportfreq = np.zeros_like(s['freq'])
    sportidx = np.zeros_like(s['freq'], dtype='int')
    for i in range(len(s)):
        idx = np.argmin(np.abs(sg - s['freq'][i]))
        sportfreq[i] = sg[idx]
        sportidx[i] = idx
    s['sport_freq'] = sportfreq
    s['sport_idx'] = sportidx
    s['pdiff'] = (s['sport_freq'] - s['freq'])/s['sport_freq']

    # Choose GYRE modes to compare
    plotn = [-2,-1,0,4,5]

    # Create figure
    fig = plt.figure(layout="constrained", figsize=(3*len(plotn),4))
    gs = GridSpec(3, len(plotn), figure=fig)

    # Compare freq of multiple modes in top plot
    ax0 = fig.add_subplot(gs[0, :])
    ax0.axhline(0, color='k')
    for i in range(len(sg)):
        ax0.axvline(float(sg[i].real), color='C0')
    ax0.plot(s['sport_freq'], s['pdiff'], 'ko')

    # Formatting for top plot
    ax0.set_xlabel(r'$\sigma$')
    ax0.set_ylabel(r'$(\sigma - \sigma_\mathrm{GYRE})/\sigma$')
    ax0.set_xlim(0,10)
    ax0.set_yscale('symlog', linthresh=1e-4)
    ax0.set_ylim(-1e-2,1e-2)
    ax0.xaxis.tick_top()
    ax0.xaxis.set_label_position('top')

    # Compare individual modes in subplots
    for iplot, n in enumerate(plotn):

        # Connect subplot to top plot
        ax = fig.add_subplot(gs[1:, iplot])
        sidx = np.where(s['n_pg']==n)[0][0]
        cp1 = ConnectionPatch(xyA=(0.5, 1), coordsA=ax.transAxes, # top middle of ax bounding box
                      xyB=(s['sport_freq'][sidx], s['pdiff'][sidx]), coordsB=ax0.transData, # point on top plot
                      color='k', linestyle="-", linewidth=1, arrowstyle='<-')
        fig.add_artist(cp1)

        # Plot SPORT eigenfunctions
        r = orb.mapi.rr[:,orb.Nm,:].flatten()
        Gm1 = orb.eqm.Gm1[:,orb.Nm,:].flatten()
        pp = orb.eqm.pp[:,orb.Nm,:].flatten()
        coeffs = [cf[s['sport_idx'][sidx],:,0,0,:].flatten(),
                  cf[s['sport_idx'][sidx],:,0,1,:].flatten(),
                  cf[s['sport_idx'][sidx],:,0,4,:].flatten()]
        #    cf[s['sport_idx'][sidx],3,:,0,:].flatten() * Gm1 * pp]
        labels = [r'$a_\ell$', r'$b_\ell$', r'$\Phi_\ell$']
        lines = []
        for icolor, coeff in enumerate(coeffs):
            line, = ax.plot(r, coeff/np.max(np.abs(coeff)) * np.sign(coeff[-1]), color=cm['Dark2'].colors[icolor], ls='-', lw=2)
            lines.append(line)

        # Plot GYRE eigenfunctions
        gdata = pg.read_output('./gyre_output/detail.l'+str(s['l'][sidx])+'.n'+f"{n:+}"+'.h5')
        for icolor, col in enumerate(['xi_r', 'xi_h', 'eul_Phi']): #, 'lag_P']):
            ax.plot(gdata['x'], gdata[col]/np.max(np.abs(gdata[col])) * np.sign(gdata[col][-1]), color=cm['Pastel2'].colors[icolor], ls=':', lw=2)

        # Formatting
        ax.set_xlabel(r'$r/R_{eq}$')
        ax.set_xlim(0,1)
        if iplot==0:
            ax.set_ylabel(r'Norm. coeff.')

            # First legend: different colors for different coefficients
            legend1 = ax.legend(handles=lines, labels=labels, loc='lower right')
            ax.add_artist(legend1)

            # Second legend: different shades for SPORT vs. GYRE
            line1, = ax.plot(-1, 0, label='SPORT', color=cm['Dark2'].colors[0], ls='-', lw=2)
            line2, = ax.plot(-1, 0, label='GYRE', color=cm['Pastel2'].colors[0], ls=':', lw=2)
            ax.legend(handles=[line1,line2], loc='upper right')

    fig.subplots_adjust(hspace=0.5)
    plt.savefig('sport_gyre_discont_comparison.pdf', bbox_inches='tight')
    # plt.show()
