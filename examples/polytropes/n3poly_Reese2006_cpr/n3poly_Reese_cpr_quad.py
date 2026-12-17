import os
import numpy as np
import sport
import warnings
import jax.numpy as jnp

Ns,Nz,Nm = 20,16,100

Oms = np.genfromtxt('Omega.txt')
eps = np.genfromtxt('eps.txt')
l2o = np.genfromtxt('quadrupole.txt')
l2n,l2l,l2m,l2o = l2o[:,0],l2o[:,1],l2o[:,2],l2o[:,3:]

# units of sqrt[GM/R_pol^3] -> units of sqrt[GM/r_eq^3]
RpRe= 1. - eps
l2o = l2o * np.sqrt(1./RpRe**3)

# translate convention to exp[i(m*phi-om*t)], with m>=0, om<0 or om>0
l2o = np.where(l2m!=0,-np.sign(l2m),1.)[:,None] * l2o
l2m = abs(l2m).astype(np.int64)

if __name__=="__main__":

    wd = f'Ns{Ns}Nz{Nz}Nm{Nm}_quadrupole_modes/'
    os.makedirs(wd,exist_ok=True)

    oms = np.zeros_like(l2o)
    omv = np.zeros_like(l2o)
    idx = np.zeros(l2o.shape,dtype=np.int64)
    Nl = 0
    for i,Om in enumerate(Oms):
        Nl+=1
        print('\n#########################################################')
        print(f'############################################### Om={Om:.4f}')
        print('#########################################################')

        try:
            filename = wd + [f for f in os.listdir(wd) if f.endswith('.hdf5') \
                    and abs(float(f.split('_Om')[1].split('_rigid')[0])-Om)<1e-3][0]
            orb = sport.osc_rot_body(filename=filename)
        except:
            orb = sport.osc_rot_body(Ns=Ns,Nz=Nz,Nm=Nm,poly_n=3.,G10=5./3,Om0=Om)

            for j,mm in enumerate(l2m):
                Nw = orb.mode.sg.size

                srch = l2o[j,i]
                lmin = 0 if mm==0 else 2
                orb = orb.compute_modes(sg_srch=srch,mm=mm,lmin=lmin,
                    lmax=lmin+2*Nl + 2 if mm==0 else lmin+2*Nl,
                    par =-1 if (lmin - mm)%2 else 1,
                    ftol=0 if Om==0 else 1e-6,
                )

        for j,mm in enumerate(l2m):
            srch= l2o[j,i]
            sgs = np.array(orb.mode.sg)
            mcs = np.where(np.array(orb.mode.mm)==mm)[0]
            idx[j,i] = mcs[np.argmin(abs(sgs[mcs] - srch))]
            oms[j,i] = sgs[idx[j,i]].real
            omv[j,i] = orb.variational_freq(idx[j,i]).real

            np.save(wd + 'idx.npy',idx)
            np.save(wd + 'oms.npy',oms)
            np.save(wd + 'omv.npy',omv)
            lmin = 0 if mm==0 else 2
            figname = wd + f'Om{Om:.4f}lmin{lmin}mm{mm}'
            if mm==0:
                figname+='.png'
            elif srch>0:
                figname+='prog.png'
            elif srch<0:
                figname+='retr.png'
            else:
                raise ValueError('pro/retrograde designation unrecognized')
            orb.plot_mode(idx[j,i],save=figname)
            orb.write(directory=wd)
