from test_utils import *
from sport.projection import *
from sport.lmeshes import build_lmesh
from functools import partial
from jax import jit

Nm = 100
mm = jnp.arange(4)

def even_fun(mu):
    return jnp.sin(jnp.pi*mu/2. + jnp.pi/2.)

def odd_fun(mu):
    return jnp.sin(jnp.pi*mu)

def Slm(l,m):
    return jnp.sqrt((l-m)*(l+m)/(2*l+1)/(2*l-1))

@jit(static_argnames=('Nm',))
def test_pyy(Nm,mm,mg):
    lm = build_lmesh(Nm=Nm,mm=mm,mg=mg)
    ll = jnp.arange(Nm)
    tst= pyy(jnp.ones((lm.Nt,1)),ll,ll,lm)
    return jnp.squeeze(tst) - jnp.eye(Nm)

@jit(static_argnames=('Nm',))
def test_pyt(Nm,mm,mg):
    lm = build_lmesh(Nm=Nm,mm=mm,mg=mg)

    li = jnp.arange(Nm)
    lp1= li + 1

    tst= pyt(jnp.array([lm.ss]).T,li,li,lm)

    # makes use of a recursion relation for derivatives
    ans= pyy(jnp.ones((lm.Nt,1)),li,lp1,lm) \
         * (lm.ll[li]*Slm(lm.ll[lp1],lm.mm))[None,:,None] \
        -pyy(jnp.ones((lm.Nt,1)),lp1,li,lm) \
         * (lm.ll[lp1]*Slm(lm.ll[li],lm.mm))[None,:,None]
    return jnp.squeeze(tst - ans)

@jit(static_argnames=('Nm',))
def test_pty(Nm,mm,mg):
    lm = build_lmesh(Nm=Nm,mm=mm,mg=mg)

    li = jnp.arange(Nm)
    lp1= li + 1

    tst= pty(jnp.array([even_fun(lm.mu)]).T,li,lp1,lm)
    ans= jnp.swapaxes(pyt(jnp.array([even_fun(lm.mu)]).T,lp1,li,lm),0,1)
    return jnp.squeeze(tst - ans)

@jit(static_argnames=('Nm',))
def test_pyp(Nm,mm,mg):
    lm = build_lmesh(Nm=Nm,mm=mm,mg=mg)

    li = jnp.arange(Nm)

    tst= pyp(jnp.array([even_fun(lm.mu)]).T,li,li,lm)
    ans= pyy(jnp.array([-lm.mm*even_fun(lm.mu)/lm.ss]).T,li,li,lm)
    return jnp.squeeze(tst - ans)

@jit(static_argnames=('Nm',))
def test_ppy(Nm,mm,mg):
    lm = build_lmesh(Nm=Nm,mm=mm,mg=mg)

    li = jnp.arange(Nm)

    tst= ppy(jnp.array([even_fun(lm.mu)]).T,li,li,lm)
    ans= pyy(jnp.array([lm.mm*even_fun(lm.mu)/lm.ss]).T,li,li,lm)
    return jnp.squeeze(tst - ans)

@jit(static_argnames=('Nm',))
def test_ptp(Nm,mm,mg):
    lm = build_lmesh(Nm=Nm,mm=mm,mg=mg)

    li = jnp.arange(Nm)

    tst= ptp(jnp.array([even_fun(lm.mu)]).T,li,li+1,lm)
    ans= pty(jnp.array([-lm.mm*even_fun(lm.mu)/lm.ss]).T,li,li+1,lm)
    return jnp.squeeze(tst - ans)

@jit(static_argnames=('Nm',))
def test_ppt(Nm,mm,mg):
    lm = build_lmesh(Nm=Nm,mm=mm,mg=mg)

    li = jnp.arange(Nm)

    tst= ppt(jnp.array([even_fun(lm.mu)]).T,li,li+1,lm)
    ans=-jnp.swapaxes(ptp(jnp.array([even_fun(lm.mu)]).T,li+1,li,lm),0,1)
    return jnp.squeeze(tst - ans)

@jit(static_argnames=('Nm',))
def test_ptt(Nm,mm,mg):
    lm = build_lmesh(Nm=Nm,mm=mm,mg=mg)

    li = jnp.arange(Nm)
    ll = lm.ll[li]
    lp1= lm.ll[li + 1]
    Sl = Slm(ll,lm.mm)
    Sp1= Slm(lp1,lm.mm)

    tst= ptt(jnp.array([lm.ss**2]).T,li,li,lm)

    uno= jnp.ones((lm.Nt,1))
    ans= pyy(uno,li+1,li+1,lm) * (ll**2*Sp1**2)[None,:,None] \
        -pyy(uno,li,li+2,lm) * (ll*Sp1)[None,:,None] * (lp1*Sl)[:,None,None] \
        -pyy(uno,li+2,li,lm) * (ll*Sp1)[:,None,None] * (lp1*Sl)[None,:,None] \
        +pyy(uno,li,li,lm) * (lp1**2*Sl**2)[None,:,None]
    return jnp.squeeze(tst - ans)

@jit(static_argnames=('Nm',))
def test_ppp(Nm,mm,mg):
    lm = build_lmesh(Nm=Nm,mm=mm,mg=mg)

    li = jnp.arange(Nm)

    tst= ppp(jnp.array([even_fun(lm.mu)]).T,li,li,lm)
    ans= pyy(jnp.array([lm.mm**2*even_fun(lm.mu)/lm.ss**2]).T,li,li,lm)
    return jnp.squeeze(tst - ans)

@jit(static_argnames=('Nm',))
def test_plh(Nm,mm,mg):
    lm = build_lmesh(Nm=Nm,mm=mm,mg=mg)

    li = jnp.arange(Nm)
    ll = lm.ll[li]

    tst= plh(jnp.ones((lm.Nt,1)),li,li,lm)
    ans= jnp.diag((ll*(ll+1)))
    return jnp.squeeze(tst) - ans

@jit(static_argnames=('Nm',))
def test_pxx(Nm,mm,mg):
    lm = build_lmesh(Nm=Nm,mm=mm,mg=mg)

    li = jnp.arange(Nm)
    ll = lm.ll[li]

    tst= pxx(jnp.ones((lm.Nt,1)),li,li,lm)
    ans= jnp.zeros((Nm,Nm))
    return jnp.squeeze(tst) - ans

funs = [
    test_pyy,
    test_pyt,
    test_pty,
    test_pyp,
    test_ppy,
    test_ptp,
    test_ppt,
    test_ptt,
    test_ppp,
    test_plh,
    test_pxx,
]
answ = [jnp.zeros((Nm,Nm))]*len(funs)
tols = [1e-8]*len(funs)

if __name__=="__main__":

    print('\n##########################')
    print('testing projection methods')
    print('##########################\n')

    passfail = []
    for mmval in mm:
        for mgval in range(0,mmval+1):
            print('##########################################')
            print('# testing different m-values')
            print(f'mm={mmval}, mg={mgval}')
            print('##########################################')
            for fun,ans,tol in zip(funs,answ,tols):
                passfail.append(
                    fun_testime(fun,ans,tol=tol,Nm=Nm,mm=mmval,mg=mgval),
                )

    npass = len([i for i in passfail if i==True])
    print(f'\n{npass}/{len(passfail)} tests passed\n')
