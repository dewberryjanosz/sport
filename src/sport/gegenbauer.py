# Module: gegenbauer
# Purpose: compute gegenbauer polynomials and associated quadrature nodes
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
from jax import vmap
from jax.lax import select,fori_loop,scan
from jax.scipy.special import gammaln,gamma
from jax.scipy.linalg import eigh

def _cna_single(x,n,a):
    '''
    Computes the un-normalized Gegenbauer polynomial C_n^a(x), evaluated at
    vectorial -1<=x<=1, using the three-term relation

        C_0^a(x) = 1, C_1^a(x) = 2*m*x,
        C_{n+1}^a(x) = [2*(n+a)*x*C_n^a(x) - (n+2*a-1)*C_{n-1}^a(x)]/(n+1)

    This recursion relation is unstable for large a, but should work well
    for a<~50 (see, e.g., pp. 503 in Boyd 2001).
    '''
    def body(nval,Cval):
        Cn,Cnp1 = Cval
        Cnp2 = (2*(nval + a + 1)*x*Cnp1 - (nval + 2*a)*Cn)/(nval + 2)
        return (Cnp1,Cnp2)

    init = (jnp.ones_like(x),2*a*x)
    return select(n<0,jnp.zeros_like(x),
        select(n==0,init[0],
            select(n==1,init[1],
               fori_loop(0,n,body,init)[0],
            ),
        ),
    )

def _dcna_single(x,n,a):
    return 2*a*_cna_single(x,n-1,a+1)

def _newton_body(i,xin):
    xx,nn,aa = xin
    f = _cna_single(xx,nn,aa)
    dfdx = _dcna_single(xx,nn,aa)
    return (select(dfdx==0,xx,xx - f/dfdx),nn,aa)

# @jax.jit(static_argnames=('n','n_iter'))
def gegen_roots(n,a,n_iter=2):
    '''
    Computes the n roots of the Gegenbauer polynomial C_{n+1}^a(x),
    using same approach adopted for scipy's _gen_roots_and_weights.
    Roots are found as eigenvalues of the tridiagonal matrix 

        [a_0 b_1 0   ...     0]
        [b_1 a_1 b_2         .]
        [0   b_2 a_3 .       .]
        [.         . . .     .]
        [.           . . .   0]
        [.             . . b_n]
        [0   ...     0 b_n a_n]

    where a_n,b_n are coefficients in the (transformed) recurrence relation 

        p_{n+1}(x) = (x - a_n)*p_n(x) - b_n*p_{n-1}(x)

    and p_n are distinct from the C_{n+1}^a [1].

    Applies additional newton iteration to refine, and rescales to remove
    weight function associated with Gegenbauers. Quadrature accuracy
    decreases dramatically with increasing a (SPORT effectively only uses
    a=1/2 for quadratures)

    [1] Golub, Gene H, and John H Welsch. 1969. Calculation of Gauss
    Quadrature Rules. Mathematics of Computation, 23, 221-230

    ###########################################################################

    This function largely follows the approach taken in the subroutine
    _gen_roots_and_weights in scipy.special._orthogonal. For this reason, we
    include the copyright notice and disclaimer provided in scipy below:

    Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
    All rights reserved.

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions
    are met:

    1. Redistributions of source code must retain the above copyright
       notice, this list of conditions and the following disclaimer.

    2. Redistributions in binary form must reproduce the above
       copyright notice, this list of conditions and the following
       disclaimer in the documentation and/or other materials provided
       with the distribution.

    3. Neither the name of the copyright holder nor the names of its
       contributors may be used to endorse or promote products derived
       from this software without specific prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
    "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
    LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
    A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
    OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
    SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
    LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
    DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
    THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
    (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
    OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
    '''

    # first approx to roots:
    kv = jnp.arange(n,dtype='d')
    bv = jnp.sqrt(kv*(kv + 2*a - 1)/4./(kv + a)/(kv + a - 1))[1:]

    # eigh appears to be faster than eigh_tridiagonal for N~<1000
    A = jnp.diag(bv,k=-1) + jnp.diag(bv,k=1)
    x = eigh(A,b=None,eigvals_only=True)

    # refine with Newton iterations (only need n_iter=1-2)
    x,_,_ = fori_loop(0,n_iter,_newton_body,(x,n,a))

    # compute weights:
    fm = _cna_single(x,n-1,a)
    df = _dcna_single(x,n,a)
    logf = jnp.log(jnp.abs(fm))
    logd = jnp.log(jnp.abs(df))
    fm = fm / jnp.exp((jnp.amax(logf) + jnp.amin(logf))/2.)
    df = df / jnp.exp((jnp.amax(logd) + jnp.amin(logd))/2.)
    w = 1./(fm*df)

    # symmetrize
    w = (w + w[::-1])/2.
    x = (x - x[::-1])/2.

    # normalize
    w = w*jnp.sqrt(jnp.pi)*gamma(a + 0.5)/gamma(a + 1.)/jnp.sum(w)
    w = w/(1. - x**2)**(a - 1./2)
    return x,w

def gegenorm(n,a):
    ''' 
    computes the gegenbauer normalization factor 

        pi*2^(1-2*a)*Gam(n+2*a)/n!/(n+a)/|Gam(a)|^2

    where Gam is the Gamma function. Compatible with scalar or vector n,
    scalar a
    '''
    nrm = jnp.sqrt(
        jnp.pi*2**(1. - 2*a)/(n + a)/abs(gamma(a))**2 \
      * jnp.exp(gammaln(n + 2*a) - gammaln(n+1))
    )
    return jnp.where(n>=0,nrm,1.) # needed for renorm of derivatives

def Cna(x,n,a):
    '''
    Computes Gegenbauer polynomial C_n^a(x), evaluated at vectorial
    -1<=x<=1 **and** vectorial n (returns zeros for n<0)

    Arguments:
        x       1D array of coordinates x\\in (-1,1) (shape [Nx])
        n       1D array of degrees (shale [Nn])
        a       float
    Output:
        Cna     2D array C_n^a(x) (shape [Nn,Nx])
    ''' 
    # including selects in the body function slows things down, but I 
    # haven't thought of a better way to avoid infs in derivative calcs
    # (which will generally introduce values of n<0)
    def body(carry,nval):
        Cn,Cnp1 = carry
        Cnp2 = (2*(nval + a + 1)*x*Cnp1 - (nval + 2*a)*Cn)/(nval + 2)
        new_carry = select(nval>=0,jnp.array([Cnp1,Cnp2]),carry)
        new_Cn = select(nval>=0,Cn,jnp.zeros_like(Cn))
        return new_carry,new_Cn

    # compute un-normalized polynomials:
    init = jnp.array([jnp.ones_like(x),2*a*x])
    Craw = scan(body,init,n)[1]

    # return normalized polynomials:
    return Craw / gegenorm(n,a)[:,None]

def dCna(x,n,a):
    # Cna will return zeros if n-1<0, so ones in rescale should be ok 
    rescale = gegenorm(n-1,a+1)/gegenorm(n,a)
    return 2*a*Cna(x,n-1,a+1) * rescale[:,None]

def d2Cna(x,n,a): 
    rescale = gegenorm(n-2,a+2)/gegenorm(n,a)
    return 4*a*(a+1)*Cna(x,n-2,a+2) * rescale[:,None]
