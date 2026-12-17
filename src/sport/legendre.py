# Module: legendre
# Purpose: compute associated Legendre polynomials from Gegenbauers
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
from jax import jit,vmap
from .gegenbauer import _cna_single,_dcna_single,gegenorm
from .gegenbauer import Cna,dCna,gegen_roots

__all__ = ['Plm','dPlm','d2Plm']

def legrid(Nt,m):
    return gegen_roots(Nt,m + 1./2)

@jit
def Plm(x,l,m):
    '''
    Assoc. Legendre polynomial, evaluated at vector coord x, single degree 
    l, and single order m. Uses a Gegenbauer recursion that is only
    accurate for m<~50.
    '''
    ss = jnp.sqrt(1. - x**2)
    cna= _cna_single(x,l-m,m+1./2)/gegenorm(l-m,m+1./2)
    return (-1.)**m * ss**m * cna / jnp.sqrt(2*jnp.pi)

@jit
def dPlm(x,l,m):
    '''
    first derivative of associated Legendre polynomial (vector x, single l,m)
    '''
    ss  = jnp.sqrt(1. - x**2)
    cla =_cna_single(x,l-m,m+1./2)/gegenorm(l-m,m+1./2)
    dcla = _dcna_single(x,l-m,m+1./2)/gegenorm(l-m,m+1./2)
    return (-1.)**m*(ss**m*dcla - m*x*ss**(m - 2.)*cla)/jnp.sqrt(2*jnp.pi)

@jit
def d2Plm(x,l,m):
    '''
    second derivs of assoc. Legendre polynomials (vector x, single l,m)
    '''
    s2 = 1. - x**2
    pp = Plm(x,l,m)
    dp = dPlm(x,l,m)
    return (2*x*dp + m**2*pp/s2 - (l*(l + 1))[:,None]*pp)/s2

def Pnm(x,n,m):
    '''
    associated Legendre polynomial, evaluated at vector coord x, vector 
    degree n, single order m. Uses a Gegenbauer recursion that is only 
    accurate for m<~50
    '''
    ss = jnp.sqrt(1. - x**2)
    return (-1.)**m * ss**m * Cna(x,n-m,m + 1./2) / jnp.sqrt(2*jnp.pi)

def dPnm(x,n,m):
    '''
    first derivative of associated Legendre polynomial (vector x,n)
    '''
    ss = jnp.sqrt(1. - x**2)
    return (-1.)**m * (
        ss**m * dCna(x,n-m,m+1./2) \
      - m * x * ss**(m - 2.) * Cna(x,n-m,m + 1./2) \
    ) / jnp.sqrt(2*jnp.pi)

def d2Pnm(x,n,m):
    '''
    second derivs of assoc. Legendre polynomials, computed using Laplace's eq
    '''
    s2 = 1. - x**2
    pp = Pnm(x,n,m)
    dp = dPnm(x,n,m)
    return (2*x*dp + m**2*pp/s2 - (n*(n + 1))[:,None]*pp)/s2


