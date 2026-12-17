# Module: array_utils
# Purpose: QOL array utilies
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
from jax.scipy.linalg import block_diag

def meshg(a,b):
    return jnp.meshgrid(a,b,indexing='ij')

def adot(a1,arr,axis=0):
    '''
    contraction of a 1D vector a1 along a specified axis of an array 
    arr with any shape
    '''
    return jnp.einsum('j,...j -> ...',a1,jnp.swapaxes(arr,axis,-1))

def mdot(M,arr,axis=0):
    '''
    modification of jnp.matmul to allow for contraction along an
    arbitrary axis of arr
    '''
    return jnp.swapaxes(
        jnp.einsum(
            'ij,...j -> ...i',M,jnp.swapaxes(arr,axis,-1),
        ),-1,axis,
    )

def cast_dtype(arr1,arr2):
    if not jnp.iscomplexobj(arr2): arr1 = jnp.real(arr1)
    return arr1.astype(arr2.dtype)

def axslice(arr,axis,slicer):
    '''
    Arguments:
        arr         array of arbitrary shape
        axis        axis along which to slice
        axslice     python slice object for slicing along axis
    Returns:
        slice object for indexing along an arbitrary axis of arr
    '''
    slices = [slice(None)] * arr.ndim
    slices[axis] = slicer
    return tuple(slices)

def swap_entry(arr,src,dst):
    src_val = arr[src]
    dst_val = arr[dst]
    return arr.at[src].set(dst).at[dst].set(src)

def move_entry(arr,src,dst=-1):
    src_val = arr[src]
    arr = jnp.r_[arr[:src],arr[src+1:]]
    return jnp.r_[arr[:dst],[src_val],arr[dst:]]

def block_diags(blks,shift=0):
    '''
    modification of jax.scipy.block_diag to include a "shift" parameter
    analogous to "k" in jnp.diag
    '''
    dtp = jax.lax.dtype(blks)
    k = abs(shift)*blks.shape[-1]

    bdmat = block_diag(*blks)

    if shift>0:
        bdmat = jax.lax.pad(bdmat,dtp.type(0),((0,k,0),(k,0,0)))
    elif shift<0:
        bdmat = jax.lax.pad(bdmat,dtp.type(0),((k,0,0),(0,k,0)))

    return bdmat
