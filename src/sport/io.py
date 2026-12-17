# Module: io
# Purpose: read/write ORB data to hdf5 files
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
import h5py
import os
from .zmeshes import glbCardZmesh, glbChebZmesh
from .lmeshes import lmesh
from .coordinates import sphMap
from .equilibria import axiEqm
from .aaa import maprox
from .waves import waveSol,device,host_shard,dev_shard

__all__ = ['write_orb','read_orb']

def write_orb(
    saveorb,
    filename='output.hdf5',
    directory='./',
    verbose=False,
):
    '''
    Save an ORB pytree to an hdf5 file.

    Args:
        saveorb (pytree):  ORB to save
    Optional args:
        filename (str):    name for saved hdf5 file
        directory (str):   directory to save the hdf5 file in
        verbose (bool):    toggle for print statements
    '''
    if not filename.endswith('.hdf5'): filename+= '.hdf5'
    filepath = directory + '/' + filename

    with h5py.File(filepath,'w') as f:

        for groupname, object in saveorb.__dict__.items():
            if verbose: print(groupname)

            # Check if object is custom pytree node or an array
            if jax.tree_util.tree_structure(object).num_nodes > 1 or \
                isinstance(object,(jnp.ndarray,jax.Array,type(None))):

                treegroup = f.create_group(groupname)
                treegroup.attrs['class'] = type(object).__name__

                if isinstance(object,(jnp.ndarray,jax.Array)):
                    children, auxdata = (object,),{}
                elif isinstance(object,type(None)):
                    children, auxdata = (-100,),{}
                else:
                    children, auxdata = object.tree_flatten()

                # Save the children
                for i, leaf in enumerate(children):

                    # Dicts have to be saved as subgroups
                    if isinstance(leaf, dict):
                        newleaf = {str(k): v for k, v in leaf.items()}
                        dictgroup = treegroup.create_group(f'leaf_{i}')
                        dictgroup.attrs.update(newleaf)

                    else:
                        # Make sure single values are saved as arrays
                        if isinstance(leaf, (int, float, str)):
                            leaf = [leaf]
                        treegroup.create_dataset(
                            f'leaf_{i}',data=jax.device_get(leaf),
                        )

                # Save the aux data
                auxdatagroup = treegroup.create_group('auxdata')
                for key, value in auxdata.items():
                    if isinstance(value, dict):
                        subgroup = auxdatagroup.create_group(key)
                        subgroup.attrs.update(value)
                    else:
                        auxdatagroup.attrs[key] = value
            else:
                f.attrs[groupname] = object

def read_orb(cls,filepath):
    '''
    Read ORB pytree from an hdf5 file.

    Args:
        filepath (str): path of the hdf5 file to open
    Returns:
        ORB pytree
    '''

    # Tree names and classes inside ORB
    trees = [
        'zmi','zmx','lm0','mapi','mapx','eqm','bprx','oprx',
        'tide','mode','poly_n',
    ]
    treeclasses = {
        'glbCardZmesh':glbCardZmesh,
        'glbChebZmesh':glbChebZmesh,
        'lmesh':lmesh,
        'sphMap':sphMap,
        'axiEqm':axiEqm,
        'maprox':maprox,
        'waveSol':waveSol,
    }

    orbchildren = []

    with h5py.File(filepath, 'r') as f:

        # Each tree is saved as a group
        for tree in trees:
            children = []
            dev = host_shard if tree in ['tide','mode'] else dev_shard

            # Loop over N-1 leaves to get children for this tree
            # (N-1 since auxdata is read as an extra key; skip it for now)
            for i in range(len(f[tree].keys())-1):

                # Read arrays (datasets) and dicts (groups) separately
                if isinstance(f[tree][f'leaf_{i}'], h5py.Dataset):
                    if f[tree][f'leaf_{i}'].shape==():
                        children.append(
                            jax.device_put(f[tree][f'leaf_{i}'][()],dev),
                        )
                    else:
                        children.append(
                            jax.device_put(f[tree][f'leaf_{i}'][:],dev),
                        )
                elif isinstance(f[tree][f'leaf_{i}'],h5py.Group):
                    children.append({
                        k:jax.device_put(v,dev) for k,v in f[tree][f'leaf_{i}'].items()
                    })

            # Now read auxdata for this tree from group attributes
            auxdata = {k: v for k, v in f[tree]['auxdata'].attrs.items()}

            # 'vax' dict is saved as a subgroup within auxdata
            if 'vax' in f[tree]['auxdata'].keys():
                vax = {k: v for k, v in f[tree]['auxdata']['vax'].attrs.items()}
                auxdata['vax'] = vax

            # Make the pytree and add it as a child of the ORB
            treeclass = f[tree].attrs['class']
            if treeclass=='ArrayImpl':
                orbchildren.append(*children)
            elif treeclass=='NoneType':
                orbchildren.append(None)
            else:
                orbchildren.append(treeclasses[treeclass](*children,**auxdata))

        # Read auxdata for ORB from attributes
        orbaux = {k: v for k, v in f.attrs.items()}

    return cls(*orbchildren, **orbaux)



