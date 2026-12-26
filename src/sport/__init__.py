# Module: __init__
# Purpose: SPORT initialization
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

from importlib.metadata import PackageNotFoundError, version
try:
    __version__ = version("sport")
except PackageNotFoundError:
    __version__ = "0.1.0"

import jax
jax.config.update("jax_enable_x64", True)

from .zmeshes import build_chebyshev_zmesh,build_cardinal_zmesh
from .lmeshes import wave_lbasis,wave_lbasis_evals,build_lmesh
from .aaa import build_aaa,build_aaa_np,aaa_wghts_np
from .tides import compute_tides
from .eigen import compute_modes,compute_modes_scipy,mode_map
from .orbs import osc_rot_body,polytropic_orb,barotropic_orb,transfer_orb,transfer_orb_np
