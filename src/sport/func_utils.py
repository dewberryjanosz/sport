# Module: func_utils
# Purpose: python function QOL utilities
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

import inspect

def fundict(func,**kwargs):
    '''
    takes in a function and arbitrary dictionary of kwargs, and
    returns the dictionary of kwargs relevant to the function
    '''
    fdict = {}
    for key,value in kwargs.items():
        if key in inspect.getfullargspec(func).args:
            fdict[key] = value
    return fdict

