########################################################################################
#                                                                                      #
#  Copyright 2021 National Technology & Engineering Solutions of Sandia, LLC (NTESS).  #
#  Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains    #
#  certain rights in this software.                                                    #
#                                                                                      #
#  This software is released under the license detailed in the file, LICENSE.          #
#                                                                                      #
########################################################################################

import numpy as np


def find_unique_systems(active_cells):
    '''Finds and indexes all unique reaction systems (columns of active_cells),
    numbered in the order they first appear.
    '''
    system_ids = {}
    unique_system_list = []
    system_index = np.zeros(active_cells.shape[1], dtype=int)
    for i, my_system in enumerate(active_cells.T):
        key = tuple(my_system)
        if key not in system_ids:
            system_ids[key] = len(unique_system_list)
            unique_system_list.append(active_cells[:,i])
        system_index[i] = system_ids[key]
    return system_index, unique_system_list
