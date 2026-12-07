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
import pickle as p
import os


class data_manager:
    def __init__(self, grid_man, reac_man, cap_dict, fold_name, file_name):
        self.cap_dict = cap_dict
        self.fold_name = fold_name
        self.file_name = file_name
        self.data_dict = {}
        self.data_dict['Grid'] = grid_man.x_node
        self.data_dict['Layer Map'] = grid_man.layer_map
        self.rate_dict = {}
        self.n_tot = grid_man.n_tot
        self.mint_list = grid_man.mint_list
        self.reac_man = reac_man


    def format_data(self, t, q, tr_tracker=None):
        # Format data into nice dictionaries
        self.data_dict['Time'] = t
        self.data_dict['Temperature'] = q[:,:self.n_tot]
        if self.reac_man:
            self.unpack_species(q, self.data_dict)
            self.calculate_rates(t, q)

        left_ids = np.asarray(self.mint_list[:-1], dtype=int)
        self.data_dict['Interface Temperature'] = 0.5*(q[:, left_ids] + q[:, left_ids + 1])

        if tr_tracker is not None:
            self.data_dict.update(tr_tracker.get_output())


    def unpack_species(self, arr, out_dict):
        '''Maps each species block of a (time, state) array onto the full grid,
        zero outside the reacting cells.'''
        n_rxn = self.reac_man.n_rxn_nodes
        for i, name in enumerate(self.reac_man.species_name_list):
            start = self.n_tot + i*n_rxn
            species_arr = np.zeros([arr.shape[0], self.n_tot])
            species_arr[:, self.reac_man.rxn_T_idx] = arr[:, start:start + n_rxn]
            out_dict[name] = species_arr


    def calculate_rates(self, t, q):
        self.rate_dict['Time'] = t
        dq_dt = np.zeros(q.shape)
        for i in range(q.shape[0]):
            RHS_T, RHS_species = self.reac_man.right_hand_side(t[i], q[i])
            dq_dt[i,:] = np.hstack([RHS_T, RHS_species])

        self.rate_dict['HRR'] = dq_dt[:,:self.n_tot]
        self.unpack_species(dq_dt, self.rate_dict)


    def write_data(self):
        # Write data to a pickle
        tmp_name = self.file_name + '_output.p'
        output_file = os.path.join(self.fold_name, tmp_name)
        with open(output_file, 'wb') as f:
            p.dump([self.cap_dict, self.data_dict, self.rate_dict], f)
