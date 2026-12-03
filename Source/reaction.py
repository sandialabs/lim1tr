########################################################################################
#                                                                                      #
#  Copyright 2021 National Technology & Engineering Solutions of Sandia, LLC (NTESS).  #
#  Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains    #
#  certain rights in this software.                                                    #
#                                                                                      #
#  This software is released under the license detailed in the file, LICENSE.          #
#                                                                                      #
########################################################################################

import copy
import numpy as np
import logging
import reaction_system
import reaction_system_helper
from reaction_model_factory import rxn_model_factory


class reaction_manager:
    def __init__(self, grid_man, other_opts):
        self.species_density = {}
        self.species_rate = {}
        self.n_tot = grid_man.n_tot
        self.mat_nodes = grid_man.mat_nodes
        self.first_node_list = grid_man.first_node_list
        self.cross_area = other_opts['Y Dimension']*other_opts['Z Dimension']
        self.mass_loss = False

        # Set DSC Mode
        self.dsc_mode = 0
        self.dsc_rate = 0
        if 'DSC Mode' in other_opts.keys():
            self.dsc_mode = other_opts['DSC Mode']

        # Set form of temperature ode
        if self.dsc_mode:
            if 'DSC Rate' not in other_opts.keys():
                err_str = 'Please enter a DSC Rate in the Other block'
                raise ValueError(err_str)
            self.dsc_rate = other_opts['DSC Rate']

        # Small constant
        self.small_number = 1.0e-15


    def load_species(self, spec_dict, mat_man):
        # Input error checking
        if len(spec_dict['Initial Mass Fraction']) != len(spec_dict['Names']):
            err_str = 'Number of species names must match number of initial mass fractions'
            raise ValueError(err_str)

        if len(spec_dict['Molecular Weights']) != len(spec_dict['Names']):
            err_str = 'Number of species names must match number of molecular weights'
            raise ValueError(err_str)

        if (abs(1. - sum(spec_dict['Initial Mass Fraction'])) > self.small_number):
            err_str = 'Initial mass fractions do not sum to 1.0'
            raise ValueError(err_str)

        # Set names, weights, and initial mass fractions
        self.n_species = len(spec_dict['Names'])
        self.species_name_list = spec_dict['Names']
        self.mat_name = spec_dict['Material Name']
        molecular_weights = dict(zip(spec_dict['Names'], spec_dict['Molecular Weights']))
        initail_mass_fraction = dict(zip(spec_dict['Names'], spec_dict['Initial Mass Fraction']))
        my_mat = mat_man.get_material(spec_dict['Material Name'])
        rho = my_mat.rho

        # Arrays for hrr and temperature rate
        self.heat_release_rate = np.zeros(self.n_tot)
        self.temperature_rate = np.zeros(self.n_tot)

        # Dictionary for parsed material info
        self.material_info = {}
        self.material_info['Names'] = self.species_name_list
        self.material_info['Molecular Weights'] = molecular_weights
        self.material_info['Initial Mass Fraction'] = initail_mass_fraction
        self.material_info['rho'] = rho

        # Get number of cells and set up node key
        self.n_cells = 0
        self.first_node_list = self.first_node_list + [self.n_tot]
        self.cell_bounds = []
        self.cell_offsets = []
        self.n_rxn_nodes = 0
        for k in range(len(mat_man.layer_names)):
            if self.mat_name == mat_man.layer_names[k]:
                self.n_cells += 1
                b1, b2 = self.first_node_list[k], self.first_node_list[k+1]
                self.cell_bounds.append((b1, b2))
                self.cell_offsets.append(self.n_rxn_nodes)
                self.n_rxn_nodes += b2 - b1

        # Temperature node index of each rxn node column
        self.rxn_T_idx = np.concatenate([np.arange(b1, b2) for b1, b2 in self.cell_bounds])

        # Set the initial density state after the number of rxn nodes has been determined
        self.initial_density = np.zeros(self.n_rxn_nodes*self.n_species)
        for i in range(self.n_species):
            name = self.species_name_list[i]
            species_density = np.full(self.n_rxn_nodes, spec_dict['Initial Mass Fraction'][i]*rho)
            self.species_rate[name] = np.zeros(self.n_rxn_nodes)
            self.species_density[name] = species_density
            self.initial_density[i*self.n_rxn_nodes:(i+1)*self.n_rxn_nodes] = species_density

        # Check for the presense of gas species
        if 'Gas Species' in spec_dict.keys():
            for gas in spec_dict['Gas Species']:
                if gas not in self.species_name_list:
                    err_str = f'Gas {gas} not found in list of species names.'
                    raise(ValueError(err_str))
            self.solid_inds = []
            self.gas_inds = []
            for i in range(self.n_species):
                if self.species_name_list[i] in spec_dict['Gas Species']:
                    self.gas_inds.append(i)
                else:
                    self.solid_inds.append(i)
            self.mass_loss = True
        else:
            self.mass_loss = False


    def load_reactions(self, rxn_dict):
        self.n_rxn = len(rxn_dict.keys())
        rxn_nums = sorted(rxn_dict.keys())

        # TODO: loop over species and identify which aren't involved in reactions. Don't count these towards n_species.
        # Print out a message saying which species were excluded.

        # Build reaction system here
        #   frac_mat: converts reaction rates from total conversion to specific species
        frac_mat = np.zeros([self.n_species, self.n_rxn])
        self.model_list = []
        active_cells = np.zeros([self.n_rxn, self.n_cells], dtype=int)
        for i in range(self.n_rxn):
            # Copy so the models' unit conversions and defaults don't modify the input
            rxn_info = copy.deepcopy(rxn_dict[rxn_nums[i]])

            # Use Basic reaction if none specified
            if 'Type' not in rxn_info.keys():
                rxn_info['Type'] = 'Basic'

            # Make reaction model
            my_rxn_model, frac_mat_col = rxn_model_factory(rxn_info, self.material_info)
            frac_mat[:,i] = frac_mat_col
            self.model_list.append(my_rxn_model)

            # Get active cells
            if 'Active Cells' not in rxn_info.keys():
                active_cells[i,:] = np.ones(self.n_cells, dtype=int)
            else:
                for cell_num in rxn_info['Active Cells']:
                    if cell_num > self.n_cells:
                        err_str = 'Cell {} on reaction {} does not exist. '.format(cell_num, rxn_nums[i])
                        err_str += 'Only {} cells were found in the mesh.'.format(self.n_cells)
                        raise ValueError(err_str)
                    elif cell_num < 1:
                        err_str = 'Cell number on reaction {} must be greater than 1.'.format(rxn_nums[i])
                        raise ValueError(err_str)
                    active_cells[i,cell_num-1] = 1

        # Determine the number of unique reaction systems
        system_index, unique_system_list = reaction_system_helper.find_unique_systems(active_cells)

        # Construct reaction systems by pulling out models and columns of frac_mat
        self.reaction_systems = []
        for i in range(len(unique_system_list)):
            tmp_sys = unique_system_list[i]
            rxn_inds = [j for j in range(tmp_sys.shape[0]) if tmp_sys[j]]
            model_sub_list = [self.model_list[j] for j in range(tmp_sys.shape[0]) if tmp_sys[j]]
            self.reaction_systems.append(reaction_system.reaction_system(
                frac_mat[:,rxn_inds], model_sub_list))

        # Group the rxn node columns of all cells sharing a reaction system
        # so each system is evaluated once over all of its nodes
        self.system_groups = []
        for i in range(len(self.reaction_systems)):
            cols = np.concatenate([
                np.arange(offset, offset + b2 - b1)
                for (b1, b2), offset, k_sys in zip(self.cell_bounds, self.cell_offsets, system_index)
                if k_sys == i])
            self.system_groups.append((self.reaction_systems[i], self.rxn_T_idx[cols], cols))


    def species_matrix(self, state):
        '''Species densities (n_species, n_rxn_nodes) as a view of the state'''
        return state[self.n_tot:].reshape(self.n_species, self.n_rxn_nodes)


    def right_hand_side(self, t, state):
        RHS_T = np.zeros(self.n_tot)
        RHS_species = np.zeros([self.n_species, self.n_rxn_nodes])
        species_mat = self.species_matrix(state)
        for rxn_sys, T_idx, cols in self.system_groups:
            # Fancy indexing copies, so models may modify their inputs in place
            RHS_T[T_idx], RHS_species[:,cols] = rxn_sys.evaluate_ode(
                t, state[T_idx], species_mat[:,cols])

        return RHS_T, RHS_species.flatten()


    def jacobian(self, t, state):
        R_jac = np.zeros([self.n_species+1, self.n_species+1, self.n_tot])
        species_mat = self.species_matrix(state)
        for rxn_sys, T_idx, cols in self.system_groups:
            R_jac[:,:,T_idx] = rxn_sys.evaluate_jacobian(t, state[T_idx], species_mat[:,cols])

        return R_jac


    def update_rho(self, state, mat_man):
        species_mat = self.species_matrix(state)
        mat_man.rho_arr[self.rxn_T_idx] = np.sum(species_mat[self.solid_inds,:], axis=0)
        mat_man.update_rho_arrays()


    def solid_product(self, R_jac, F_rho):
        # Species s is at Jacobian index s+1 (index 0 is temperature)
        for s in self.solid_inds:
            R_jac[0,s+1,self.rxn_T_idx] -= F_rho[self.rxn_T_idx]


    def print_timings(self):
        for i in range(len(self.reaction_systems)):
            logging.info(f'  - System {i+1}')
            con_time = self.reaction_systems[i].concentration_time
            rate_time = self.reaction_systems[i].rate_time
            rem_time = self.reaction_systems[i].remaining_time
            con_times = self.reaction_systems[i].con_times
            rate_times = self.reaction_systems[i].rate_times
            logging.info(f'    - Conc (s)      : {con_time:0.3f}')
            for ii in range(self.reaction_systems[i].n_rxn):
                logging.info(f'      - Rxn {ii+1} (s)   : {con_times[ii]:0.3f}')
            logging.info(f'    - Rate (s)      : {rate_time:0.3f}')
            for ii in range(self.reaction_systems[i].n_rxn):
                logging.info(f'      - Rxn {ii+1} (s)   : {rate_times[ii]:0.3f}')
            logging.info(f'    - Other (s)     : {rem_time:0.3f}')
