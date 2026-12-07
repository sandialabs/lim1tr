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


def monod(x, K):
    '''Saturating limiter x/(K + x).'''
    return x/(K + x)


def monod_derivative(x, K):
    return K/(K + x)**2


class rxn_model:
    def __init__(self, rxn_info, material_info):
        self.rxn_info = rxn_info
        self.material_info = material_info
        self.molecular_weights = material_info['Molecular Weights']
        self.species_name_list = material_info['Names']
        self.n_species = len(self.species_name_list)
        self.small_number = 1.0e-15

        # Set kinetic parameters
        if 'A' not in rxn_info.keys():
            self.A = 0.0
        else:
            self.A = float(rxn_info['A'])
        if 'H' not in rxn_info.keys():
            self.H_rxn = 0.0
        else:
            self.H_rxn = -1.*float(rxn_info['H'])
        if 'E' not in rxn_info.keys():
            self.EoR = 0.0
        else:
            self.EoR = float(rxn_info['E'])/float(rxn_info['R'])

        # Map from species names to state vector index
        self.name_map = {name: i for i, name in enumerate(self.species_name_list)}

        self.rxn_info['Reactants'] = self.convert_to_mass(self.rxn_info['Reactants'])
        self.rxn_info['Products'] = self.convert_to_mass(self.rxn_info['Products'])

        self.setup()


    def setup(self):
        return 0.0


    def species_index(self, name):
        if name not in self.name_map:
            err_str = 'The species {} was not found in the species list in the species block.'.format(name)
            raise ValueError(err_str)
        return self.name_map[name]


    def convert_to_mass(self, my_dict):
        for key, value in my_dict.items():
            self.species_index(key)
            my_dict[key] = value*self.molecular_weights[key]

        return my_dict


    def build_species_map(self, info_key):
        key_list = [self.species_index(key) for key in self.rxn_info[info_key]]
        return key_list, np.asarray(list(self.rxn_info[info_key].values()))


    def build_normalized_map(self, info_key):
        '''Species indices and values of info_key, scaled to sum to 1.'''
        key_list, val_arr = self.build_species_map(info_key)
        return key_list, val_arr/np.sum(val_arr)


    def evaluate_rate_constant(self, T):
        return self.A*np.exp(-self.EoR/T)


    def evaluate_rate_constant_derivative(self, T, my_k):
        return my_k*self.evaluate_rate_constant_derivative_part(T)


    def evaluate_rate_constant_derivative_part(self, T):
        return self.EoR/T**2
