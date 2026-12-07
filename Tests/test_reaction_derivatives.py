########################################################################################
#                                                                                      #
#  Copyright 2021 National Technology & Engineering Solutions of Sandia, LLC (NTESS).  #
#  Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains    #
#  certain rights in this software.                                                    #
#                                                                                      #
#  This software is released under the license detailed in the file, LICENSE.          #
#                                                                                      #
########################################################################################

import unittest
import numpy as np
import sys
sys.path.append('../Source')
import reaction_models_included
import reaction_model_factory
import reaction_submodels


def fd_concentration_derivative(model, species_mat, rel_du=1e-6):
    '''Central finite difference of the concentration function w.r.t. each species.'''
    fd = np.zeros(species_mat.shape)
    for s in range(species_mat.shape[0]):
        du = rel_du*max(abs(species_mat[s,0]), 1.0)
        s_p = np.copy(species_mat)
        s_m = np.copy(species_mat)
        s_p[s,:] += du
        s_m[s,:] -= du
        fd[s,:] = (model.concentration_function(s_p) - model.concentration_function(s_m))/(2*du)
    return fd


def make_zcrit():
    names = ['C6Li', 'EC', 'C6', 'Li2CO3', 'C2H4', 'Inert']
    material_info = {
        'Names': names,
        'Molecular Weights': dict(zip(names, [79.007, 88.062, 72.066, 177.874, 28.054, 1.0])),
        'rho': 2000.}
    rxn_info = {
        'A': 3.2718e+13, 'E': 16236.69493, 'R': 1, 'H': -2287100.,
        'Reactants': {'C6Li': 2, 'EC': 1},
        'Products': {'C6': 2, 'Li2CO3': 1, 'C2H4': 1},
        'BET_C6': 1.1, 'tau_crit': 0.08, 'C_t': 72.5, 'Y_Graphite': 0.1212044831}
    return reaction_models_included.zcrit(rxn_info, material_info)


class reaction_derivative_tests(unittest.TestCase):
    def test_zcrit_derivative_with_li2co3(self):
        model = make_zcrit()

        # Nonzero Li2CO3 below the critical thickness
        species_mat = np.array([[200., 100., 50., 5., 1., 1600.]]).T
        analytic = model.concentration_derivative(species_mat)
        fd = fd_concentration_derivative(model, species_mat)
        np.testing.assert_allclose(analytic, fd, rtol=1e-6, atol=1e-12)


    def test_zcrit_overflow_raises_value_error(self):
        model = make_zcrit()
        # Large negative Li2CO3 makes exp(-C_t*tau) overflow
        species_mat = np.array([[200., 100., 50., -1e6, 1., 1600.]]).T
        with self.assertRaisesRegex(ValueError, 'Li2CO3'):
            model.concentration_function(species_mat)
        self.assertNotEqual(np.geterr()['over'], 'raise')


    def test_short_derivative_with_overlapping_names(self):
        # 'CoO2' is a substring of 'LiCoO2' and 'Li' of 'C6Li'
        names = ['C6Li', 'Li', 'CoO2', 'LiCoO2']
        material_info = {'Names': names, 'Molecular Weights': dict(zip(names, [1.0]*4))}
        rxn_info = {
            'Reactants': {'Li': 1, 'C6Li': 1, 'CoO2': 1, 'LiCoO2': 1},
            'Products': {'C6Li': 1},
            'Voltage': 4.2, 'Short Resistance': 0.001, 'Volume': 4.8e-5}
        model = reaction_models_included.simple_short(rxn_info, material_info)

        species_mat = np.array([[2e-6, 1e-6, 3e-6, 4e-6]]).T
        species_in = np.copy(species_mat)
        analytic = model.concentration_derivative(species_mat)
        np.testing.assert_array_equal(species_mat, species_in)
        fd = fd_concentration_derivative(model, species_mat, rel_du=1e-9)
        np.testing.assert_allclose(analytic, fd, rtol=1e-5)


    def test_short_derivative_depleted_reactant(self):
        names = ['A', 'B', 'C']
        material_info = {'Names': names, 'Molecular Weights': dict(zip(names, [1.0]*3))}
        rxn_info = {
            'Reactants': {'A': 1, 'B': 1}, 'Products': {'C': 1},
            'Voltage': 4.2, 'Short Resistance': 0.001, 'Volume': 4.8e-5}
        model = reaction_models_included.simple_short(rxn_info, material_info)

        # A is depleted, so the rate is zero and stays zero for small changes in either reactant
        species_mat = np.array([[0.0, 5.0, 1.0]]).T
        analytic = model.concentration_derivative(species_mat)
        np.testing.assert_array_equal(analytic, np.zeros(species_mat.shape))


    def test_mass_loss_rate_constant_derivative_in_chain(self):
        names = ['Inert', 'EC', 'Gas']
        material_info = {'Names': names, 'Molecular Weights': dict(zip(names, [1.0]*3))}
        rxn_info = {
            'A': 2.0,
            'Reactants': {'Inert': 1}, 'Products': {'Gas': 1},
            'Cutoff Temperature': 400.0,
            'Electrolyte Limiter': {'Species': 'EC', 'Limiting Constant': 2.0}}
        main_rxn = reaction_models_included.simple_mass_loss(rxn_info, material_info)
        sub_rxn = reaction_submodels.electrolyte_limiter(main_rxn)
        chain = reaction_model_factory.model_chain([main_rxn, sub_rxn])

        T = np.array([399.5, 400.0, 401.0])
        dT = 1e-6
        for model in (main_rxn, chain):
            k = model.evaluate_rate_constant(T)
            fd = (model.evaluate_rate_constant(T + dT) - model.evaluate_rate_constant(T - dT))/(2*dT)
            np.testing.assert_allclose(model.evaluate_rate_constant_derivative(T, k), fd, rtol=1e-6)


    def test_damkohler_ri_zero_initial_species(self):
        names = ['C6Li', 'EC', 'C6']
        material_info = {
            'Names': names, 'Molecular Weights': dict(zip(names, [1.0]*3)),
            'Initial Mass Fraction': {'C6Li': 0.0, 'EC': 0.5, 'C6': 0.5},
            'rho': 2000.}
        rxn_info = {
            'A': 1.0, 'E': 1000.0, 'R': 1.0,
            'Reactants': {'C6Li': 1}, 'Products': {'C6': 1},
            'a_edges': 1000.0,
            'Damkohler ri': {'Species': 'C6Li', 'r_o': 1e-5, 'D': 1e-12, 'E': 500.0, 'A': 1.0}}
        main_rxn = reaction_models_included.basic_rxn(dict(rxn_info, Orders={'C6Li': 1}), material_info)
        sub_rxn = reaction_submodels.damkohler_limiter_ri(main_rxn)

        T = np.array([400.0])
        sub_rxn.concentration_function(np.zeros([3, 1]))
        self.assertTrue(np.all(np.isfinite(sub_rxn.evaluate_rate_constant(T))))
        self.assertTrue(np.all(np.isfinite(sub_rxn.evaluate_rate_constant_derivative_part(T))))


    def test_damkohler_ri_species_derivative_in_chain(self):
        names = ['C6Li', 'EC', 'C6']
        material_info = {
            'Names': names, 'Molecular Weights': dict(zip(names, [1.0]*3)),
            'Initial Mass Fraction': {'C6Li': 0.2, 'EC': 0.3, 'C6': 0.5},
            'rho': 2000.}
        rxn_info = {
            'A': 1.0, 'E': 1000.0, 'R': 1.0,
            'Reactants': {'C6Li': 1}, 'Products': {'C6': 1},
            'a_edges': 1000.0,
            'Damkohler ri': {'Species': 'C6Li', 'r_o': 1e-5, 'D': 1e-12, 'E': 500.0, 'A': 10.0}}
        main_rxn = reaction_models_included.basic_rxn(dict(rxn_info, Orders={'C6Li': 1}), material_info)
        sub_rxn = reaction_submodels.damkohler_limiter_ri(main_rxn)
        chain = reaction_model_factory.model_chain([main_rxn, sub_rxn])

        # Partially consumed C6Li, where the Damkohler factor is between 0 and 1
        T = np.array([450.0, 500.0])
        species_mat = np.array([[150., 600., 1000.], [30., 600., 1000.]]).T

        def rate(s_mat):
            conc = chain.concentration_function(s_mat)
            return chain.evaluate_rate_constant(T)*conc

        rate(species_mat)
        analytic = chain.evaluate_rate_constant(T)*chain.concentration_derivative(species_mat)
        fd = np.zeros(species_mat.shape)
        for s in range(species_mat.shape[0]):
            du = 1e-6*max(abs(species_mat[s,0]), 1.0)
            s_p = np.copy(species_mat)
            s_m = np.copy(species_mat)
            s_p[s,:] += du
            s_m[s,:] -= du
            fd[s,:] = (rate(s_p) - rate(s_m))/(2*du)
        np.testing.assert_allclose(analytic, fd, rtol=1e-6, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
