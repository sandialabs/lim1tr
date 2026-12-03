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
import sys, os, copy
sys.path.append('../')
import main_fv
sys.path.append('../Source')
import conduction
import equation_sys


def build_eqn_sys(model):
    mat_man, grid_man, bc_man, reac_man, data_man, time_opts = model.parser.apply_parse()
    mat_man.eval_props()
    cond_man = conduction.conduction_manager(grid_man)
    return equation_sys.eqn_sys(mat_man, cond_man, bc_man, grid_man, reac_man, time_opts)


def small_cube_model(bnd_dict):
    model = main_fv.lim1tr_model(os.getcwd() + '/Inputs/small_cube.yaml')
    model.parser.cap_dict['Boundary'] = bnd_dict
    return model


class boundary_regression_tests(unittest.TestCase):
    def test_radiation_temperature_control_rhs_after_cutoff(self):
        '''After the cutoff, a controlled radiation BC must give the same F as plain convection.'''
        control_bc = {'Type': 'Radiation', 'eps': 0.8, 'T': 800.,
            'Temperature Control': {'T Location': 0, 'T Cutoff': 400., 'T Post': 300., 'h Post': 50.}}
        ctrl_sys = build_eqn_sys(small_cube_model({'External': {'Type': 'Adiabatic'},
            'Left': control_bc, 'Right': {'Type': 'Adiabatic'}}))
        conv_sys = build_eqn_sys(small_cube_model({'External': {'Type': 'Adiabatic'},
            'Left': {'Type': 'Convection', 'T': 300., 'h': 50.}, 'Right': {'Type': 'Adiabatic'}}))

        state = np.array([500., 450.])
        ctrl_sys.post_step(0., state, None, 0)
        F_ctrl = np.copy(ctrl_sys.right_hand_side(0., state))
        F_conv = np.copy(conv_sys.right_hand_side(0., state))
        np.testing.assert_allclose(F_ctrl, F_conv, rtol=1e-12)


    def test_temperature_control_ignores_trial_states(self):
        '''RHS evaluations at trial states must not trip the cutoff.'''
        control_bc = {'Type': 'Heat Flux', 'Flux': 5000.,
            'Temperature Control': {'T Location': 0, 'T Cutoff': 400., 'T Post': 300., 'h Post': 0.}}
        eqn_sys = build_eqn_sys(small_cube_model({'External': {'Type': 'Adiabatic'},
            'Left': control_bc, 'Right': {'Type': 'Adiabatic'}}))
        bc = eqn_sys.bc_man.boundaries[0]

        eqn_sys.right_hand_side(0., np.array([500., 500.]))
        eqn_sys.post_step(0., np.array([350., 350.]), None, 0)
        self.assertFalse(bc.cutoff_trigger)
        eqn_sys.post_step(0., np.array([450., 350.]), None, 0)
        self.assertTrue(bc.cutoff_trigger)


    def test_dirichlet_single_cell_end_layer(self):
        '''A 1-cell end layer must use its own k, not the face value across the interface.'''
        model = main_fv.lim1tr_model(os.getcwd() + '/Inputs/small_cube.yaml')
        cap = model.parser.cap_dict
        cap['Materials']['B'] = {'k': 10., 'rho': 2000., 'cp': 500.}
        cap['Domain Table'] = {'Material Name': ['A', 'B'], 'Thickness': [0.005, 0.01],
            'dx': [0.005, 0.005], 'Contact Resistance': [0.01]}
        cap['Boundary'] = {'External': {'Type': 'Adiabatic'},
            'Left': {'Type': 'Dirichlet', 'T': 350.}, 'Right': {'Type': 'Adiabatic'}}
        eqn_sys = build_eqn_sys(model)
        eqn_sys.full_clean()
        eqn_sys.bc_man.apply(eqn_sys, eqn_sys.mat_man, 0., eqn_sys.initial_state)
        phi_true = 2*1.0/0.005
        self.assertAlmostEqual(eqn_sys.LHS_c[0], phi_true, places=10)
        self.assertAlmostEqual(eqn_sys.RHS[0], phi_true*350., places=8)


    def test_dirichlet_single_cell_domain(self):
        model = main_fv.lim1tr_model(os.getcwd() + '/Inputs/small_cube.yaml')
        cap = model.parser.cap_dict
        cap['Domain Table']['dx'] = [0.01]
        cap['Boundary'] = {'External': {'Type': 'Adiabatic'},
            'Left': {'Type': 'Dirichlet', 'T': 350.}, 'Right': {'Type': 'Adiabatic'}}
        eqn_sys = build_eqn_sys(model)
        eqn_sys.full_clean()
        eqn_sys.bc_man.apply(eqn_sys, eqn_sys.mat_man, 0., eqn_sys.initial_state)
        self.assertAlmostEqual(eqn_sys.LHS_c[0], 2*1.0/0.01, places=10)


class parser_regression_tests(unittest.TestCase):
    def test_parse_twice_gives_same_options(self):
        model = main_fv.lim1tr_model(os.getcwd() + '/Inputs/anode_only.yaml')
        cap_orig = copy.deepcopy(model.parser.cap_dict)
        _, _, _, reac_1, _, time_1 = model.parser.apply_parse()
        self.assertEqual(model.parser.cap_dict, cap_orig)
        _, _, _, reac_2, _, time_2 = model.parser.apply_parse()
        self.assertFalse(time_2['Fixed Step'])
        np.testing.assert_array_equal(time_1['T Initial'], time_2['T Initial'])
        np.testing.assert_array_equal(reac_1.reaction_systems[0].frac_mat,
            reac_2.reaction_systems[0].frac_mat)


    def test_output_times_have_no_duplicate_end(self):
        model = main_fv.lim1tr_model(os.getcwd() + '/Inputs/small_cube.yaml')
        for run_time, dt in [(2.1, 0.7), (2.1, 0.3), (0.07, 0.01), (2.7, 0.3)]:
            model.parser.cap_dict['Time']['Run Time'] = run_time
            model.parser.cap_dict['Time']['dt'] = dt
            eqn_sys = build_eqn_sys(model)
            self.assertEqual(eqn_sys.t[-1], run_time)
            self.assertGreater(np.min(np.diff(eqn_sys.t)), 0.5*dt)


    def test_max_steps_truncates_output(self):
        model = main_fv.lim1tr_model(os.getcwd() + '/Inputs/small_cube.yaml')
        model.parser.cap_dict['Time']['Max Steps'] = 5
        model.parser.cap_dict['Boundary']['Left'] = {'Type': 'Heat Flux', 'Flux': 1000.}
        eqn_sys, _, _, _, _, _, data_man, _ = model.run_model()
        self.assertLess(eqn_sys.t[-1], model.parser.cap_dict['Time']['Run Time'])
        self.assertTrue(np.all(data_man.data_dict['Temperature'] > 0))


    def test_dsc_temperature_jacobian_row_is_zero(self):
        model = main_fv.lim1tr_model(os.getcwd() + '/Inputs/single_rxn_temperature_ramp.yaml')
        model.parser.cap_dict['Domain Table']['dx'] = [0.05]  # 2 cells so conduction terms are nonzero
        eqn_sys = build_eqn_sys(model)
        eqn_sys.setup_jacobian(0., eqn_sys.initial_state)
        np.testing.assert_array_equal(eqn_sys.R_jac[0,:,:], 0.0)


    def test_dsc_check_accepts_bc_lists(self):
        model = main_fv.lim1tr_model(os.getcwd() + '/Inputs/single_rxn_temperature_ramp.yaml')
        model.parser.cap_dict['Boundary']['Left'] = [{'Type': 'Adiabatic'}]
        model.parser.apply_parse()

        model.parser.cap_dict['Boundary']['Left'] = [{'Type': 'Convection', 'T': 300., 'h': 10.}]
        with self.assertRaises(ValueError):
            model.parser.apply_parse()


if __name__ == '__main__':
    unittest.main()
