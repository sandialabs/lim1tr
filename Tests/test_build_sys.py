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
import unit_meshes
from unit_mocks import time_opts_mock
sys.path.append('../Source')
import conduction
import boundary
import equation_sys
sys.path.append('../')
import main_fv


class build_tests(unittest.TestCase):
    def test_linear_residual_matches_dense_product(self):
        grid_man, mat_man = unit_meshes.mesh_one()
        eqn_sys = equation_sys.eqn_sys(None, None, None, grid_man, False, time_opts_mock)
        rng = np.random.default_rng(0)
        n = grid_man.n_tot
        eqn_sys.LHS_c, eqn_sys.LHS_u, eqn_sys.LHS_l, eqn_sys.RHS = rng.random((4, n))
        T = rng.random(n)
        A = np.diag(eqn_sys.LHS_c) + np.diag(eqn_sys.LHS_u[:-1], 1) + np.diag(eqn_sys.LHS_l[1:], -1)
        np.testing.assert_allclose(eqn_sys.linear_residual(T), A @ T - eqn_sys.RHS, rtol=1e-14)


    def test_cond_apply(self):
        print('\nTesting conductivity assembly...')
        # Load a simple mesh
        dx_a = 0.5
        k_a = 10.
        grid_man, mat_man = unit_meshes.mesh_one(dx_a=dx_a,k_a=k_a)
        cond_man = conduction.conduction_manager(grid_man)
        eqn_sys = equation_sys.eqn_sys(None, None, None, grid_man, False, time_opts_mock)

        # Do the apply
        cond_man.apply(eqn_sys, mat_man)

        # Calculate the expected matrix terms
        c_end = k_a/dx_a
        c_i = 2*k_a/dx_a
        s_i = -k_a/dx_a
        passing = True

        # Check error
        for i in range(grid_man.n_tot):
            if i == 0:
                err_c = (eqn_sys.LHS_c[i] - c_end)**2
                err_u = (eqn_sys.LHS_u[i] - s_i)**2
                err_l = (eqn_sys.LHS_l[i])**2
            elif i == grid_man.n_tot - 1:
                err_c = (eqn_sys.LHS_c[i] - c_end)**2
                err_u = (eqn_sys.LHS_u[i])**2
                err_l = (eqn_sys.LHS_l[i] - s_i)**2
            else:
                err_c = (eqn_sys.LHS_c[i] - c_i)**2
                err_u = (eqn_sys.LHS_u[i] - s_i)**2
                err_l = (eqn_sys.LHS_l[i] - s_i)**2
            if err_c > 10e-12:
                print('Error at center diagonal, row {}'.format(i))
                passing = False
            if err_u > 10e-12:
                print('Error at upper diagonal, row {}'.format(i))
                passing = False
            if err_l > 10e-12:
                print('Error at lower diagonal, row {}'.format(i))
                passing = False

        self.assertTrue(passing)


    def test_bc_apply(self):
        print('\nTesting boundary condition assembly...')
        # Load a simple mesh
        dx_a = 0.5
        k_a = 10.
        grid_man, mat_man = unit_meshes.mesh_one(dx_a=dx_a,k_a=k_a)
        eqn_sys = equation_sys.eqn_sys(None, None, None, grid_man, False, time_opts_mock)
        bc_man = boundary.bc_manager(grid_man)

        # Set the boundary terms
        h_ext = 10.
        T_ext = 500.
        h_left = 2.
        T_left = 101.
        h_right = 4.
        T_right = 102.
        bnd_dict = {}
        bnd_dict['External'] = {'Type': 'convection', 'h': h_ext, 'T': T_ext}
        bnd_dict['Left'] = {'Type': 'convection', 'h': h_left, 'T': T_left}
        bnd_dict['Right'] = {'Type': 'Convection', 'h': h_right, 'T': T_right}
        bc_man.setup(bnd_dict)

        # Apply boundary terms
        bc_man.apply(eqn_sys, mat_man, 0, 0)

        phi_left = 2*k_a/dx_a
        c_left = h_left*phi_left/(h_left + phi_left)
        phi_right = 2*k_a/dx_a
        c_right = h_right*phi_right/(h_right + phi_right)

        # Check error
        h_const = h_ext*dx_a*grid_man.PA_r
        err_l = np.sum(eqn_sys.LHS_l**2)
        err_u = np.sum(eqn_sys.LHS_u**2)
        err_c = np.sum((eqn_sys.LHS_c[1:grid_man.n_tot-1] - h_const)**2)
        err_r = np.sum((eqn_sys.RHS[1:grid_man.n_tot-1] - h_const*T_ext)**2)

        err_c += (eqn_sys.LHS_c[0] - (h_const + c_left))**2
        err_c += (eqn_sys.LHS_c[grid_man.n_tot-1] - (h_const + c_right))**2

        err_r += (eqn_sys.RHS[0] - (h_const*T_ext + c_left*T_left))**2
        err_r += (eqn_sys.RHS[grid_man.n_tot-1] - (h_const*T_ext + c_right*T_right))**2

        passing = False
        err_tot = sum([err_c, err_r, err_l, err_u])
        self.assertTrue(err_tot < 10e-12, '\tFailed with error {:0.1e}\n'.format(err_tot))


    def build_reacting_sys(self, file_name):
        model = main_fv.lim1tr_model(file_name)
        mat_man, grid_man, bc_man, reac_man, data_man, time_opts = model.parser.apply_parse()
        mat_man.eval_props()
        cond_man = conduction.conduction_manager(grid_man)
        eqn_sys = equation_sys.eqn_sys(mat_man, cond_man, bc_man, grid_man, reac_man, time_opts)

        # Hot, partially reacted state so all Jacobian terms are active
        rng = np.random.default_rng(1)
        state = np.copy(eqn_sys.initial_state)
        state[:eqn_sys.n_tot] = 500. + 100.*rng.random(eqn_sys.n_tot)
        state[eqn_sys.n_tot:] *= 0.5 + 0.5*rng.random(state.size - eqn_sys.n_tot)
        state[eqn_sys.n_tot:] += 10.*rng.random(state.size - eqn_sys.n_tot)
        return eqn_sys, reac_man, state


    def test_reactions_grouped_by_system(self):
        print('\nTesting reactions evaluated across cells by system...')
        eqn_sys, reac_man, state = self.build_reacting_sys('./Inputs/multi_cell_systems.yaml')
        n_tot = eqn_sys.n_tot
        self.assertEqual(reac_man.n_cells, 3)
        self.assertEqual(len(reac_man.reaction_systems), 2)
        RHS_T, RHS_species = reac_man.right_hand_side(0, state)
        RHS_species = RHS_species.reshape(reac_man.n_species, reac_man.n_rxn_nodes)
        R_jac = reac_man.jacobian(0, state)

        # Reference: evaluate each cell on its own with the system it should use
        err_tot = 0.0
        species_all = state[n_tot:].reshape(reac_man.n_species, reac_man.n_rxn_nodes)
        for k, ((b1, b2), offset) in enumerate(zip(reac_man.cell_bounds, reac_man.cell_offsets)):
            n_rxn = 2 if k == 1 else 1
            rxn_sys = [rs for rs in reac_man.reaction_systems if rs.n_rxn == n_rxn][0]
            o1, o2 = offset, offset + b2 - b1
            T_ref, species_ref = rxn_sys.evaluate_ode(0, state[b1:b2], np.copy(species_all[:,o1:o2]))
            jac_ref = rxn_sys.evaluate_jacobian(0, state[b1:b2], np.copy(species_all[:,o1:o2]))
            err_tot += np.max(np.abs(RHS_T[b1:b2] - T_ref))/np.max(np.abs(T_ref))
            err_tot += np.max(np.abs(RHS_species[:,o1:o2] - species_ref))/np.max(np.abs(species_ref))
            err_tot += np.max(np.abs(R_jac[:,:,b1:b2] - jac_ref))/np.max(np.abs(jac_ref))
        self.assertTrue(err_tot < 1e-12, '\tFailed with error {:0.1e}\n'.format(err_tot))


    def check_species_jacobian(self, file_name):
        '''Compare the Jacobian columns for each species against finite
        differences of the right hand side. Nodes only couple to their own
        species, so one species can be perturbed at all nodes at once.
        '''
        eqn_sys, reac_man, state = self.build_reacting_sys(file_name)
        n_tot = eqn_sys.n_tot
        n_rxn = reac_man.n_rxn_nodes
        T_idx = reac_man.rxn_T_idx
        eqn_sys.full_clean()
        eqn_sys.setup_jacobian(0, state)
        R_jac = np.copy(eqn_sys.R_jac)

        F_0 = np.copy(eqn_sys.right_hand_side(0, state))
        err_tot = 0.0
        for j in range(reac_man.n_species):
            cols = n_tot + j*n_rxn + np.arange(n_rxn)
            delta = 1e-6*np.maximum(np.abs(state[cols]), 1.0)
            state_p = np.copy(state)
            state_p[cols] += delta
            dF = eqn_sys.right_hand_side(0, state_p) - F_0
            fd_jac = [dF[T_idx]/delta] + [
                dF[n_tot + i*n_rxn + np.arange(n_rxn)]/delta for i in range(reac_man.n_species)]
            for i in range(reac_man.n_species + 1):
                scale = max(np.max(np.abs(R_jac[i,j+1,T_idx])), np.max(np.abs(fd_jac[i])), 1e-12)
                err_tot = max(err_tot, np.max(np.abs(R_jac[i,j+1,T_idx] - fd_jac[i]))/scale)
        self.assertTrue(err_tot < 1e-4, '\tFailed with error {:0.1e}\n'.format(err_tot))


    def test_species_jacobian(self):
        print('\nTesting species Jacobian against finite differences...')
        self.check_species_jacobian('./Inputs/multi_cell_systems.yaml')


    def test_species_jacobian_mass_loss(self):
        print('\nTesting species Jacobian with mass loss against finite differences...')
        self.check_species_jacobian('./Inputs/multi_cell_mass_loss.yaml')


    def check_schur_solve(self, file_name):
        eqn_sys, reac_man, state = self.build_reacting_sys(file_name)
        n_tot = eqn_sys.n_tot
        n_rxn = reac_man.n_rxn_nodes
        prefactor = 0.3
        eqn_sys.setup_schur(0, state, prefactor)

        # Assemble prefactor*J - I densely from the Jacobian parts
        n_eq = state.size
        J = np.zeros([n_eq, n_eq])
        nodes = np.arange(n_tot)
        J[nodes, nodes] = eqn_sys.R_jac[0,0,:]
        J[nodes[1:], nodes[:-1]] = eqn_sys.J_l[1:]
        J[nodes[:-1], nodes[1:]] = eqn_sys.J_u[:-1]
        T_idx = reac_man.rxn_T_idx
        cols = np.arange(n_rxn)
        for i in range(eqn_sys.dof_node):
            for j in range(eqn_sys.dof_node):
                if i == 0 and j == 0:
                    continue
                rows_i = T_idx if i == 0 else n_tot + (i-1)*n_rxn + cols
                cols_j = T_idx if j == 0 else n_tot + (j-1)*n_rxn + cols
                J[rows_i, cols_j] = eqn_sys.R_jac[i,j,T_idx]
        A = prefactor*J - np.eye(n_eq)

        residual = np.random.default_rng(2).random(n_eq)
        x_ref = np.linalg.solve(A, residual)
        x, _, _ = eqn_sys.solve_schur(residual)
        err = np.max(np.abs(x - x_ref))/np.max(np.abs(x_ref))
        self.assertTrue(err < 1e-12, '\tFailed with error {:0.1e}\n'.format(err))


    def test_schur_solve(self):
        print('\nTesting Schur complement linear solve...')
        self.check_schur_solve('./Inputs/multi_cell_systems.yaml')


    def test_schur_solve_mass_loss(self):
        print('\nTesting Schur complement linear solve with mass loss...')
        self.check_schur_solve('./Inputs/multi_cell_mass_loss.yaml')


if __name__ == '__main__':
    unittest.main()
