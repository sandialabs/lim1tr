########################################################################################
#                                                                                      #
#  Copyright 2021 National Technology & Engineering Solutions of Sandia, LLC (NTESS).  #
#  Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains    #
#  certain rights in this software.                                                    #
#                                                                                      #
#  This software is released under the license detailed in the file, LICENSE.          #
#                                                                                      #
########################################################################################

class reaction_layer:
    def __init__(self, bounds, offset, n_tot):
        '''Node bounds of a reacting cell and the offset of its
        nodes within the species blocks of the state'''
        self.bounds = bounds
        self.n_tot = n_tot
        self.my_n = bounds[1] - bounds[0]
        self.offset = 1*offset
