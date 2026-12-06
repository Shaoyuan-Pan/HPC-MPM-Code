#pragma once

#include "module/bc.h"
#include <vector>

struct Grid;

/**
 * @brief Apply depth-two Anderson relaxation to the coupled interface field.
 *
 * Iteration 0 uses lambda1 = 0.5 and iteration 1 the one-term secant (as depth one). From iteration 2 both
 * residual differences are used; a nearly singular 2x2 system falls back to the one-term secant.
 * Initialize var_older to var_old so the first iterations carry no zero history.
 *
 * @param grid Grid of this rank (control-point offsets and overlap weights are used).
 * @param iteration Current block-coupling iteration index.
 * @param nodal_var Current nodal field values from the active sub-solver.
 * @param var_old Interface field from the preceding coupling iteration.
 * @param var_older Interface field from two coupling iterations earlier.
 * @param res_old Residual from the preceding coupling iteration.
 * @param res_older Residual from two coupling iterations earlier.
 * @param intf_bc Interface boundary data; its prescribed field is updated in place.
 */
void Anderson_relaxation_M2(const Grid &grid, int iteration, const std::vector<double> &nodal_var, std::vector<double> &var_old,
                            std::vector<double> &var_older, std::vector<double> &res_old, std::vector<double> &res_older,
                            BoundaryCondition &intf_bc);

/**
 * @brief Apply depth-one Anderson relaxation to the coupled interface field.
 *
 * @param grid Grid of this rank (control-point offsets and overlap weights are used).
 * @param iteration Current block-coupling iteration index.
 * @param var_old Interface field from the preceding coupling iteration.
 * @param nodal_var Current nodal field values from the active sub-solver.
 * @param res_old Residual from the preceding coupling iteration.
 * @param intf_bc Interface boundary data; its prescribed field is updated in place.
 */
void Anderson_relaxation_M1(const Grid &grid, int iteration, std::vector<double> &var_old, const std::vector<double> &nodal_var,
                            std::vector<double> &res_old, BoundaryCondition &intf_bc);

/**
 * @brief Apply Aitken dynamic relaxation to the coupled interface field.
 *
 * @param grid Grid of this rank (control-point offsets and overlap weights are used).
 * @param iteration Current block-coupling iteration index.
 * @param relax_coef Relaxation coefficient, updated from the residual history.
 * @param nodal_var Current nodal field values from the active sub-solver.
 * @param res_old Residual from the preceding coupling iteration.
 * @param intf_bc Interface boundary data; its prescribed field is updated in place.
 */
void Aitken_relaxation(const Grid &grid, int iteration, double &relax_coef, const std::vector<double> &nodal_var, std::vector<double> &res_old,
                       BoundaryCondition &intf_bc);
