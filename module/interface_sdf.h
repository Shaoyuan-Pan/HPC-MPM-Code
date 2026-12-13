#pragma once

#include <array>
#include <vector>

struct Grid;

namespace interface_geometry {

/**
 * @brief Query and project onto the current solid phi=0.5 interface.
 * @note Uses the rank-local background mesh and synchronized control-point coefficients.
 */
class InterfaceSDF {
  public:
    /**
     * @brief Store the solid phase coefficients in rank-local control-point order.
     * @param grid Grid of this rank the coefficients live on; must outlive this object.
     * @param solid_phi Final solid volume fractions, indexed with x varying fastest.
     */
    InterfaceSDF(const Grid &grid, std::vector<double> solid_phi);

    /**
     * @brief Evaluate the original phase field and its physical spatial gradient.
     * @param point Physical query position.
     * @param gradient Receives the phase gradient [1/m].
     * @return Solid volume fraction; zero outside this rank and NaN for nonfinite coordinates.
     */
    double Evaluate(const std::array<double, 3> &point, std::array<double, 3> &gradient) const;

    /**
     * @brief Push a centre along the normal to a clearance outside the phi=0.5 level set.
     * @param point Final fluid centre before geometric correction.
     * @param clearance Required distance outside phi=0.5 (half the fluid particle spacing) [m].
     * @param pushed_point Receives the corrected position clipped to the global mesh.
     * @return Whether a centre closer than the clearance, with a usable phase gradient, was moved.
     * @note The distance is the linearized (phi - 0.5) / |grad phi|. Each step is capped at one
     *       cell and the depth is re-evaluated, at most 20 steps, because deep inside the solid
     *       the gradient vanishes and the linearized distance overshoots. A depth within one cell
     *       takes a single uncapped step; curvature leaves a small residual.
     */
    bool PushOutPoint(const std::array<double, 3> &point, double clearance, std::array<double, 3> &pushed_point) const;

  private:
    const Grid &grid_;              // rank grid of the coefficients
    std::vector<double> solid_phi_; // solid phase coefficients
};

} // namespace interface_geometry
