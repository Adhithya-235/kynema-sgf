#ifndef TERRAINLEAKAGE_H
#define TERRAINLEAKAGE_H

#include <memory>
#include <string>

#include "src/CFDSim.H"
#include "src/core/Field.H"
#include "AMReX_REAL.H"

namespace kynema_sgf::terraindrag {

class TerrainDrag;

//! Sums over the terrain faces of one level (each face has one fluid side)
struct TerrainLeakageSums
{
    //! Number of z-faces with solid below and fluid above
    amrex::Real n_z{0};
    //! Sum of w_mac^2 on those faces
    amrex::Real sum_wf2{0};
    //! Sum of w^2 at the cell centre of the fluid side
    amrex::Real sum_wc2{0};
    //! Number of x-faces with solid on one side and fluid on the other
    amrex::Real n_x{0};
    //! Sum of u_mac^2 on those faces
    amrex::Real sum_uf2{0};
    //! Sum of u^2 at the cell centre of the fluid side
    amrex::Real sum_uc2{0};
    //! Net volume flux from fluid into terrain
    amrex::Real net_flux{0};
    //! Sum of |volume flux| through terrain faces
    amrex::Real abs_flux{0};
};

/** T8 diagnostic: MAC velocity through terrain faces before and after the
 *  MAC projection
 *
 *  Enabled only when TerrainMirrorForcing is listed in ICNS.source_terms and
 *  TerrainMirrorForcing.leakage_diagnostic = true. Appends one line per
 *  (step, stage, level) to <post_processing_directory>/terrain_leakage.txt.
 *  Solid/fluid follow the terrain column rules (TerrainColumn).
 */
class TerrainLeakage
{
public:
    //! Returns nullptr if the diagnostic is not enabled
    static std::unique_ptr<TerrainLeakage> create_if_enabled(CFDSim& sim);

    TerrainLeakage(CFDSim& sim, int interval);

    //! Terrain-face sums on level lev, summed over all ranks
    [[nodiscard]] TerrainLeakageSums
    compute(int lev, const Field& velocity) const;

    //! Compute and write all levels if the step matches the interval
    void operator()(
        const Field& velocity, FieldState fstate, const std::string& stage);

private:
    CFDSim& m_sim;
    const TerrainDrag& m_terrain;
    const Field& m_u_mac;
    const Field& m_w_mac;
    int m_interval{1};
    bool m_header_written{false};
};

} // namespace kynema_sgf::terraindrag

#endif /* TERRAINLEAKAGE_H */
