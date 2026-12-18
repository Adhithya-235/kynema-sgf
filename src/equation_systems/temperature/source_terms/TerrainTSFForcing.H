#ifndef TERRAINTSFFORCING_H
#define TERRAINTSFFORCING_H

#include <string>

#include "src/equation_systems/temperature/TemperatureSource.H"
#include "src/core/SimTime.H"
#include "src/CFDSim.H"
#include "src/physics/TerrainDrag.H"
#include "src/physics/TerrainSurfaceLayer.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf::pde::temperature {

/** Total surface temperature flux on x-z tilted terrain (CBS-IBM Phase 9)
 *
 *  \ingroup temp_src
 *
 *  In every terrain-fluid cell, adds
 *  S = sign * calc_theta(q_M, theta_M) * (n_H / dz + n_V / dx)   (D4, D5)
 *  with calc_theta the temperature model of the nonlinear / Wei-Brasseur
 *  wall model (ShearStressNonlinear) of the cell's (i, k) group. calc_theta
 *  is the wall-gradient value -F_tot (M23), so tsf_source_sign = -1 in the
 *  .cpp. q_M, theta_M and the group surface layer (u*, L, Theta0 / Q0) come
 *  from terraindrag::TerrainSurfaceLayer, shared with TerrainTSSForcing
 *  through its cache (Q34). Requires TerrainSolidTempForcing,
 *  TerrainTSSForcing, TerrainMirrorForcing and
 *  temperature_diffusion.mask_terrain_faces (S8). With output_diagnostics
 *  the terrain_tsf_* fields are written; group_output_interval > 0 writes
 *  terrain_tsf_groups.txt.
 */
class TerrainTSFForcing : public TemperatureSource::Register<TerrainTSFForcing>
{
public:
    static std::string identifier() { return "TerrainTSFForcing"; }

    explicit TerrainTSFForcing(const CFDSim& sim);

    ~TerrainTSFForcing() override;

    void operator()(
        int lev, FieldState fstate, amrex::MultiFab& src_term) const override;

    //! Results of the last (shared) evaluation on level lev
    [[nodiscard]] const terraindrag::TSSLevelData& level_data(int lev) const;

    [[nodiscard]] const terraindrag::TSSComputeOptions& options() const
    {
        return m_opt;
    }

private:
    void write_groups(int lev, FieldState fstate) const;

    const SimTime& m_time;
    const amrex::AmrCore& m_mesh;
    const FieldRepo& m_repo;
    const terraindrag::TerrainDrag& m_terrain;
    //! B1-B5, D1-D3 and the cache (owned by TerrainDrag)
    terraindrag::TerrainSurfaceLayer* m_layer{nullptr};

    terraindrag::TSSComputeOptions m_opt;

    bool m_diagnostics{false};
    //! > 0: print the wall-clock times
    int m_verbose{0};
    //! Steps between lines of terrain_tsf_groups.txt (0: off)
    int m_group_interval{0};
    mutable bool m_group_header_written{false};
};

} // namespace kynema_sgf::pde::temperature

#endif /* TERRAINTSFFORCING_H */
