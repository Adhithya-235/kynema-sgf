#ifndef TERRAINTSSFORCING_H
#define TERRAINTSSFORCING_H

#include <memory>

#include "src/equation_systems/icns/MomentumSource.H"
#include "src/core/SimTime.H"
#include "src/CFDSim.H"
#include "src/physics/TerrainDrag.H"
#include "src/physics/TerrainSurfaceLayer.H"
#include "src/physics/TerrainTSSGeometry.H"
#include "AMReX_GpuContainers.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf::pde::icns {

// Moved to src/physics/TerrainSurfaceLayer.H (shared with TerrainTSFForcing)
using terraindrag::tss_drag_coefficient;
using terraindrag::tss_stress_coefficients;
using terraindrag::TSSDragParams;
using terraindrag::TSSDragResult;
using terraindrag::TSSGroup;
using terraindrag::TSSLevelData;
using terraindrag::TSSShearModel;

/** Total-shear-stress forcing on x-z tilted terrain (CBS-IBM Stages A, B)
 *
 *  \ingroup icns_src
 *
 *  Per evaluation and level, computes for every terrain-fluid cell the
 *  geometry (A2-A7), the velocity at the reference point (B1, B2), its
 *  terrain-frame components (B3, B4) and the stress coefficients of its
 *  (i, k) group from the y-means (B5), and adds the wall-stress source
 *  (B6-B8) to src_term. The wall model is the nonlinear one (default) or
 *  Wei-Brasseur (shear_stress_type = weibrasseur, beta from ABL.wb_beta).
 *  With statistics = plane (flat terrain at ABL.wall_position, ABL physics)
 *  it does what ABLVelWallFunc does: on every level, the stress of each
 *  terrain-fluid cell is the wall model of ABL.wall_shear_stress_type with
 *  the wall function's plane MOData and the cell's own velocity.
 *  The sign of B8 is the constant tss_source_sign in the .cpp.
 *  B1-B5 are in terraindrag::TerrainSurfaceLayer. With TerrainTSFForcing
 *  listed in Temperature.source_terms (thermal mode, Phase 9), theta is
 *  sampled too, the surface layer is non-neutral (u* from MOData with the
 *  ABL surface condition, S5 lifted) and the evaluation is shared with
 *  TerrainTSFForcing through the cache of TerrainSurfaceLayer (Q34).
 *  Levels with no box in the terrain height band are skipped. Requires
 *  TerrainMirrorForcing (S7). With output_diagnostics = true the results are
 *  written to the terrain_tss_* fields (declared by TerrainDrag); with
 *  verbose > 0 the wall-clock time of each part is printed (T15).
 */
class TerrainTSSForcing : public MomentumSource::Register<TerrainTSSForcing>
{
public:
    static std::string identifier() { return "TerrainTSSForcing"; }

    explicit TerrainTSSForcing(const CFDSim& sim);

    ~TerrainTSSForcing() override;

    void operator()(
        int lev, FieldState fstate, amrex::MultiFab& src_term) const override;

    [[nodiscard]] const TSSLevelData& level_data(int lev) const;

    [[nodiscard]] const TSSDragParams& drag_params() const { return m_drag; }

    [[nodiscard]] const terraindrag::TSSThermalParams& thermal_params() const
    {
        return m_thermal;
    }

    [[nodiscard]] amrex::Real sampling_distance() const { return m_z1; }

private:
    [[nodiscard]] terraindrag::TSSComputeOptions compute_options() const;

    void write_groups(int lev, FieldState fstate) const;

    const SimTime& m_time;
    const amrex::AmrCore& m_mesh;
    const FieldRepo& m_repo;
    const Field& m_velocity;
    const terraindrag::TerrainDrag& m_terrain;
    //! B1-B5 and the thermal cache (owned by TerrainDrag)
    terraindrag::TerrainSurfaceLayer* m_layer{nullptr};

    //! Sampling distance z~_1
    amrex::Real m_z1{0.0_rt};
    TSSDragParams m_drag;
    //! statistics = plane: MOData and ABL.wall_position of the wall function
    const MOData* m_plane_mo{nullptr};
    amrex::Real m_plane_wall_pos{0.0_rt};
    //! active: TerrainTSFForcing listed (Phase 9)
    terraindrag::TSSThermalParams m_thermal;

    bool m_diagnostics{false};
    bool m_force_halo_copy{false};
    //! > 0: print the fallback count and the wall-clock times (T15)
    int m_verbose{0};
    //! Steps between lines of terrain_tss_groups.txt (0: off)
    int m_group_interval{0};

    //! Results per level (non-thermal; thermal results live in the cache)
    mutable amrex::Vector<TSSLevelData> m_level;
    mutable bool m_group_header_written{false};
};

} // namespace kynema_sgf::pde::icns

#endif /* TERRAINTSSFORCING_H */
