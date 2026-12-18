#ifndef TERRAINDRAG_H
#define TERRAINDRAG_H

#include <memory>

#include "src/core/Physics.H"
#include "src/core/Field.H"
#include "src/CFDSim.H"
#include "AMReX_GpuContainers.H"

namespace kynema_sgf::terraindrag {

class TerrainSurfaceLayer;

/** Terraindrag Flow physics
 *  \ingroup physics
 */

class TerrainDrag : public Physics::Register<TerrainDrag>
{
public:
    static std::string identifier() { return "TerrainDrag"; }

    explicit TerrainDrag(CFDSim& sim);

    ~TerrainDrag() override;

    void initialize_fields(int level, const amrex::Geometry& geom) override;

    void pre_init_actions() override {}

    void post_init_actions() override;

    void post_regrid_actions() override;

    void pre_advance_work() override;

    void post_advance_work() override {}

    //! Terrain Drag for waves

    void convert_waves_to_terrain_fields();

    [[nodiscard]] std::string wave_velocity_field_name() const
    {
        return m_wave_velocity_name;
    }

    [[nodiscard]] std::string wave_negative_elevation_name() const
    {
        return m_wave_negative_elevation_name;
    }

    //! Terrain height h_i of every x-column of level lev (device), indexed by
    //! i - Domain().smallEnd(0); identical on every rank
    [[nodiscard]] const amrex::Gpu::DeviceVector<amrex::Real>&
    terrain_column_height(int lev) const;

    //! Host copy of terrain_column_height
    [[nodiscard]] const amrex::Vector<amrex::Real>&
    terrain_column_height_host(int lev) const;

    //! Post-processing directory (created if needed), for terrain diagnostics
    //! written by source terms, which only hold a const CFDSim
    [[nodiscard]] std::string post_processing_directory() const;

    /** Sampling and surface layer shared by TerrainTSSForcing and
     *  TerrainTSFForcing, with the thermal cache (Q34); aborts unless
     *  TerrainTSSForcing is listed
     */
    [[nodiscard]] TerrainSurfaceLayer& surface_layer() const;

private:
    void check_column_level(int lev) const;

    CFDSim& m_sim;
    const FieldRepo& m_repo;
    const amrex::AmrCore& m_mesh;

    //! Blanking field for terrain or buildings
    IntField& m_terrain_blank;
    //! Terrain drag force term
    IntField& m_terrain_drag;

    //! Terrain file
    std::string m_terrain_file{"terrain.amrwind"};

    //! Roughness file
    std::string m_roughness_file{"terrain.roughness"};

    //! Terrain file samples from the last read
    amrex::Vector<amrex::Real> m_xterrain;
    amrex::Vector<amrex::Real> m_yterrain;
    amrex::Vector<amrex::Real> m_zterrain;

    //! Per-level terrain column heights h_i (device and host copies)
    amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real>> m_column_height;
    amrex::Vector<amrex::Vector<amrex::Real>> m_column_height_host;

    //! Source term that needs the step-A1 check after every column build
    //! (empty: no check)
    std::string m_column_check_caller;

    //! Optional step-A8 mirror flags output (terrain_mirror_flags)
    IntField* m_mirror_flags{nullptr};

    //! TerrainTSSForcing is listed: run its static geometry checks (A4, A7,
    //! B5a) after every column build and, optionally, fill its diagnostics
    bool m_tss_requested{false};
    bool m_tss_diagnostics{false};
    amrex::Real m_tss_sampling_distance{0.0_rt};

    //! TerrainTSFForcing.output_diagnostics: terrain_tsf_* fields declared
    bool m_tsf_diagnostics{false};

    //! Created when TerrainTSSForcing is listed
    std::unique_ptr<TerrainSurfaceLayer> m_surface_layer;

    //! Roughness fields
    amrex::Real m_uniform_z0{0.1_rt};
    Field& m_terrainz0;
    Field& m_terrain_height;
    Field& m_terrain_damping;

    //! Lateral Damping - X
    amrex::Real m_damp_east_slope{0.0_rt};
    amrex::Real m_damp_east_full{0.0_rt};
    amrex::Real m_horizontal_tau{20.0_rt};
    amrex::Real m_horizontal_abl_height{1e15_rt};
    amrex::Real m_horizontal_slope_end{1e30_rt};
    amrex::Real m_vertical_slope{0.0_rt};
    amrex::Real m_vertical_full{1e30_rt};
    //! Lateral Damping - (-X)
    amrex::Real m_damp_west_slope{0.0_rt};
    amrex::Real m_damp_west_full{0.0_rt};
    //! Lateral Damping - (-Y)
    amrex::Real m_damp_south_slope{0.0_rt};
    amrex::Real m_damp_south_full{0.0_rt};
    //! Lateral Damping - Y
    amrex::Real m_damp_north_slope{0.0_rt};
    amrex::Real m_damp_north_full{0.0_rt};

    //! Terrain Drag for waves
    bool m_terrain_is_waves{false};
    Field* m_wave_volume_fraction{nullptr};
    Field* m_wave_negative_elevation{nullptr};
    const std::string m_wave_volume_fraction_name{"ow_vof"};
    const std::string m_wave_negative_elevation_name{"ow_levelset"};
    const std::string m_wave_velocity_name{"ow_velocity"};
};
} // namespace kynema_sgf::terraindrag

#endif
