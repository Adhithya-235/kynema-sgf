#include "src/physics/TerrainDrag.H"
#include "src/physics/TerrainColumn.H"
#include "src/physics/TerrainSurfaceLayer.H"
#include "src/physics/TerrainTSSGeometry.H"
#include "src/CFDSim.H"
#include "AMReX_iMultiFab.H"
#include "AMReX_MultiFabUtil.H"
#include "AMReX_ParmParse.H"
#include "AMReX_ParReduce.H"
#include "src/utilities/trig_ops.H"
#include "src/utilities/IOManager.H"
#include "src/utilities/io_utils.H"
#include "src/utilities/linear_interpolation.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf::terraindrag {

namespace {} // namespace

TerrainDrag::TerrainDrag(CFDSim& sim)
    : m_sim(sim)
    , m_repo(sim.repo())
    , m_mesh(sim.mesh())
    , m_terrain_blank(sim.repo().declare_int_field("terrain_blank", 1, 1, 1))
    , m_terrain_drag(sim.repo().declare_int_field("terrain_drag", 1, 1, 1))
    , m_terrainz0(sim.repo().declare_field("terrainz0", 1, 1, 1))
    , m_terrain_height(sim.repo().declare_field("terrain_height", 1, 1, 1))
    , m_terrain_damping(sim.repo().declare_field("terrain_damping", 1, 1, 1))
{

    m_terrain_is_waves = sim.physics_manager().contains("OceanWaves") &&
                         !sim.repo().field_exists("vof");

    if (!m_terrain_is_waves) {
        amrex::ParmParse pp(identifier());
        pp.query("terrain_file", m_terrain_file);
        pp.query("roughness_file", m_roughness_file);
        pp.query("uniform_roughness", m_uniform_z0);
        if (pp.contains("uniform_roughness") && pp.contains("roughness_file")) {
            amrex::Print()
                << "Warning: Both uniform_roughness and roughness_file are "
                   "specified. Roughness file values will override uniform "
                   "roughness provided.\n";
        }
    } else {
        m_wave_volume_fraction = &m_repo.get_field(m_wave_volume_fraction_name);
        m_wave_negative_elevation =
            &m_repo.get_field(m_wave_negative_elevation_name);
    }

    m_sim.io_manager().register_output_int_var("terrain_drag");
    m_sim.io_manager().register_output_int_var("terrain_blank");
    m_sim.io_manager().register_io_var("terrainz0");
    m_sim.io_manager().register_io_var("terrain_height");
    m_sim.io_manager().register_io_var("terrain_damping");

    m_terrain_blank.setVal(0);
    m_terrain_drag.setVal(0);
    m_terrain_damping.setVal(0);
    m_terrainz0.set_default_fillpatch_bc(m_sim.time());
    m_terrain_height.set_default_fillpatch_bc(m_sim.time());
    m_terrain_damping.set_default_fillpatch_bc(m_sim.time());
    amrex::ParmParse pp(identifier());
    pp.query("damp_east_slope", m_damp_east_slope);
    pp.query("damp_east_full", m_damp_east_full);
    pp.query("damp_west_slope", m_damp_west_slope);
    pp.query("damp_west_full", m_damp_west_full);
    pp.query("damp_north_slope", m_damp_north_slope);
    pp.query("damp_north_full", m_damp_north_full);
    pp.query("damp_south_slope", m_damp_south_slope);
    pp.query("damp_south_full", m_damp_south_full);
    pp.query("horizontal_time_scale", m_horizontal_tau);
    pp.query("horizontal_abl_height", m_horizontal_abl_height);
    pp.query("horizontal_slope_end", m_horizontal_slope_end);
    pp.query("vertical_slope", m_vertical_slope);
    pp.query("vertical_full", m_vertical_full);

    m_column_height.resize(m_mesh.maxLevel() + 1);
    m_column_height_host.resize(m_mesh.maxLevel() + 1);

    // Consumers of the column array: run the step-A1 check after every
    // column build, and optionally output the step-A8 mirror flags, the
    // TerrainMirrorForcing targets and the TerrainTSSForcing diagnostics.
    // These fields are declared here because plot variables are resolved
    // before the source terms are constructed.
    const bool mirror_requested =
        icns_source_term_requested("TerrainMirrorForcing");
    m_tss_requested = icns_source_term_requested("TerrainTSSForcing");
    if (mirror_requested) {
        m_column_check_caller = "TerrainMirrorForcing";
    }
    if (m_tss_requested) {
        m_column_check_caller += m_column_check_caller.empty()
                                     ? "TerrainTSSForcing"
                                     : "/TerrainTSSForcing";
        m_tss_sampling_distance = read_tss_sampling_distance();
        amrex::ParmParse pp_tss("TerrainTSSForcing");
        pp_tss.query("output_diagnostics", m_tss_diagnostics);
        if (m_tss_diagnostics) {
            declare_tss_fields(m_sim);
        }
        m_surface_layer = std::make_unique<TerrainSurfaceLayer>(sim, *this);
    }
    if (temperature_source_term_requested("TerrainTSFForcing")) {
        amrex::ParmParse pp_tsf("TerrainTSFForcing");
        pp_tsf.query("output_diagnostics", m_tsf_diagnostics);
        if (m_tsf_diagnostics) {
            declare_tsf_fields(m_sim);
        }
    }
    if (mirror_requested) {
        bool output_flags = false;
        amrex::ParmParse pp_mirror("TerrainMirrorForcing");
        pp_mirror.query("output_mirror_flags", output_flags);
        if (output_flags) {
            m_mirror_flags =
                &sim.repo().declare_int_field("terrain_mirror_flags", 1, 0, 1);
            m_mirror_flags->setVal(0);
            m_sim.io_manager().register_output_int_var("terrain_mirror_flags");
        }
        bool output_targets = false;
        pp_mirror.query("output_mirror_targets", output_targets);
        if (output_targets) {
            // Filled by TerrainMirrorForcing each time it is evaluated
            auto& target = sim.repo().declare_field(
                "terrain_mirror_target", AMREX_SPACEDIM, 0, 1);
            target.setVal(0.0_rt);
            m_sim.io_manager().register_output_var("terrain_mirror_target");
        }
    }
}

std::string TerrainDrag::post_processing_directory() const
{
    return m_sim.io_manager().post_processing_directory();
}

TerrainDrag::~TerrainDrag() = default;

TerrainSurfaceLayer& TerrainDrag::surface_layer() const
{
    if (!m_surface_layer) {
        amrex::Abort(
            "TerrainDrag::surface_layer: TerrainTSSForcing must be listed in "
            "ICNS.source_terms");
    }
    return *m_surface_layer;
}

void TerrainDrag::initialize_fields(int level, const amrex::Geometry& geom)
{
    if (m_terrain_is_waves) {
        return;
    }

    BL_PROFILE("kynema-sgf::" + this->identifier() + "::initialize_fields");

    //! Reading the Terrain Coordinates from  file
    amrex::Vector<amrex::Real> xterrain;
    amrex::Vector<amrex::Real> yterrain;
    amrex::Vector<amrex::Real> zterrain;
    ioutils::read_flat_grid_file(m_terrain_file, xterrain, yterrain, zterrain);

    // No checks for the file as it is optional currently
    amrex::Vector<amrex::Real> xrough;
    amrex::Vector<amrex::Real> yrough;
    amrex::Vector<amrex::Real> z0rough;
    std::ifstream file(m_roughness_file, std::ios::in);
    if (file.good()) {
        ioutils::read_flat_grid_file(m_roughness_file, xrough, yrough, z0rough);
    }
    file.close();

    const auto& dx = geom.CellSizeArray();
    const auto& prob_lo = geom.ProbLoArray();
    const auto& prob_hi = geom.ProbHiArray();
    auto& blanking = m_terrain_blank(level);
    auto& terrainz0 = m_terrainz0(level);
    auto& terrain_height = m_terrain_height(level);
    auto& drag = m_terrain_drag(level);
    auto& damping = m_terrain_damping(level);
    const auto xterrain_size = xterrain.size();
    const auto yterrain_size = yterrain.size();
    const auto zterrain_size = zterrain.size();
    amrex::Gpu::DeviceVector<amrex::Real> d_xterrain(xterrain_size);
    amrex::Gpu::DeviceVector<amrex::Real> d_yterrain(yterrain_size);
    amrex::Gpu::DeviceVector<amrex::Real> d_zterrain(zterrain_size);
    amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, xterrain.begin(), xterrain.end(),
        d_xterrain.begin());
    amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, yterrain.begin(), yterrain.end(),
        d_yterrain.begin());
    amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, zterrain.begin(), zterrain.end(),
        d_zterrain.begin());
    const auto* xterrain_ptr = d_xterrain.data();
    const auto* yterrain_ptr = d_yterrain.data();
    const auto* zterrain_ptr = d_zterrain.data();
    // Copy Roughness to gpu
    const auto xrough_size = xrough.size();
    const auto yrough_size = yrough.size();
    const auto z0rough_size = z0rough.size();
    amrex::Gpu::DeviceVector<amrex::Real> d_xrough(xrough_size);
    amrex::Gpu::DeviceVector<amrex::Real> d_yrough(yrough_size);
    amrex::Gpu::DeviceVector<amrex::Real> d_z0rough(z0rough_size);
    amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, xrough.begin(), xrough.end(),
        d_xrough.begin());
    amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, yrough.begin(), yrough.end(),
        d_yrough.begin());
    amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, z0rough.begin(), z0rough.end(),
        d_z0rough.begin());
    const auto* xrough_ptr = d_xrough.data();
    const auto* yrough_ptr = d_yrough.data();
    const auto* z0rough_ptr = d_z0rough.data();
    auto levelBlanking = blanking.arrays();
    auto levelDrag = drag.arrays();
    auto levelz0 = terrainz0.arrays();
    auto levelheight = terrain_height.arrays();
    auto levelDamping = damping.arrays();

    const auto uniform_z0 = m_uniform_z0;
    amrex::ParallelFor(
        blanking, m_terrain_blank.num_grow(),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
            const amrex::Real x = prob_lo[0] + ((i + 0.5_rt) * dx[0]);
            const amrex::Real y = prob_lo[1] + ((j + 0.5_rt) * dx[1]);
            const amrex::Real z = prob_lo[2] + ((k + 0.5_rt) * dx[2]);
            const amrex::Real terrainHt = interp::bilinear(
                xterrain_ptr, xterrain_ptr + xterrain_size, yterrain_ptr,
                yterrain_ptr + yterrain_size, zterrain_ptr, x, y);
            levelBlanking[nbx](i, j, k, 0) = static_cast<int>(z <= terrainHt);
            levelheight[nbx](i, j, k, 0) = terrainHt;

            if (xrough_size > 0) {
                levelz0[nbx](i, j, k, 0) = interp::bilinear(
                    xrough_ptr, xrough_ptr + xrough_size, yrough_ptr,
                    yrough_ptr + yrough_size, z0rough_ptr, x, y);
            } else {
                levelz0[nbx](i, j, k, 0) = uniform_z0;
            }
        });
    amrex::Gpu::streamSynchronize();
    amrex::ParallelFor(
        blanking, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
            if ((levelBlanking[nbx](i, j, k, 0) == 0) && (k > 0) &&
                (levelBlanking[nbx](i, j, k - 1, 0) == 1)) {
                levelDrag[nbx](i, j, k, 0) = 1;
            } else if (
                (levelBlanking[nbx](i, j, k, 0) == 0) &&
                (levelBlanking[nbx](i, j, k + 1, 0) == 1)) {
                levelDrag[nbx](i, j, k, 0) = -1;
            } else {
                levelDrag[nbx](i, j, k, 0) = 0;
            }
        });
    amrex::Gpu::streamSynchronize();

    // Terrain height of every x-column of the level domain (step A1), with the
    // same device call and x position as terrain_height, at the first y-row
    {
        const auto& domain = geom.Domain();
        const int nx = domain.length(0);
        const int ilo = domain.smallEnd(0);
        const amrex::Real y0 =
            prob_lo[1] + ((domain.smallEnd(1) + 0.5_rt) * dx[1]);
        auto& column = m_column_height[level];
        column.resize(nx);
        auto* column_ptr = column.data();
        amrex::ParallelFor(nx, [=] AMREX_GPU_DEVICE(int n) {
            const amrex::Real x = prob_lo[0] + (((ilo + n) + 0.5_rt) * dx[0]);
            column_ptr[n] = interp::bilinear(
                xterrain_ptr, xterrain_ptr + xterrain_size, yterrain_ptr,
                yterrain_ptr + yterrain_size, zterrain_ptr, x, y0);
        });
        auto& column_host = m_column_height_host[level];
        column_host.resize(nx);
        amrex::Gpu::copy(
            amrex::Gpu::deviceToHost, column.begin(), column.end(),
            column_host.begin());
        amrex::Gpu::streamSynchronize();
    }
    m_xterrain = std::move(xterrain);
    m_yterrain = std::move(yterrain);
    m_zterrain = std::move(zterrain);

    if (!m_column_check_caller.empty()) {
        check_terrain_column(m_repo, *this, level, m_column_check_caller);
        if (m_mirror_flags != nullptr) {
            fill_mirror_flags(*this, geom, level, *m_mirror_flags);
        }
    }
    if (m_tss_requested) {
        check_tss_geometry(
            *this, geom, level, m_tss_sampling_distance,
            m_mesh.boxArray(level));
        if (m_tss_diagnostics) {
            fill_tss_geometry(
                *this, geom, level, m_tss_sampling_distance, m_repo);
        }
    }
    if (m_tsf_diagnostics) {
        zero_tsf_fields(m_repo, level);
    }

    // Lateral East
    const amrex::Real horizontal_tau = m_horizontal_tau;
    const amrex::Real horizontal_abl_height = m_horizontal_abl_height;
    const amrex::Real z_sloped = m_horizontal_slope_end;
    const amrex::Real vertical_slope = m_vertical_slope;
    const amrex::Real vertical_full = m_vertical_full;
    const amrex::Real damping_east_start =
        prob_hi[0] - (m_damp_east_full + m_damp_east_slope);
    const amrex::Real damping_east_end = prob_hi[0] - m_damp_east_full;
    // West
    const amrex::Real damping_west_start =
        prob_lo[0] + (m_damp_west_full + m_damp_west_slope);
    const amrex::Real damping_west_end = prob_lo[0] + m_damp_west_full;
    // North
    const amrex::Real damping_north_start =
        prob_hi[1] - (m_damp_north_full + m_damp_north_slope);
    const amrex::Real damping_north_end = prob_hi[1] - m_damp_north_full;
    // South
    const amrex::Real damping_south_start =
        prob_lo[1] + (m_damp_south_full + m_damp_south_slope);
    const amrex::Real damping_south_end = prob_lo[1] + m_damp_south_full;
    amrex::ParallelFor(
        damping, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
            amrex::Real horizontal_coeff_east = 0.0_rt;
            amrex::Real horizontal_coeff_north = 0.0_rt;
            amrex::Real horizontal_coeff_west = 0.0_rt;
            amrex::Real horizontal_coeff_south = 0.0_rt;
            amrex::Real vertical_coeff = 0.0_rt;
            const amrex::Real x = prob_lo[0] + ((i + 0.5_rt) * dx[0]);
            const amrex::Real y = prob_lo[1] + ((j + 0.5_rt) * dx[1]);
            const amrex::Real z = prob_lo[2] + ((k + 0.5_rt) * dx[2]);
            if (x < damping_east_start) {
                horizontal_coeff_east = 0.0_rt;
            } else if (x >= damping_east_end) {
                horizontal_coeff_east = 1.0_rt;
            } else {
                const amrex::Real term = std::sin(
                    std::numbers::pi_v<amrex::Real> * 0.5_rt *
                    (x - damping_east_start) /
                    (damping_east_end - damping_east_start));
                horizontal_coeff_east = term * term;
            }
            if (x > damping_west_start) {
                horizontal_coeff_west = 0.0_rt;
            } else if (x <= damping_west_end) {
                horizontal_coeff_west = 1.0_rt;
            } else {
                const amrex::Real term = std::sin(
                    std::numbers::pi_v<amrex::Real> * 0.5_rt *
                    (x - damping_west_start) /
                    (damping_west_end - damping_west_start));
                horizontal_coeff_west = term * term;
            }
            if (y < damping_north_start) {
                horizontal_coeff_north = 0.0_rt;
            } else if (y >= damping_north_end) {
                horizontal_coeff_north = 1.0_rt;
            } else {
                const amrex::Real term = std::sin(
                    std::numbers::pi_v<amrex::Real> * 0.5_rt *
                    (y - damping_north_start) /
                    (damping_north_end - damping_north_start));
                horizontal_coeff_north = term * term;
            }
            if (y > damping_south_start) {
                horizontal_coeff_south = 0.0_rt;
            } else if (y <= damping_south_end) {
                horizontal_coeff_south = 1.0_rt;
            } else {
                const amrex::Real term = std::sin(
                    std::numbers::pi_v<amrex::Real> * 0.5_rt *
                    (y - damping_south_start) /
                    (damping_south_end - damping_south_start));
                horizontal_coeff_south = term * term;
            }
            if (z <= horizontal_abl_height) {
                vertical_coeff = 0.0_rt;
            } else if (z > z_sloped) {
                vertical_coeff = 1.0_rt;
            } else {
                const amrex::Real term = std::sin(
                    std::numbers::pi_v<amrex::Real> * 0.5_rt *
                    (z - horizontal_abl_height) /
                    (z_sloped - horizontal_abl_height));
                vertical_coeff = term * term;
            }
            levelDamping[nbx](i, j, k, 0) =
                vertical_coeff *
                (horizontal_coeff_east + horizontal_coeff_north +
                 horizontal_coeff_west + horizontal_coeff_south);
            //! Add the full vertical
            if (z <= vertical_slope) {
                vertical_coeff = 0.0_rt;
            } else if (z > vertical_full) {
                vertical_coeff = 1.0_rt;
            } else {
                const amrex::Real term = std::sin(
                    std::numbers::pi_v<amrex::Real> * 0.5_rt *
                    (z - vertical_slope) /
                    (vertical_full - vertical_slope + 1e-15_rt));
                vertical_coeff = term * term;
            }
            levelDamping[nbx](i, j, k, 0) =
                amrex::min<amrex::Real>(
                    vertical_coeff + levelDamping[nbx](i, j, k, 0), 1.0_rt) /
                horizontal_tau;
        });
}

void TerrainDrag::post_init_actions()
{
    if (!m_terrain_is_waves) {
        return;
    }
    BL_PROFILE("kynema-sgf::" + this->identifier() + "::post_init_actions");
    convert_waves_to_terrain_fields();
}

void TerrainDrag::pre_advance_work()
{
    if (!m_terrain_is_waves) {
        return;
    }
    BL_PROFILE("kynema-sgf::" + this->identifier() + "::pre_advance_work");
    convert_waves_to_terrain_fields();
}

void TerrainDrag::post_regrid_actions()
{
    if (m_surface_layer) {
        m_surface_layer->invalidate();
    }
    if (m_terrain_is_waves) {
        convert_waves_to_terrain_fields();
    } else {
        const int nlevels = m_sim.repo().num_active_levels();
        for (int lev = 0; lev < nlevels; ++lev) {
            initialize_fields(lev, m_sim.repo().mesh().Geom(lev));
        }
    }
}

void TerrainDrag::convert_waves_to_terrain_fields()
{
    const int nlevels = m_sim.repo().num_active_levels();
    // Uniform, low roughness for waves
    m_terrainz0.setVal(1.0e-4_rt);
    for (int level = 0; level < nlevels; ++level) {
        const auto geom = m_sim.repo().mesh().Geom(level);
        const auto& dx = geom.CellSizeArray();
        const auto& prob_lo = geom.ProbLoArray();
        auto& blanking = m_terrain_blank(level);
        auto& terrain_height = m_terrain_height(level);
        auto& drag = m_terrain_drag(level);

        auto levelBlanking = blanking.arrays();
        auto levelDrag = drag.arrays();
        auto levelHeight = terrain_height.arrays();

        const auto negative_wave_elevation =
            (*m_wave_negative_elevation)(level).const_arrays();
        const auto wave_vol_frac =
            (*m_wave_volume_fraction)(level).const_arrays();

        // Get terrain blanking from ocean waves fields
        amrex::ParallelFor(
            blanking, m_terrain_blank.num_grow(),
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
                const amrex::Real z = prob_lo[2] + ((k + 0.5_rt) * dx[2]);
                levelBlanking[nbx](i, j, k, 0) = static_cast<int>(
                    (wave_vol_frac[nbx](i, j, k) >= 0.5_rt) &&
                    (z > prob_lo[2]));
                levelHeight[nbx](i, j, k, 0) =
                    -negative_wave_elevation[nbx](i, j, k);
            });
        amrex::ParallelFor(
            blanking, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
                if ((levelBlanking[nbx](i, j, k, 0) == 0) && (k > 0) &&
                    (levelBlanking[nbx](i, j, k - 1, 0) == 1)) {
                    levelDrag[nbx](i, j, k, 0) = 1;
                } else {
                    levelDrag[nbx](i, j, k, 0) = 0;
                }
            });
    }
}

void TerrainDrag::check_column_level(const int lev) const
{
    if ((lev < 0) || (lev >= static_cast<int>(m_column_height.size())) ||
        m_column_height[lev].empty()) {
        amrex::Abort(
            "TerrainDrag::terrain_column_height (step A1): column array for "
            "level " +
            std::to_string(lev) +
            " not built (level out of range, or terrain from OceanWaves)");
    }
}

const amrex::Gpu::DeviceVector<amrex::Real>&
TerrainDrag::terrain_column_height(const int lev) const
{
    check_column_level(lev);
    return m_column_height[lev];
}

const amrex::Vector<amrex::Real>&
TerrainDrag::terrain_column_height_host(const int lev) const
{
    check_column_level(lev);
    return m_column_height_host[lev];
}

} // namespace kynema_sgf::terraindrag
