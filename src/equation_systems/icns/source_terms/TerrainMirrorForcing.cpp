#include "src/equation_systems/icns/source_terms/TerrainMirrorForcing.H"
#include "src/physics/TerrainColumn.H"
#include "AMReX_Gpu.H"
#include "AMReX_ParmParse.H"

namespace kynema_sgf::pde::icns {

namespace {
const terraindrag::TerrainDrag& get_terrain(const CFDSim& sim)
{
    if (!sim.physics_manager().contains(
            terraindrag::TerrainDrag::identifier())) {
        amrex::Abort(
            "TerrainMirrorForcing::TerrainMirrorForcing: TerrainDrag must be "
            "listed in incflo.physics");
    }
    return sim.physics_manager().get<terraindrag::TerrainDrag>();
}
} // namespace

TerrainMirrorForcing::TerrainMirrorForcing(const CFDSim& sim)
    : m_time(sim.time())
    , m_mesh(sim.mesh())
    , m_velocity(sim.repo().get_field("velocity"))
    , m_terrain(get_terrain(sim))
    , m_terrain_blank(sim.repo().get_int_field("terrain_blank"))
{
    const std::string where = "TerrainMirrorForcing::TerrainMirrorForcing: ";
    terraindrag::check_terrain_ibm_configuration("TerrainMirrorForcing");

    amrex::ParmParse pp(identifier());
    pp.query("forcing_time_factor", m_forcing_time_factor);
    pp.query("use_mirror_targets", m_use_mirror_targets);
    // Declared by TerrainDrag when output_mirror_targets = true
    if (sim.repo().field_exists("terrain_mirror_target")) {
        m_target = &sim.repo().get_field("terrain_mirror_target");
    }

    // Scope checks (S2, S4, S6) and the c_tau range (section 5)
    if (sim.physics_manager().contains("OceanWaves")) {
        amrex::Abort(
            where + "OceanWaves terrain is not supported (S6); remove "
                    "OceanWaves or use DragForcing");
    }
    const auto& geom = m_mesh.Geom(0);
    if (!geom.isPeriodic(1)) {
        amrex::Abort(
            where + "the domain must be periodic in y (S2); set "
                    "geometry.is_periodic = ? 1 ?");
    }
    if (geom.isPeriodic(2)) {
        amrex::Abort(
            where + "the domain must not be periodic in z; set "
                    "geometry.is_periodic = ? ? 0");
    }
    if (sim.has_mesh_mapping()) {
        amrex::Abort(where + "mesh mapping is not supported (S4)");
    }
    if (m_forcing_time_factor < 1.0_rt) {
        amrex::Abort(
            where + "TerrainMirrorForcing.forcing_time_factor = " +
            std::to_string(m_forcing_time_factor) + " must be >= 1");
    }

    // C4: the diffusive flux through terrain faces must be removed, which
    // only the tensor operator with face masking does
    amrex::ParmParse pp_diff("velocity_diffusion");
    bool use_tensor_op = true;
    bool mask_terrain_faces = false;
    pp_diff.query("use_tensor_operator", use_tensor_op);
    pp_diff.query("mask_terrain_faces", mask_terrain_faces);
    if (!use_tensor_op || !mask_terrain_faces) {
        amrex::Abort(
            where + "terrain-face viscosity masking is required (C4); set "
                    "velocity_diffusion.use_tensor_operator = true and "
                    "velocity_diffusion.mask_terrain_faces = true");
    }
}

TerrainMirrorForcing::~TerrainMirrorForcing() = default;

void TerrainMirrorForcing::operator()(
    const int lev, const FieldState fstate, amrex::MultiFab& src_term) const
{
    const auto& vel_arrs =
        m_velocity.state(field_impl::dof_state(fstate))(lev).const_arrays();
    const auto& blank_arrs = m_terrain_blank(lev).const_arrays();
    const auto& src_arrs = src_term.arrays();
    const auto col =
        terraindrag::make_terrain_column(m_terrain, m_mesh.Geom(lev), lev);
    const amrex::Real inv_tau =
        1.0_rt / (m_forcing_time_factor * m_time.delta_t());
    const bool use_mirror = m_use_mirror_targets;
    const bool store_target = (m_target != nullptr);
    const auto target_arrs = store_target
                                 ? (*m_target)(lev).arrays()
                                 : amrex::MultiArray4<amrex::Real>{};

    amrex::ParallelFor(
        src_term, amrex::IntVect(0), AMREX_SPACEDIM,
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) noexcept {
            const auto& vel = vel_arrs[nbx];
            amrex::Real target_n = 0.0_rt;
            if (use_mirror) {
                const int flags = col.mirror_flags(i, k);
                const bool m_up =
                    (flags & terraindrag::TerrainColumn::mirror_up) != 0;
                const bool m_w =
                    (flags & terraindrag::TerrainColumn::mirror_west) != 0;
                const bool m_e =
                    (flags & terraindrag::TerrainColumn::mirror_east) != 0;
                // Neighbour reads use unwrapped indices (periodic ghosts)
                if ((n == 2) && m_up) {
                    target_n = -vel(i, j, k + 1, 2);
                } else if ((n == 0) && m_e && !m_w) {
                    target_n = -vel(i + 1, j, k, 0);
                } else if ((n == 0) && m_w && !m_e) {
                    target_n = -vel(i - 1, j, k, 0);
                }
            }
            const amrex::Real vel_n = vel(i, j, k, n);
            const int blank = blank_arrs[nbx](i, j, k);
            src_arrs[nbx](i, j, k, n) -=
                (inv_tau * (vel_n - target_n) * blank);
            if (store_target) {
                target_arrs[nbx](i, j, k, n) = target_n * blank;
            }
        });
    amrex::Gpu::streamSynchronize();
}

} // namespace kynema_sgf::pde::icns
