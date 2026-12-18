#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <string>

#include "src/equation_systems/icns/source_terms/TerrainTSSForcing.H"
#include "src/core/FieldUtils.H"
#include "src/physics/TerrainColumn.H"
#include "src/utilities/YLineSums.H"
#include "AMReX_Gpu.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"

namespace kynema_sgf::pde::icns {

namespace {
const terraindrag::TerrainDrag& get_terrain(const CFDSim& sim)
{
    if (!sim.physics_manager().contains(
            terraindrag::TerrainDrag::identifier())) {
        amrex::Abort(
            "TerrainTSSForcing::TerrainTSSForcing: TerrainDrag must be listed "
            "in incflo.physics");
    }
    return sim.physics_manager().get<terraindrag::TerrainDrag>();
}

// §7 B8 sign: -1 makes the source oppose the near-wall flow (M18).
// The method document's eq. 20 has +1; change here if the author confirms it.
constexpr amrex::Real tss_source_sign = -1.0_rt;
} // namespace

TerrainTSSForcing::TerrainTSSForcing(const CFDSim& sim)
    : m_time(sim.time())
    , m_mesh(sim.mesh())
    , m_repo(sim.repo())
    , m_velocity(sim.repo().get_field("velocity"))
    , m_terrain(get_terrain(sim))
    , m_z1(terraindrag::read_tss_sampling_distance())
{
    const std::string where = "TerrainTSSForcing::TerrainTSSForcing: ";
    terraindrag::check_terrain_ibm_configuration(identifier());

    {
        amrex::ParmParse pp(identifier());
        pp.query("output_diagnostics", m_diagnostics);
        pp.query("force_halo_copy", m_force_halo_copy);
        pp.query("verbose", m_verbose);
        pp.query("group_output_interval", m_group_interval);
    }
    if (m_group_interval < 0) {
        amrex::Abort(
            where + "TerrainTSSForcing.group_output_interval = " +
            std::to_string(m_group_interval) + " must be >= 0");
    }

    m_drag = terraindrag::read_tss_drag_params(where, true);
    {
        terraindrag::TSSComputeOptions opt;
        opt.drag = m_drag;
        terraindrag::set_tss_plane_statistics(sim, where, opt);
        m_plane_mo = opt.plane_mo;
        m_plane_wall_pos = opt.plane_wall_pos;
    }

    // Phase 9: non-neutral surface layer shared with TerrainTSFForcing
    if (terraindrag::temperature_source_term_requested("TerrainTSFForcing")) {
        terraindrag::check_terrain_tsf_configuration(identifier());
        m_thermal = terraindrag::read_tss_thermal_params(sim, where);
    }

    // Scope checks (S2, S4, S6)
    terraindrag::check_tss_scope(sim, where);
    if (m_diagnostics &&
        !sim.repo().field_exists(terraindrag::tss_fields::velocity)) {
        amrex::Abort(
            where + "diagnostic fields missing; TerrainDrag must be "
                    "constructed with TerrainTSSForcing in ICNS.source_terms");
    }

    m_layer = &m_terrain.surface_layer();
    m_level.resize(m_mesh.maxLevel() + 1);
}

TerrainTSSForcing::~TerrainTSSForcing() = default;

const TSSLevelData& TerrainTSSForcing::level_data(const int lev) const
{
    return m_thermal.active ? m_layer->cached_level(lev) : m_level[lev];
}

terraindrag::TSSComputeOptions TerrainTSSForcing::compute_options() const
{
    terraindrag::TSSComputeOptions opt;
    opt.z1 = m_z1;
    opt.drag = m_drag;
    opt.thermal = m_thermal;
    opt.force_halo_copy = m_force_halo_copy;
    opt.tss_diagnostics = m_diagnostics;
    opt.plane_mo = m_plane_mo;
    opt.plane_wall_pos = m_plane_wall_pos;
    return opt;
}

void TerrainTSSForcing::operator()(
    const int lev, const FieldState fstate, amrex::MultiFab& src_term) const
{
    BL_PROFILE("kynema-sgf::TerrainTSSForcing");
    namespace tf = terraindrag::tss_fields;
    namespace qc = terraindrag::tss_qc;
    namespace part = terraindrag::tss_part;
    terraindrag::TSSPartTimer timer(m_verbose > 0);

    // B1-B5 (thermal: D1-D3 through the shared cache, Q34)
    const auto opt = compute_options();
    TSSLevelData* dp = nullptr;
    if (m_thermal.active) {
        dp = &m_layer->cached(lev, fstate, opt, timer);
    } else {
        dp = &m_level[lev];
        m_layer->compute(lev, fstate, opt, *dp, timer);
    }
    auto& data = *dp;
    if (data.skipped) {
        return;
    }

    const auto& geom = m_mesh.Geom(lev);
    const auto& domain = geom.Domain();
    const int ilo = domain.smallEnd(0);
    const int nx = domain.length(0);
    const int k_lo = data.k_range.lo;
    const int nk = data.k_range.nk();
    const auto ngroup = static_cast<std::size_t>(nx) * nk;

    const auto sstate = field_impl::dof_state(fstate);
    const auto& vel_lev = m_velocity.state(sstate)(lev);
    AMREX_ASSERT(src_term.boxArray() == vel_lev.boxArray());
    AMREX_ASSERT(src_term.DistributionMap() == vel_lev.DistributionMap());

    const terraindrag::TSSGeometry tg{
        terraindrag::make_terrain_column(m_terrain, geom, lev), m_z1};
    const auto& qmf = data.q;
    const auto& q_arrs = qmf.const_arrays();
    const auto& v_arrs = vel_lev.const_arrays();
    const bool diag = m_diagnostics;
    // B6-B8: wall-stress source in every terrain-fluid cell. S.U (T6) is
    // stored only when the group file is written.
    const bool write_now = (m_group_interval > 0) &&
                           ((m_time.time_index() % m_group_interval) == 0);
    amrex::MultiFab sdu_mf;
    if (write_now) {
        sdu_mf.define(vel_lev.boxArray(), vel_lev.DistributionMap(), 1, 0);
    }
    {
        const auto& src_arrs = src_term.arrays();
        const auto src_out = diag ? m_repo.get_field(tf::source)(lev).arrays()
                                  : amrex::MultiArray4<amrex::Real>{};
        const auto sdu_arrs =
            write_now ? sdu_mf.arrays() : amrex::MultiArray4<amrex::Real>{};
        const auto* coefp = data.coef.data();
        const amrex::Real sign = tss_source_sign;
        const amrex::Real inv_dx = geom.InvCellSize(0);
        const amrex::Real inv_dz = geom.InvCellSize(2);
        amrex::ParallelFor(
            qmf, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                const auto& qa = q_arrs[nbx];
                amrex::Real S[AMREX_SPACEDIM] = {0.0_rt};
                if (qa(i, j, k, qc::count) > 0.0_rt) {
                    const terraindrag::TSSCell m = tg.cell(i, k);
                    const amrex::Real* c =
                        &coefp[3 * (((i - ilo) * nk) + (k - k_lo))];
                    // B6: terrain frame, tau~ = A q U~_H + B
                    const amrex::Real taut_x =
                        (c[0] * qa(i, j, k, qc::qut)) + c[1];
                    const amrex::Real taut_y =
                        (c[0] * qa(i, j, k, qc::qvt)) + c[2];
                    // B7: global frame
                    const amrex::Real tau_x = m.c * taut_x;
                    const amrex::Real tau_y = taut_y;
                    const amrex::Real tau_z = m.s * taut_x;
                    // B8: z-face (n_H) carries x, y; x-faces (n_V) carry y, z
                    const amrex::Real fh = m.n_h * inv_dz;
                    const amrex::Real fv = (m.n_w + m.n_e) * inv_dx;
                    S[0] = sign * fh * tau_x;
                    S[1] = sign * (fh + fv) * tau_y;
                    S[2] = sign * fv * tau_z;
                    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                        src_arrs[nbx](i, j, k, n) += S[n];
                    }
                }
                if (diag) {
                    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                        src_out[nbx](i, j, k, n) = S[n];
                    }
                }
                if (write_now) {
                    const auto& v = v_arrs[nbx];
                    sdu_arrs[nbx](i, j, k) = (S[0] * v(i, j, k, 0)) +
                                             (S[1] * v(i, j, k, 1)) +
                                             (S[2] * v(i, j, k, 2));
                }
            });
        amrex::Gpu::streamSynchronize();
    }
    timer.mark(part::source);

    if (diag) {
        amrex::Gpu::DeviceVector<amrex::Real> ustar_d(ngroup);
        amrex::Gpu::copy(
            amrex::Gpu::hostToDevice, data.ustar_h.begin(),
            data.ustar_h.end(), ustar_d.begin());
        const auto* cdp = data.cd.data();
        const auto* coefp = data.coef.data();
        const auto* usp = ustar_d.data();
        const auto& cd_out = m_repo.get_field(tf::cd)(lev).arrays();
        const auto& us_out = m_repo.get_field(tf::ustar)(lev).arrays();
        const auto& tau_out = m_repo.get_field(tf::stress)(lev).arrays();
        amrex::ParallelFor(
            qmf, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                const auto& qa = q_arrs[nbx];
                amrex::Real cd = 0.0_rt;
                amrex::Real us = 0.0_rt;
                amrex::Real c[3] = {0.0_rt, 0.0_rt, 0.0_rt};
                if (qa(i, j, k, qc::count) > 0.0_rt) {
                    const int idx = ((i - ilo) * nk) + (k - k_lo);
                    cd = cdp[idx];
                    us = usp[idx];
                    for (int n = 0; n < 3; ++n) {
                        c[n] = coefp[(3 * idx) + n];
                    }
                }
                cd_out[nbx](i, j, k) = cd;
                us_out[nbx](i, j, k) = us;
                // B6 (terrain frame), for T4
                tau_out[nbx](i, j, k, 0) = (c[0] * qa(i, j, k, qc::qut)) + c[1];
                tau_out[nbx](i, j, k, 1) = (c[0] * qa(i, j, k, qc::qvt)) + c[2];
                tau_out[nbx](i, j, k, 2) = 0.0_rt;
            });
        amrex::Gpu::streamSynchronize();
    }

    if ((data.n_fallback > 0) && (diag || (m_verbose > 0))) {
        amrex::Print() << "TerrainTSSForcing: level " << lev << ": "
                       << data.n_fallback
                       << " cells used the cell-centre fallback (W = 0)"
                       << '\n';
    }
    if (write_now) {
        const auto sdu_sums =
            y_line_sums(sdu_mf, domain, k_lo, data.k_range.hi);
        for (auto& g : data.groups) {
            const std::size_t idx =
                (static_cast<std::size_t>(g.i - ilo) * nk) + (g.k - k_lo);
            g.sdotu = sdu_sums[idx] / data.ny;
        }
        write_groups(lev, fstate);
    }
    timer.mark(part::diagnostics);
    if (timer.enabled()) {
        terraindrag::tss_report_timing(
            identifier(), m_time.time_index(), lev, fstate, timer.times());
    }
}

void TerrainTSSForcing::write_groups(
    const int lev, const FieldState fstate) const
{
    if (!amrex::ParallelDescriptor::IOProcessor()) {
        return;
    }
    const std::string fname =
        m_terrain.post_processing_directory() + "/terrain_tss_groups.txt";
    std::ofstream os(fname, std::ios::app);
    const bool wb = (m_drag.model == TSSShearModel::weibrasseur);
    const bool thermal = m_thermal.active;
    if (!m_group_header_written) {
        os << "# step time fstate level i k Ny ut vt q qut qvt zeff ustar CD "
              "flag SdotU"
           << (wb ? " q4 A Bx By" : "")
           << (thermal ? " theta qtheta L Theta0 Q0" : "") << "\n";
        m_group_header_written = true;
    }
    const auto& data = level_data(lev);
    os << std::setprecision(12);
    for (const auto& g : data.groups) {
        os << m_time.time_index() << ' ' << m_time.current_time() << ' '
           << terraindrag::tss_state_name(fstate) << ' ' << lev << ' ' << g.i
           << ' ' << g.k << ' ' << data.ny << ' ' << g.ut << ' ' << g.vt << ' '
           << g.q << ' ' << g.qut << ' ' << g.qvt << ' ' << g.zeff << ' '
           << g.drag.ustar << ' ' << g.drag.cd << ' ' << g.drag.flag << ' '
           << g.sdotu;
        if (wb) {
            os << ' ' << g.q4 << ' ' << g.drag.a << ' ' << g.drag.bx << ' '
               << g.drag.by;
        }
        if (thermal) {
            os << ' ' << g.theta << ' ' << g.qtheta << ' ' << g.heat.obukhov
               << ' ' << g.heat.theta0 << ' ' << g.heat.q0;
        }
        os << '\n';
    }
}

} // namespace kynema_sgf::pde::icns
