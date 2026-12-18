#include <cstddef>
#include <fstream>
#include <iomanip>
#include <string>

#include "src/equation_systems/temperature/source_terms/TerrainTSFForcing.H"
#include "src/core/FieldUtils.H"
#include "src/physics/TerrainColumn.H"
#include "src/physics/TerrainTSSGeometry.H"
#include "src/utilities/YLineSums.H"
#include "AMReX_Gpu.H"
#include "AMReX_GpuAsyncArray.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"

namespace kynema_sgf::pde::temperature {

namespace {
const terraindrag::TerrainDrag& get_terrain(const CFDSim& sim)
{
    if (!sim.physics_manager().contains(
            terraindrag::TerrainDrag::identifier())) {
        amrex::Abort(
            "TerrainTSFForcing::TerrainTSFForcing: TerrainDrag must be listed "
            "in incflo.physics");
    }
    return sim.physics_manager().get<terraindrag::TerrainDrag>();
}

// D5 sign: ShearStressNonlinear::calc_theta is the wall-gradient value
// -F_tot (M23); ABLTempWallFunc adds -calc_theta / dz to the first cell, so
// the source is -calc_theta (n_H / dz + n_V / dx). Checked by test U5.
constexpr amrex::Real tsf_source_sign = -1.0_rt;
} // namespace

TerrainTSFForcing::TerrainTSFForcing(const CFDSim& sim)
    : m_time(sim.time())
    , m_mesh(sim.mesh())
    , m_repo(sim.repo())
    , m_terrain(get_terrain(sim))
{
    const std::string where = "TerrainTSFForcing::TerrainTSFForcing: ";
    terraindrag::check_terrain_ibm_configuration(identifier());
    terraindrag::check_terrain_tsf_configuration(identifier());

    {
        amrex::ParmParse pp(identifier());
        pp.query("output_diagnostics", m_diagnostics);
        pp.query("verbose", m_verbose);
        pp.query("group_output_interval", m_group_interval);
    }
    if (m_group_interval < 0) {
        amrex::Abort(
            where + "TerrainTSFForcing.group_output_interval = " +
            std::to_string(m_group_interval) + " must be >= 0");
    }

    // The same options as TerrainTSSForcing in thermal mode, so the cached
    // evaluation is the same whichever class computes it
    m_opt.z1 = terraindrag::read_tss_sampling_distance();
    m_opt.drag = terraindrag::read_tss_drag_params(where, false);
    terraindrag::set_tss_plane_statistics(sim, where, m_opt);
    m_opt.thermal = terraindrag::read_tss_thermal_params(sim, where);
    m_opt.tss_diagnostics =
        sim.repo().field_exists(terraindrag::tss_fields::velocity);

    terraindrag::check_tss_scope(sim, where);
    if (m_diagnostics &&
        !sim.repo().field_exists(terraindrag::tsf_fields::theta)) {
        amrex::Abort(
            where + "diagnostic fields missing; TerrainDrag must be "
                    "constructed with TerrainTSFForcing in "
                    "Temperature.source_terms");
    }

    m_layer = &m_terrain.surface_layer();
}

TerrainTSFForcing::~TerrainTSFForcing() = default;

const terraindrag::TSSLevelData&
TerrainTSFForcing::level_data(const int lev) const
{
    return m_layer->cached_level(lev);
}

void TerrainTSFForcing::operator()(
    const int lev, const FieldState fstate, amrex::MultiFab& src_term) const
{
    BL_PROFILE("kynema-sgf::TerrainTSFForcing");
    namespace qc = terraindrag::tss_qc;
    namespace part = terraindrag::tss_part;
    terraindrag::TSSPartTimer timer(m_verbose > 0);

    // D1-D3, shared with TerrainTSSForcing (Q34)
    auto& data = m_layer->cached(lev, fstate, m_opt, timer);
    if (data.skipped) {
        return;
    }

    const auto& geom = m_mesh.Geom(lev);
    const auto& domain = geom.Domain();
    const int ilo = domain.smallEnd(0);
    const int k_lo = data.k_range.lo;
    const int nk = data.k_range.nk();
    const auto& qmf = data.q;
    AMREX_ASSERT(src_term.boxArray() == qmf.boxArray());
    AMREX_ASSERT(src_term.DistributionMap() == qmf.DistributionMap());

    const terraindrag::TSSGeometry tg{
        terraindrag::make_terrain_column(m_terrain, geom, lev), m_opt.z1};

    // Per-group temperature models on the device; calc_theta is called
    // unchanged in the kernel (D4)
    amrex::AsyncArray<ShearStressNonlinear> heat(
        data.heat_h.data(), data.heat_h.size());
    const auto* hp = heat.data();

    const bool diag = m_diagnostics;
    const bool write_now = (m_group_interval > 0) &&
                           ((m_time.time_index() % m_group_interval) == 0);
    amrex::MultiFab fs_mf;
    if (write_now) {
        fs_mf.define(qmf.boxArray(), qmf.DistributionMap(), 2, 0);
    }
    {
        namespace tf = terraindrag::tsf_fields;
        const auto& q_arrs = qmf.const_arrays();
        const auto& src_arrs = src_term.arrays();
        const auto flux_out = diag ? m_repo.get_field(tf::flux)(lev).arrays()
                                   : amrex::MultiArray4<amrex::Real>{};
        const auto src_out = diag ? m_repo.get_field(tf::source)(lev).arrays()
                                  : amrex::MultiArray4<amrex::Real>{};
        const auto fs_arrs =
            write_now ? fs_mf.arrays() : amrex::MultiArray4<amrex::Real>{};
        const amrex::Real sign = tsf_source_sign;
        const amrex::Real inv_dx = geom.InvCellSize(0);
        const amrex::Real inv_dz = geom.InvCellSize(2);
        amrex::ParallelFor(
            qmf, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                const auto& qa = q_arrs[nbx];
                amrex::Real F = 0.0_rt;
                amrex::Real S = 0.0_rt;
                if (qa(i, j, k, qc::count) > 0.0_rt) {
                    const terraindrag::TSSCell m = tg.cell(i, k);
                    const auto& th = hp[((i - ilo) * nk) + (k - k_lo)];
                    // D4: wall-gradient value -F_tot of the group's model
                    const amrex::Real wall = th.calc_theta(
                        qa(i, j, k, qc::q), qa(i, j, k, qc::theta));
                    F = -wall;
                    // D5: the same flux on every terrain face of the cell
                    const amrex::Real fh = m.n_h * inv_dz;
                    const amrex::Real fv = (m.n_w + m.n_e) * inv_dx;
                    S = sign * wall * (fh + fv);
                    src_arrs[nbx](i, j, k, 0) += S;
                }
                if (diag) {
                    flux_out[nbx](i, j, k) = F;
                    src_out[nbx](i, j, k) = S;
                }
                if (write_now) {
                    fs_arrs[nbx](i, j, k, 0) = F;
                    fs_arrs[nbx](i, j, k, 1) = S;
                }
            });
        amrex::Gpu::streamSynchronize();
    }
    timer.mark(part::source);

    if (write_now) {
        const auto sums = y_line_sums(fs_mf, domain, k_lo, data.k_range.hi);
        for (auto& g : data.groups) {
            const std::size_t idx =
                (static_cast<std::size_t>(g.i - ilo) * nk) + (g.k - k_lo);
            g.fmean = sums[2 * idx] / data.ny;
            g.smean = sums[(2 * idx) + 1] / data.ny;
        }
        write_groups(lev, fstate);
    }
    timer.mark(part::diagnostics);
    if (timer.enabled()) {
        terraindrag::tss_report_timing(
            identifier(), m_time.time_index(), lev, fstate, timer.times());
    }
}

void TerrainTSFForcing::write_groups(
    const int lev, const FieldState fstate) const
{
    if (!amrex::ParallelDescriptor::IOProcessor()) {
        return;
    }
    const std::string fname =
        m_terrain.post_processing_directory() + "/terrain_tsf_groups.txt";
    std::ofstream os(fname, std::ios::app);
    if (!m_group_header_written) {
        os << "# step time fstate level i k Ny q theta qtheta ustar L Theta0 "
              "Q0 Ctheta flag Fmean Smean\n";
        m_group_header_written = true;
    }
    const auto& data = level_data(lev);
    os << std::setprecision(12);
    for (const auto& g : data.groups) {
        os << m_time.time_index() << ' ' << m_time.current_time() << ' '
           << terraindrag::tss_state_name(fstate) << ' ' << lev << ' ' << g.i
           << ' ' << g.k << ' ' << data.ny << ' ' << g.q << ' ' << g.theta
           << ' ' << g.qtheta << ' ' << g.drag.ustar << ' ' << g.heat.obukhov
           << ' ' << g.heat.theta0 << ' ' << g.heat.q0 << ' ' << g.heat.ctheta
           << ' ' << g.heat.flag << ' ' << g.fmean << ' ' << g.smean << '\n';
    }
}

} // namespace kynema_sgf::pde::temperature
