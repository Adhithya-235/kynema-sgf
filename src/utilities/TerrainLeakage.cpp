#include <cmath>
#include <fstream>
#include <iomanip>

#include "src/utilities/TerrainLeakage.H"
#include "src/physics/TerrainColumn.H"
#include "src/utilities/IOManager.H"
#include "AMReX_ParmParse.H"
#include "AMReX_ParReduce.H"
#include "AMReX_ParallelDescriptor.H"

using namespace amrex::literals;

namespace kynema_sgf::terraindrag {

namespace {
const TerrainDrag& get_terrain(const CFDSim& sim)
{
    if (!sim.physics_manager().contains(TerrainDrag::identifier())) {
        amrex::Abort(
            "TerrainLeakage::TerrainLeakage: TerrainDrag must be listed in "
            "incflo.physics");
    }
    return sim.physics_manager().get<TerrainDrag>();
}

std::string state_name(const FieldState fstate)
{
    switch (fstate) {
    case FieldState::New:
        return "new";
    case FieldState::Old:
        return "old";
    case FieldState::NPH:
        return "nph";
    default:
        return "other";
    }
}

amrex::Real rms(const amrex::Real sum, const amrex::Real n)
{
    return (n > 0) ? std::sqrt(sum / n) : 0.0_rt;
}

amrex::Real ratio(const amrex::Real num, const amrex::Real den)
{
    return (den > 0) ? num / den : 0.0_rt;
}
} // namespace

std::unique_ptr<TerrainLeakage> TerrainLeakage::create_if_enabled(CFDSim& sim)
{
    if (!icns_source_term_requested("TerrainMirrorForcing")) {
        return nullptr;
    }
    amrex::ParmParse pp("TerrainMirrorForcing");
    bool enabled = false;
    int interval = 1;
    pp.query("leakage_diagnostic", enabled);
    pp.query("leakage_interval", interval);
    if (!enabled) {
        return nullptr;
    }
    if (interval < 1) {
        amrex::Abort(
            "TerrainLeakage::create_if_enabled: "
            "TerrainMirrorForcing.leakage_interval = " +
            std::to_string(interval) + " must be >= 1");
    }
    return std::make_unique<TerrainLeakage>(sim, interval);
}

TerrainLeakage::TerrainLeakage(CFDSim& sim, const int interval)
    : m_sim(sim)
    , m_terrain(get_terrain(sim))
    , m_u_mac(sim.repo().get_field("u_mac"))
    , m_w_mac(sim.repo().get_field("w_mac"))
    , m_interval(interval)
{}

TerrainLeakageSums
TerrainLeakage::compute(const int lev, const Field& velocity) const
{
    const auto& geom = m_sim.repo().mesh().Geom(lev);
    const auto col = make_terrain_column(m_terrain, geom, lev);
    const auto dx = geom.CellSizeArray();
    const amrex::Real area_x = dx[1] * dx[2];
    const amrex::Real area_z = dx[0] * dx[1];

    const auto& vel_mf = velocity(lev);
    const auto& vel_arrs = vel_mf.const_arrays();
    const auto& u_arrs = m_u_mac(lev).const_arrays();
    const auto& w_arrs = m_w_mac(lev).const_arrays();

    using R = amrex::Real;
    using Sum = amrex::ReduceOpSum;
    const auto sums = amrex::ParReduce(
        amrex::TypeList<Sum, Sum, Sum, Sum, Sum, Sum, Sum, Sum>{},
        amrex::TypeList<R, R, R, R, R, R, R, R>{}, vel_mf, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k)
            -> amrex::GpuTuple<R, R, R, R, R, R, R, R> {
            R n_z = 0;
            R wf2 = 0;
            R wc2 = 0;
            R n_x = 0;
            R uf2 = 0;
            R uc2 = 0;
            R net = 0;
            R abs_flux = 0;
            if (!col.is_solid(i, k)) {
                const auto& vel = vel_arrs[nbx];
                // z-face k: solid below
                if (col.exists_k(k - 1) && col.is_solid(i, k - 1)) {
                    const R wf = w_arrs[nbx](i, j, k);
                    const R wc = vel(i, j, k, 2);
                    n_z += 1;
                    wf2 += wf * wf;
                    wc2 += wc * wc;
                    net -= wf * area_z;
                    abs_flux += std::abs(wf) * area_z;
                }
                const R uc = vel(i, j, k, 0);
                // x-face i: solid to the west
                if (col.exists_x(i - 1) && col.is_solid(i - 1, k)) {
                    const R uf = u_arrs[nbx](i, j, k);
                    n_x += 1;
                    uf2 += uf * uf;
                    uc2 += uc * uc;
                    net -= uf * area_x;
                    abs_flux += std::abs(uf) * area_x;
                }
                // x-face i+1: solid to the east
                if (col.exists_x(i + 1) && col.is_solid(i + 1, k)) {
                    const R uf = u_arrs[nbx](i + 1, j, k);
                    n_x += 1;
                    uf2 += uf * uf;
                    uc2 += uc * uc;
                    net += uf * area_x;
                    abs_flux += std::abs(uf) * area_x;
                }
            }
            return {n_z, wf2, wc2, n_x, uf2, uc2, net, abs_flux};
        });

    amrex::Array<R, 8> vals{
        amrex::get<0>(sums), amrex::get<1>(sums), amrex::get<2>(sums),
        amrex::get<3>(sums), amrex::get<4>(sums), amrex::get<5>(sums),
        amrex::get<6>(sums), amrex::get<7>(sums)};
    amrex::ParallelDescriptor::ReduceRealSum(
        vals.data(), static_cast<int>(vals.size()));

    TerrainLeakageSums result;
    result.n_z = vals[0];
    result.sum_wf2 = vals[1];
    result.sum_wc2 = vals[2];
    result.n_x = vals[3];
    result.sum_uf2 = vals[4];
    result.sum_uc2 = vals[5];
    result.net_flux = vals[6];
    result.abs_flux = vals[7];
    return result;
}

void TerrainLeakage::operator()(
    const Field& velocity, const FieldState fstate, const std::string& stage)
{
    const auto& time = m_sim.time();
    if ((time.time_index() % m_interval) != 0) {
        return;
    }

    const int nlevels = m_sim.repo().num_active_levels();
    amrex::Vector<TerrainLeakageSums> sums(nlevels);
    for (int lev = 0; lev < nlevels; ++lev) {
        sums[lev] = compute(lev, velocity);
    }

    const std::string fname =
        m_sim.io_manager().post_processing_directory() + "/terrain_leakage.txt";
    if (!amrex::ParallelDescriptor::IOProcessor()) {
        return;
    }
    std::ofstream os(fname, std::ios::app);
    if (!m_header_written) {
        os << "# step time fstate stage level Nz rms_wf rms_wc ratio_z Nx "
              "rms_uf rms_uc ratio_x net_flux abs_flux\n";
        m_header_written = true;
    }
    os << std::setprecision(10);
    for (int lev = 0; lev < nlevels; ++lev) {
        const auto& s = sums[lev];
        const amrex::Real rms_wf = rms(s.sum_wf2, s.n_z);
        const amrex::Real rms_wc = rms(s.sum_wc2, s.n_z);
        const amrex::Real rms_uf = rms(s.sum_uf2, s.n_x);
        const amrex::Real rms_uc = rms(s.sum_uc2, s.n_x);
        os << time.time_index() << ' ' << time.current_time() << ' '
           << state_name(fstate) << ' ' << stage << ' ' << lev << ' '
           << static_cast<long>(s.n_z) << ' ' << rms_wf << ' ' << rms_wc
           << ' ' << ratio(rms_wf, rms_wc) << ' ' << static_cast<long>(s.n_x)
           << ' ' << rms_uf << ' ' << rms_uc << ' ' << ratio(rms_uf, rms_uc)
           << ' ' << s.net_flux << ' ' << s.abs_flux << '\n';
    }
}

} // namespace kynema_sgf::terraindrag
