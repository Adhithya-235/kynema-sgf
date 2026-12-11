#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

#include "src/equation_systems/icns/source_terms/TerrainTSSForcing.H"
#include "src/core/FieldUtils.H"
#include "src/utilities/YLineSums.H"
#include "src/utilities/constants.H"
#include "src/wind_energy/MOData.H"
#include "src/wind_energy/ShearStress.H"
#include "AMReX_Gpu.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"
#include "AMReX_String.H"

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

//! Components of the per-cell array Q (§7 B5b)
namespace qc {
constexpr int count = 0;
constexpr int ut = 1;
constexpr int vt = 2;
constexpr int qut = 3;
constexpr int qvt = 4;
constexpr int zeff = 5;
constexpr int q = 6;
constexpr int fallback = 7;
constexpr int q4 = 8;
constexpr int ncomp = 9;
} // namespace qc

// §7 B8 sign: -1 makes the source oppose the near-wall flow (M18).
// The method document's eq. 20 has +1; change here if the author confirms it.
constexpr amrex::Real tss_source_sign = -1.0_rt;

//! Parts of one evaluation timed for T15
namespace part {
constexpr int halo = 0;
constexpr int sample = 1;
constexpr int ysums = 2;
constexpr int drag = 3;
constexpr int source = 4;
constexpr int diagnostics = 5;
constexpr int count = 6;
} // namespace part
constexpr const char* part_names[part::count] = {
    "halo", "sample", "ysums", "drag", "source", "diagnostics"};

//! Wall-clock time per part of one evaluation; does nothing unless enabled
class PartTimer
{
public:
    explicit PartTimer(const bool enabled) : m_enabled(enabled)
    {
        if (m_enabled) {
            m_last = now();
        }
    }

    //! Charge the time since the previous mark to part p
    void mark(const int p)
    {
        if (!m_enabled) {
            return;
        }
        amrex::Gpu::streamSynchronize();
        const amrex::Real t = now();
        m_times[p] += t - m_last;
        m_last = t;
    }

    [[nodiscard]] bool enabled() const { return m_enabled; }

    [[nodiscard]] const amrex::Vector<amrex::Real>& times() const
    {
        return m_times;
    }

private:
    static amrex::Real now()
    {
        return static_cast<amrex::Real>(amrex::ParallelDescriptor::second());
    }

    bool m_enabled{false};
    amrex::Real m_last{0.0_rt};
    amrex::Vector<amrex::Real> m_times =
        amrex::Vector<amrex::Real>(part::count, 0.0_rt);
};
} // namespace

namespace {
/** Shared part of B5e: the zeff guard, the small-speed and small-flux
 *  guards (result.flag set, false returned), and the MOData of the group,
 *  filled as ABLWallFunction::update_umean does for the nonlinear model
 *  (neutral, S5)
 */
bool tss_group_modata(
    const amrex::Real ut_mean,
    const amrex::Real vt_mean,
    const amrex::Real q_mean,
    const amrex::Real qut_mean,
    const amrex::Real qvt_mean,
    const amrex::Real fhfh_mean,
    const amrex::Real zeff_mean,
    const TSSDragParams& params,
    MOData& mo,
    TSSDragResult& result)
{
    if (zeff_mean <= params.z0) {
        amrex::Abort(
            "TerrainTSSForcing (step B5e): <z~_eff> = " +
            std::to_string(zeff_mean) + " <= z0 = " +
            std::to_string(params.z0));
    }

    const amrex::Real speed =
        std::sqrt((ut_mean * ut_mean) + (vt_mean * vt_mean));
    if (speed <= constants::EPS) {
        result.flag = TSSDragResult::small_speed;
        return false;
    }
    const amrex::Real flux =
        std::sqrt((qut_mean * qut_mean) + (qvt_mean * qvt_mean));
    if (flux <= constants::EPS) {
        result.flag = TSSDragResult::small_flux;
        return false;
    }

    mo = MOData{};
    mo.kappa = params.kappa;
    mo.beta_m = params.beta_m;
    mo.gamma_m = params.gamma_m;
    mo.zref = zeff_mean;
    mo.z0 = params.z0;
    mo.z0t = params.z0;
    mo.vel_mean = {ut_mean, vt_mean, 0.0_rt};
    mo.vmean_mag = speed;
    mo.use_mean_vel_mag = true;
    mo.vmag_mean = q_mean;
    mo.Su_mean = qut_mean;
    mo.Sv_mean = qvt_mean;
    mo.FhFh_mean = fhfh_mean;
    mo.surf_temp_flux = 0.0_rt;
    mo.theta_mean = 0.0_rt;
    mo.Stheta_mean = 0.0_rt;
    mo.surf_temp = 0.0_rt;
    mo.utau = 0.0_rt;
    mo.alg_type = MOData::ThetaCalcType::HEAT_FLUX;
    mo.update_fluxes();
    return true;
}
} // namespace

TSSDragResult tss_drag_coefficient(
    const amrex::Real ut_mean,
    const amrex::Real vt_mean,
    const amrex::Real q_mean,
    const amrex::Real qut_mean,
    const amrex::Real qvt_mean,
    const amrex::Real zeff_mean,
    const TSSDragParams& params)
{
    TSSDragResult result;
    MOData mo{};
    if (!tss_group_modata(
            ut_mean, vt_mean, q_mean, qut_mean, qvt_mean, 0.0_rt, zeff_mean,
            params, mo, result)) {
        return result;
    }
    const ShearStressNonlinear tau(mo);
    result.ustar = mo.utau;
    result.cd = tau.utau2 / tau.S_mag;
    result.a = result.cd;
    return result;
}

TSSDragResult tss_stress_coefficients(
    const amrex::Real ut_mean,
    const amrex::Real vt_mean,
    const amrex::Real q_mean,
    const amrex::Real qut_mean,
    const amrex::Real qvt_mean,
    const amrex::Real q4_mean,
    const amrex::Real zeff_mean,
    const TSSDragParams& params)
{
    if (params.model == TSSShearModel::nonlinear) {
        return tss_drag_coefficient(
            ut_mean, vt_mean, q_mean, qut_mean, qvt_mean, zeff_mean, params);
    }

    TSSDragResult result;
    MOData mo{};
    if (!tss_group_modata(
            ut_mean, vt_mean, q_mean, qut_mean, qvt_mean, q4_mean, zeff_mean,
            params, mo, result)) {
        return result;
    }
    const ShearStressWeiBrasseur tau(mo, params.wb_beta);
    result.ustar = mo.utau;
    result.cd = tau.utau2 / tau.S_mag;
    // calc_vel_x = utau2 (Mx + beta (q u~ - Su) / rms), rearranged as A q u~ + Bx
    const amrex::Real bf = tau.beta * tau.inv_Fp_rms;
    result.a = tau.utau2 * bf;
    result.bx = tau.utau2 * (tau.Mx - (bf * tau.Su));
    result.by = tau.utau2 * (tau.My - (bf * tau.Sv));
    if (tau.inv_Fp_rms == 0.0_rt) {
        result.flag = TSSDragResult::no_fluctuation;
    }
    return result;
}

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
        std::string shear_type = "nonlinear";
        pp.query("shear_stress_type", shear_type);
        shear_type = amrex::toLower(shear_type);
        if (shear_type == "nonlinear") {
            m_drag.model = TSSShearModel::nonlinear;
        } else if (shear_type == "weibrasseur") {
            m_drag.model = TSSShearModel::weibrasseur;
        } else {
            amrex::Abort(
                where + "TerrainTSSForcing.shear_stress_type = " + shear_type +
                ": must be nonlinear or weibrasseur");
        }
    }
    if (m_group_interval < 0) {
        amrex::Abort(
            where + "TerrainTSSForcing.group_output_interval = " +
            std::to_string(m_group_interval) + " must be >= 0");
    }

    // Surface-layer constants read as the wall function reads them, with the
    // MOData defaults
    {
        const MOData mo_defaults{};
        m_drag.kappa = mo_defaults.kappa;
        m_drag.beta_m = mo_defaults.beta_m;
        m_drag.gamma_m = mo_defaults.gamma_m;
        m_drag.z0 = mo_defaults.z0;
        amrex::ParmParse pp_abl("ABL");
        pp_abl.query("kappa", m_drag.kappa);
        pp_abl.query("mo_beta_m", m_drag.beta_m);
        pp_abl.query("mo_gamma_m", m_drag.gamma_m);
        pp_abl.query("surface_roughness_z0", m_drag.z0);
        if (m_drag.model == TSSShearModel::weibrasseur) {
            pp_abl.query("wb_beta", m_drag.wb_beta);
        }
    }
    if (!(m_drag.z0 > 0.0_rt)) {
        amrex::Abort(
            where + "ABL.surface_roughness_z0 = " + std::to_string(m_drag.z0) +
            " must be > 0");
    }
    if (m_drag.model == TSSShearModel::weibrasseur) {
        if (!(m_drag.wb_beta >= 0.0_rt)) {
            amrex::Abort(
                where + "ABL.wb_beta = " + std::to_string(m_drag.wb_beta) +
                " must be >= 0");
        }
        amrex::Print() << "TerrainTSSForcing: Wei-Brasseur wall model, beta = "
                       << m_drag.wb_beta << '\n';
    }

    // Scope checks (S2, S4, S6)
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
    if (m_diagnostics &&
        !sim.repo().field_exists(terraindrag::tss_fields::velocity)) {
        amrex::Abort(
            where + "diagnostic fields missing; TerrainDrag must be "
                    "constructed with TerrainTSSForcing in ICNS.source_terms");
    }

    m_halo.resize(m_mesh.maxLevel() + 1);
    m_level.resize(m_mesh.maxLevel() + 1);
}

TerrainTSSForcing::~TerrainTSSForcing() = default;

void TerrainTSSForcing::operator()(
    const int lev, const FieldState fstate, amrex::MultiFab& src_term) const
{
    BL_PROFILE("kynema-sgf::TerrainTSSForcing");
    namespace tf = terraindrag::tss_fields;
    PartTimer timer(m_verbose > 0);

    const auto& geom = m_mesh.Geom(lev);
    const auto& domain = geom.Domain();
    auto& data = m_level[lev];
    data.k_range = terraindrag::tss_k_range(m_terrain, geom, lev);
    data.ny = domain.length(1);
    data.n_fallback = 0;
    data.groups.clear();
    data.used_halo_copy = false;
    data.skipped = true;
    const int ilo = domain.smallEnd(0);
    const int nx = domain.length(0);
    const int k_lo = data.k_range.lo;
    const int nk = data.k_range.nk();
    if (nk <= 0) {
        return;
    }

    const auto sstate = field_impl::dof_state(fstate);
    auto& vel_state = m_velocity.state(sstate);
    const auto& vel_lev = vel_state(lev);

    // Skip a level with no box in the height band k_lo..k_hi (no
    // terrain-fluid cells, B5a). The BoxArray is the same on every rank, so
    // all ranks skip together and fillpatch stays collective.
    {
        amrex::Box band(domain);
        band.setSmall(2, k_lo);
        band.setBig(2, data.k_range.hi);
        if (!vel_lev.boxArray().intersects(band)) {
            return;
        }
    }
    data.skipped = false;
    AMREX_ASSERT(src_term.boxArray() == vel_lev.boxArray());
    AMREX_ASSERT(src_term.DistributionMap() == vel_lev.DistributionMap());

    const terraindrag::TSSGeometry tg{
        terraindrag::make_terrain_column(m_terrain, geom, lev), m_z1};

    // B1: read the state directly when its (filled) ghost cells cover the
    // stencil, else a copy with n_g filled ghost cells
    const int ng = terraindrag::tss_halo_width(m_z1, geom);
    const auto& vng = vel_state.num_grow();
    data.used_halo_copy = m_force_halo_copy || (ng > vng[0]) || (ng > vng[2]);
    const amrex::MultiFab* vsrc = &vel_lev;
    if (data.used_halo_copy) {
        auto& halo = m_halo[lev];
        if (!halo || (halo->boxArray() != vel_lev.boxArray()) ||
            (halo->DistributionMap() != vel_lev.DistributionMap()) ||
            (halo->nGrow() != ng)) {
            halo = std::make_unique<amrex::MultiFab>(
                vel_lev.boxArray(), vel_lev.DistributionMap(), AMREX_SPACEDIM,
                ng);
        }
        const amrex::Real t_s = (sstate == FieldState::New)
                                    ? m_time.new_time()
                                    : m_time.current_time();
        vel_state.fillpatch(lev, t_s, *halo, amrex::IntVect(ng));
        vsrc = halo.get();
    }
    timer.mark(part::halo);

    // B2-B4 and the per-cell quantities Q of B5b
    amrex::MultiFab qmf(
        vel_lev.boxArray(), vel_lev.DistributionMap(), qc::ncomp, 0);
    qmf.setVal(0.0_rt);
    const auto& q_arrs = qmf.arrays();
    const auto& v_arrs = vsrc->const_arrays();
    const bool diag = m_diagnostics;
    const auto vel_out = diag ? m_repo.get_field(tf::velocity)(lev).arrays()
                              : amrex::MultiArray4<amrex::Real>{};
    const auto w_out = diag ? m_repo.get_field(tf::weight)(lev).arrays()
                            : amrex::MultiArray4<amrex::Real>{};

    amrex::ParallelFor(
        qmf, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
            const terraindrag::TSSCell m = tg.cell(i, k);
            amrex::Real U[AMREX_SPACEDIM] = {0.0_rt};
            amrex::Real W = 0.0_rt;
            if (m.terrain_fluid()) {
                const auto& v = v_arrs[nbx];
                bool fallback = false;
                if (m.z1m == 0.0_rt) {
                    // P_M is the cell centre
                    W = 1.0_rt;
                    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                        U[n] = v(i, j, k, n);
                    }
                } else {
                    W = terraindrag::tss_sample(
                        v, tg.col, m.i0, j, m.k0, m.a, m.b, U);
                    if (W == 0.0_rt) {
                        fallback = true;
                        for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                            U[n] = v(i, j, k, n);
                        }
                    }
                }
                // B3, B4: terrain frame of the cell's own column
                const amrex::Real ut = (m.c * U[0]) + (m.s * U[2]);
                const amrex::Real vt = U[1];
                const amrex::Real q = std::sqrt((ut * ut) + (vt * vt));
                const auto& qa = q_arrs[nbx];
                qa(i, j, k, qc::count) = 1.0_rt;
                qa(i, j, k, qc::ut) = ut;
                qa(i, j, k, qc::vt) = vt;
                qa(i, j, k, qc::qut) = q * ut;
                qa(i, j, k, qc::qvt) = q * vt;
                qa(i, j, k, qc::zeff) = m.zeff;
                qa(i, j, k, qc::q) = q;
                qa(i, j, k, qc::fallback) = fallback ? 1.0_rt : 0.0_rt;
                qa(i, j, k, qc::q4) = (q * q) * (q * q);
            }
            if (diag) {
                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                    vel_out[nbx](i, j, k, n) = U[n];
                }
                w_out[nbx](i, j, k) = W;
            }
        });
    amrex::Gpu::streamSynchronize();
    timer.mark(part::sample);

    // B5c-f: y-line sums, means, span check, u*, C_D and (A, B) per (i, k)
    const auto sums = y_line_sums(qmf, domain, k_lo, data.k_range.hi);
    timer.mark(part::ysums);
    const auto ngroup = static_cast<std::size_t>(nx) * nk;
    amrex::Vector<amrex::Real> cd_h(ngroup, 0.0_rt);
    amrex::Vector<amrex::Real> coef_h(3 * ngroup, 0.0_rt);
    amrex::Vector<amrex::Real> ustar_h(ngroup, 0.0_rt);
    for (int ii = 0; ii < nx; ++ii) {
        for (int kk = 0; kk < nk; ++kk) {
            const std::size_t idx = (static_cast<std::size_t>(ii) * nk) + kk;
            const amrex::Real* s = &sums[idx * qc::ncomp];
            if (s[qc::count] <= 0.0_rt) {
                continue;
            }
            if (std::abs(s[qc::count] - data.ny) > 0.5_rt) {
                amrex::Abort(
                    "TerrainTSSForcing (step B5d): level " +
                    std::to_string(lev) + ", column " +
                    std::to_string(ilo + ii) + ", row " +
                    std::to_string(k_lo + kk) + ": " +
                    std::to_string(std::lround(s[qc::count])) +
                    " terrain-fluid cells but N_y = " +
                    std::to_string(data.ny) +
                    " (refined regions with terrain-fluid cells must span y, "
                    "S3)");
            }
            const amrex::Real inv_n = 1.0_rt / s[qc::count];
            TSSGroup g;
            g.i = ilo + ii;
            g.k = k_lo + kk;
            g.ut = s[qc::ut] * inv_n;
            g.vt = s[qc::vt] * inv_n;
            g.qut = s[qc::qut] * inv_n;
            g.qvt = s[qc::qvt] * inv_n;
            g.zeff = s[qc::zeff] * inv_n;
            g.q = s[qc::q] * inv_n;
            g.q4 = s[qc::q4] * inv_n;
            data.n_fallback += std::lround(s[qc::fallback]);
            g.drag = tss_stress_coefficients(
                g.ut, g.vt, g.q, g.qut, g.qvt, g.q4, g.zeff, m_drag);
            cd_h[idx] = g.drag.cd;
            coef_h[3 * idx] = g.drag.a;
            coef_h[(3 * idx) + 1] = g.drag.bx;
            coef_h[(3 * idx) + 2] = g.drag.by;
            ustar_h[idx] = g.drag.ustar;
            data.groups.push_back(g);
        }
    }
    data.cd.resize(ngroup);
    amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, cd_h.begin(), cd_h.end(), data.cd.begin());
    data.coef.resize(3 * ngroup);
    amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, coef_h.begin(), coef_h.end(),
        data.coef.begin());
    timer.mark(part::drag);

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
            amrex::Gpu::hostToDevice, ustar_h.begin(), ustar_h.end(),
            ustar_d.begin());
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
        report_timing(lev, fstate, timer.times());
    }
}

void TerrainTSSForcing::report_timing(
    const int lev,
    const FieldState fstate,
    amrex::Vector<amrex::Real> times) const
{
    amrex::Real total = 0.0_rt;
    for (const auto t : times) {
        total += t;
    }
    times.push_back(total);
    amrex::ParallelDescriptor::ReduceRealMax(
        times.data(), static_cast<int>(times.size()),
        amrex::ParallelDescriptor::IOProcessorNumber());
    std::ostringstream os;
    os << "TerrainTSSForcing timing: step " << m_time.time_index()
       << " level " << lev << " state " << state_name(fstate)
       << std::scientific << std::setprecision(3);
    for (int p = 0; p < part::count; ++p) {
        os << ' ' << part_names[p] << ' ' << times[p];
    }
    os << " total " << times.back() << " s (max over ranks)\n";
    amrex::Print() << os.str();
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
    if (!m_group_header_written) {
        os << "# step time fstate level i k Ny ut vt q qut qvt zeff ustar CD "
              "flag SdotU"
           << (wb ? " q4 A Bx By" : "") << "\n";
        m_group_header_written = true;
    }
    const auto& data = m_level[lev];
    os << std::setprecision(12);
    for (const auto& g : data.groups) {
        os << m_time.time_index() << ' ' << m_time.current_time() << ' '
           << state_name(fstate) << ' ' << lev << ' ' << g.i << ' ' << g.k
           << ' ' << data.ny << ' ' << g.ut << ' ' << g.vt << ' ' << g.q << ' '
           << g.qut << ' ' << g.qvt << ' ' << g.zeff << ' ' << g.drag.ustar
           << ' ' << g.drag.cd << ' ' << g.drag.flag << ' ' << g.sdotu;
        if (wb) {
            os << ' ' << g.q4 << ' ' << g.drag.a << ' ' << g.drag.bx << ' '
               << g.drag.by;
        }
        os << '\n';
    }
}

} // namespace kynema_sgf::pde::icns
