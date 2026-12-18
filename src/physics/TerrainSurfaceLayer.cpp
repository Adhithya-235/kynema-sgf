#include <cmath>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>

#include "src/physics/TerrainSurfaceLayer.H"
#include "src/CFDSim.H"
#include "src/core/FieldUtils.H"
#include "src/physics/TerrainColumn.H"
#include "src/physics/TerrainDrag.H"
#include "src/transport_models/TransportModel.H"
#include "src/wind_energy/ABL.H"
#include "src/utilities/YLineSums.H"
#include "src/utilities/constants.H"
#include "src/utilities/tensor_ops.H"
#include "AMReX_Gpu.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"
#include "AMReX_String.H"

namespace kynema_sgf::terraindrag {

// ---------------------------------------------------------------------------
// Surface condition and per-group surface layer (B5e, D3)
// ---------------------------------------------------------------------------

amrex::Real TSSSurfaceCondition::surface_temperature(const amrex::Real t) const
{
    // Same expression as ABLWallFunction::update_umean
    return init +
           (rate * amrex::max<amrex::Real>(t - tstart, 0.0_rt) / 3600.0_rt);
}

void TSSSurfaceCondition::apply(MOData& mo, const amrex::Real t) const
{
    if (heat_flux) {
        mo.alg_type = MOData::ThetaCalcType::HEAT_FLUX;
        mo.surf_temp_flux = flux;
    } else {
        mo.alg_type = MOData::ThetaCalcType::SURFACE_TEMPERATURE;
        mo.surf_temp = surface_temperature(t);
    }
}

ShearStressNonlinear tss_null_heat_model()
{
    MOData mo{};
    mo.utau = 0.0_rt;
    mo.vmag_mean = 0.0_rt;
    mo.Su_mean = 0.0_rt;
    mo.Sv_mean = 0.0_rt;
    mo.theta_mean = 0.0_rt;
    mo.Stheta_mean = 0.0_rt;
    mo.surf_temp = 0.0_rt;
    mo.surf_temp_flux = 0.0_rt;
    return ShearStressNonlinear(mo);
}

namespace {
/** Shared part of B5e: the zeff guard, the small-speed and small-flux
 *  guards (result.flag set, false returned), and the MOData of the group,
 *  filled as ABLWallFunction::update_umean does for the nonlinear model:
 *  neutral (S5) if thermal is null, else with the temperature means and the
 *  surface condition at t (D3)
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
    const TSSThermalParams* thermal,
    const amrex::Real theta_mean,
    const amrex::Real qtheta_mean,
    const amrex::Real t,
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
    if (thermal != nullptr) {
        // D3: non-neutral surface layer; z0t = z0 (Q43)
        mo.beta_h = thermal->beta_h;
        mo.gamma_h = thermal->gamma_h;
        mo.gravity = thermal->gravity;
        mo.theta_mean = theta_mean;
        mo.Stheta_mean = qtheta_mean;
        thermal->surface.apply(mo, t);
    }
    mo.update_fluxes();
    return true;
}

//! u*, C_D and (A, B) from the filled MOData of a group (B5e)
void tss_fill_stress(
    const MOData& mo,
    const TSSShearModel model,
    const amrex::Real wb_beta,
    TSSDragResult& result)
{
    if (model == TSSShearModel::nonlinear) {
        const ShearStressNonlinear tau(mo);
        result.ustar = mo.utau;
        result.cd = tau.utau2 / tau.S_mag;
        result.a = result.cd;
        return;
    }
    const ShearStressWeiBrasseur tau(mo, wb_beta);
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
            params, nullptr, 0.0_rt, 0.0_rt, 0.0_rt, mo, result)) {
        return result;
    }
    tss_fill_stress(mo, TSSShearModel::nonlinear, params.wb_beta, result);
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
            params, nullptr, 0.0_rt, 0.0_rt, 0.0_rt, mo, result)) {
        return result;
    }
    tss_fill_stress(mo, params.model, params.wb_beta, result);
    return result;
}

TSSSurfaceResult tss_surface_layer(
    const TSSGroupMeans& means,
    const TSSDragParams& drag,
    const TSSThermalParams& thermal,
    const amrex::Real t)
{
    TSSSurfaceResult res;
    if (!thermal.active) {
        res.drag = tss_stress_coefficients(
            means.ut, means.vt, means.q, means.qut, means.qvt, means.q4,
            means.zeff, drag);
        return res;
    }

    // <|F_h|^2> only enters Wei-Brasseur, as in tss_stress_coefficients
    const amrex::Real fhfh =
        (drag.model == TSSShearModel::weibrasseur) ? means.q4 : 0.0_rt;
    MOData mo{};
    if (!tss_group_modata(
            means.ut, means.vt, means.q, means.qut, means.qvt, fhfh,
            means.zeff, drag, &thermal, means.theta, means.qtheta, t, mo,
            res.drag)) {
        res.heat.flag = TSSHeatResult::no_surface_layer;
        if (thermal.surface.heat_flux) {
            res.heat.q0 = thermal.surface.flux;
        } else {
            res.heat.theta0 = thermal.surface.surface_temperature(t);
        }
        return res;
    }
    tss_fill_stress(mo, drag.model, drag.wb_beta, res.drag);

    // D3: the temperature model of the nonlinear / Wei-Brasseur wall model
    res.heat_model = ShearStressNonlinear(mo);
    const auto& th = res.heat_model;
    res.heat.obukhov = mo.L;
    res.heat.theta0 = mo.surf_temp;
    res.heat.q0 = mo.surf_temp_flux;
    res.heat.ctheta =
        th.flux_resolved ? (th.flux_surface * th.inv_denom) : 0.0_rt;
    res.heat.flag =
        th.flux_resolved ? TSSHeatResult::ok : TSSHeatResult::unresolved;
    return res;
}

TSSSurfaceResult tss_plane_surface_layer(
    const MOData& mo, const TSSDragParams& drag, const bool thermal)
{
    TSSSurfaceResult res;
    const amrex::Real s_mag =
        std::sqrt((mo.Su_mean * mo.Su_mean) + (mo.Sv_mean * mo.Sv_mean));
    const bool heat_flux = (mo.alg_type == MOData::ThetaCalcType::HEAT_FLUX);
    if ((mo.vmean_mag <= constants::EPS) || (s_mag <= constants::EPS)) {
        res.drag.flag = (mo.vmean_mag <= constants::EPS)
                            ? TSSDragResult::small_speed
                            : TSSDragResult::small_flux;
        res.heat.flag = TSSHeatResult::no_surface_layer;
        if (heat_flux) {
            res.heat.q0 = mo.surf_temp_flux;
        } else {
            res.heat.theta0 = mo.surf_temp;
        }
        return res;
    }
    tss_fill_stress(mo, drag.model, drag.wb_beta, res.drag);
    if (!thermal) {
        return res;
    }
    // Same temperature model as ABLTempWallFunc (nonlinear / weibrasseur)
    res.heat_model = ShearStressNonlinear(mo);
    const auto& th = res.heat_model;
    res.heat.obukhov = mo.L;
    res.heat.theta0 = mo.surf_temp;
    res.heat.q0 = mo.surf_temp_flux;
    res.heat.ctheta =
        th.flux_resolved ? (th.flux_surface * th.inv_denom) : 0.0_rt;
    res.heat.flag =
        th.flux_resolved ? TSSHeatResult::ok : TSSHeatResult::unresolved;
    return res;
}

// ---------------------------------------------------------------------------
// Inputs and scope
// ---------------------------------------------------------------------------

TSSDragParams read_tss_drag_params(const std::string& where, const bool print)
{
    TSSDragParams p;
    {
        amrex::ParmParse pp("TerrainTSSForcing");
        std::string shear_type = "nonlinear";
        pp.query("shear_stress_type", shear_type);
        shear_type = amrex::toLower(shear_type);
        if (shear_type == "nonlinear") {
            p.model = TSSShearModel::nonlinear;
        } else if (shear_type == "weibrasseur") {
            p.model = TSSShearModel::weibrasseur;
        } else {
            amrex::Abort(
                where + "TerrainTSSForcing.shear_stress_type = " + shear_type +
                ": must be nonlinear or weibrasseur");
        }
        std::string stats = "yline";
        pp.query("statistics", stats);
        stats = amrex::toLower(stats);
        if (stats == "plane") {
            p.plane_stats = true;
        } else if (stats != "yline") {
            amrex::Abort(
                where + "TerrainTSSForcing.statistics = " + stats +
                ": must be yline or plane");
        }
    }

    // Surface-layer constants read as the wall function reads them, with the
    // MOData defaults
    {
        const MOData mo_defaults{};
        p.kappa = mo_defaults.kappa;
        p.beta_m = mo_defaults.beta_m;
        p.gamma_m = mo_defaults.gamma_m;
        p.z0 = mo_defaults.z0;
        amrex::ParmParse pp_abl("ABL");
        pp_abl.query("kappa", p.kappa);
        pp_abl.query("mo_beta_m", p.beta_m);
        pp_abl.query("mo_gamma_m", p.gamma_m);
        pp_abl.query("surface_roughness_z0", p.z0);
        if (p.model == TSSShearModel::weibrasseur) {
            pp_abl.query("wb_beta", p.wb_beta);
        }
    }
    if (!(p.z0 > 0.0_rt)) {
        amrex::Abort(
            where + "ABL.surface_roughness_z0 = " + std::to_string(p.z0) +
            " must be > 0");
    }
    if (p.model == TSSShearModel::weibrasseur) {
        // Any sign of beta is allowed, as in ABLVelWallFunc
        if (!std::isfinite(p.wb_beta)) {
            amrex::Abort(
                where + "ABL.wb_beta = " + std::to_string(p.wb_beta) +
                " must be finite");
        }
        if (print) {
            amrex::Print()
                << "TerrainTSSForcing: Wei-Brasseur wall model, beta = "
                << p.wb_beta << '\n';
        }
    }
    if (p.plane_stats && print) {
        amrex::Print() << "TerrainTSSForcing: plane statistics of the ABL "
                          "wall function (statistics = plane)\n";
    }
    return p;
}

void set_tss_plane_statistics(
    const CFDSim& sim, const std::string& where, TSSComputeOptions& opt)
{
    opt.plane_mo = nullptr;
    if (!opt.drag.plane_stats) {
        return;
    }
    if (!sim.physics_manager().contains(ABL::identifier())) {
        amrex::Abort(
            where + "TerrainTSSForcing.statistics = plane needs ABL in "
                    "incflo.physics");
    }
    const auto& wf = sim.physics_manager().get<ABL>().abl_wall_function();
    if (!wf.mo().use_mean_vel_mag) {
        amrex::Abort(
            where + "TerrainTSSForcing.statistics = plane needs "
                    "ABL.wall_shear_stress_type = nonlinear or weibrasseur "
                    "(u* from |<U_H>|, as in the TSS)");
    }
    {
        amrex::ParmParse pp("ABL");
        std::string abl_type = "moeng";
        pp.query("wall_shear_stress_type", abl_type);
        abl_type = amrex::toLower(abl_type);
        const std::string tss_type =
            (opt.drag.model == TSSShearModel::weibrasseur) ? "weibrasseur"
                                                           : "nonlinear";
        if (abl_type != tss_type) {
            amrex::Abort(
                where + "TerrainTSSForcing.statistics = plane needs "
                        "TerrainTSSForcing.shear_stress_type = " +
                tss_type + " to equal ABL.wall_shear_stress_type = " +
                abl_type);
        }
        std::string het_model;
        pp.query("wall_het_model", het_model);
        if (het_model == "mol") {
            amrex::Abort(
                where + "TerrainTSSForcing.statistics = plane does not "
                        "support ABL.wall_het_model = mol");
        }
    }
    opt.plane_mo = &wf.mo();
    opt.plane_wall_pos = wf.wall_position();
}

TSSThermalParams
read_tss_thermal_params(const CFDSim& sim, const std::string& where)
{
    TSSThermalParams th;
    th.active = true;
    {
        const MOData mo_defaults{};
        th.beta_h = mo_defaults.beta_h;
        th.gamma_h = mo_defaults.gamma_h;
    }
    {
        amrex::Vector<amrex::Real> gravity{0.0_rt, 0.0_rt, -9.81_rt};
        amrex::ParmParse pp("incflo");
        pp.queryarr("gravity", gravity);
        th.gravity = utils::vec_mag(gravity.data());
    }

    amrex::ParmParse pp("ABL");
    pp.query("mo_beta_h", th.beta_h);
    pp.query("mo_gamma_h", th.gamma_h);
    if (pp.contains("thermal_roughness_length")) {
        amrex::Print() << "WARNING: " << where
                       << "ABL.thermal_roughness_length is ignored; the "
                          "thermal roughness is ABL.surface_roughness_z0 (Q43)"
                       << '\n';
    }

    // Same precedence and defaults as ABLWallFunction (M25), no timetable
    auto& s = th.surface;
    if (pp.contains("surface_temp_flux")) {
        s.heat_flux = true;
        pp.get("surface_temp_flux", s.flux);
    } else if (pp.contains("surface_temp_timetable")) {
        amrex::Abort(
            where + "(S8): ABL.surface_temp_timetable is not supported; use "
                    "ABL.surface_temp_flux or ABL.surface_temp_rate");
    } else if (pp.contains("surface_temp_rate")) {
        s.heat_flux = false;
        pp.get("surface_temp_rate", s.rate);
        if (pp.contains("surface_temp_init")) {
            pp.get("surface_temp_init", s.init);
        } else {
            s.init = sim.transport_model().reference_temperature();
        }
        pp.query("surface_temp_rate_tstart", s.tstart);
    } else {
        s.heat_flux = true;
        s.flux = 0.0_rt;
    }
    return th;
}

void check_tss_scope(const CFDSim& sim, const std::string& where)
{
    if (sim.physics_manager().contains("OceanWaves")) {
        amrex::Abort(
            where + "OceanWaves terrain is not supported (S6); remove "
                    "OceanWaves or use DragForcing");
    }
    const auto& geom = sim.mesh().Geom(0);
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
}

// ---------------------------------------------------------------------------
// Timing (T15)
// ---------------------------------------------------------------------------

namespace {
amrex::Real wall_time()
{
    return static_cast<amrex::Real>(amrex::ParallelDescriptor::second());
}

constexpr const char* part_names[tss_part::count] = {
    "halo", "sample", "ysums", "drag", "source", "diagnostics"};
} // namespace

TSSPartTimer::TSSPartTimer(const bool enabled) : m_enabled(enabled)
{
    if (m_enabled) {
        m_last = wall_time();
    }
}

void TSSPartTimer::mark(const int p)
{
    if (!m_enabled) {
        return;
    }
    amrex::Gpu::streamSynchronize();
    const amrex::Real t = wall_time();
    m_times[p] += t - m_last;
    m_last = t;
}

std::string tss_state_name(const FieldState fstate)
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

void tss_report_timing(
    const std::string& caller,
    const int step,
    const int lev,
    const FieldState fstate,
    amrex::Vector<amrex::Real> times)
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
    os << caller << " timing: step " << step << " level " << lev << " state "
       << tss_state_name(fstate) << std::scientific << std::setprecision(3);
    for (int p = 0; p < tss_part::count; ++p) {
        os << ' ' << part_names[p] << ' ' << times[p];
    }
    os << " total " << times.back() << " s (max over ranks)\n";
    amrex::Print() << os.str();
}

// ---------------------------------------------------------------------------
// Level evaluation (B1-B5, D1-D3) and cache (Q34)
// ---------------------------------------------------------------------------

namespace {
//! (Re)allocate a per-level copy with the layout of like, ncomp, ng ghosts
amrex::MultiFab& ensure_halo(
    std::unique_ptr<amrex::MultiFab>& halo,
    const amrex::MultiFab& like,
    const int ncomp,
    const int ng)
{
    if (!halo || (halo->boxArray() != like.boxArray()) ||
        (halo->DistributionMap() != like.DistributionMap()) ||
        (halo->nGrow() != ng) || (halo->nComp() != ncomp)) {
        halo = std::make_unique<amrex::MultiFab>(
            like.boxArray(), like.DistributionMap(), ncomp, ng);
    }
    return *halo;
}

/** TerrainTSSForcing.statistics = plane on one level
 *
 *  Aborts unless the terrain-fluid cells form one row spanning x with the
 *  terrain at ABL.wall_position (flat terrain). True if the level has
 *  terrain-fluid cells: like ABLVelWallFunc, the plane MOData is used on
 *  every level, whatever the height of its first fluid row.
 */
bool use_plane_statistics(
    const amrex::Vector<amrex::Real>& sums,
    const int ncomp,
    const int nx,
    const int nk,
    const int k_lo,
    const amrex::Geometry& geom,
    const TerrainDrag& terrain,
    const TSSComputeOptions& opt,
    const int lev)
{
    namespace qc = tss_qc;
    if (!opt.drag.plane_stats) {
        return false;
    }
    const std::string where = "TerrainTSSForcing (statistics = plane): level " +
                              std::to_string(lev) + ": ";
    if (opt.plane_mo == nullptr) {
        amrex::Abort(where + "set_tss_plane_statistics was not called");
    }
    int row = -1;
    for (int kk = 0; kk < nk; ++kk) {
        int ncols = 0;
        for (int ii = 0; ii < nx; ++ii) {
            const std::size_t idx = (static_cast<std::size_t>(ii) * nk) + kk;
            ncols += (sums[(idx * ncomp) + qc::count] > 0.0_rt) ? 1 : 0;
        }
        if (ncols == 0) {
            continue;
        }
        if ((row >= 0) || (ncols != nx)) {
            amrex::Abort(
                where + "terrain-fluid cells must form one row spanning x "
                        "(flat terrain); row " +
                std::to_string(k_lo + kk) + " has " + std::to_string(ncols) +
                " of " + std::to_string(nx) + " columns");
        }
        row = kk;
    }
    if (row < 0) {
        return false;
    }

    const amrex::Real tol = 1.0e-6_rt * geom.CellSize(2);
    const auto col = make_terrain_column_host(terrain, geom, lev);
    const int ilo = geom.Domain().smallEnd(0);
    for (int ii = 0; ii < nx; ++ii) {
        const amrex::Real h = col.height(ilo + ii);
        if (std::abs(h - opt.plane_wall_pos) > tol) {
            amrex::Abort(
                where + "terrain height " + std::to_string(h) + " at i = " +
                std::to_string(ilo + ii) + " differs from ABL.wall_position = " +
                std::to_string(opt.plane_wall_pos));
        }
    }
    return true;
}
} // namespace

TerrainSurfaceLayer::TerrainSurfaceLayer(
    CFDSim& sim, const TerrainDrag& terrain)
    : m_sim(sim), m_terrain(terrain)
{
    const int nlev = sim.mesh().maxLevel() + 1;
    m_halo.resize(nlev);
    m_halo_theta.resize(nlev);
    m_halo_ut.resize(nlev);
    m_cache.resize(nlev);
    m_keys.resize(nlev);
}

void TerrainSurfaceLayer::invalidate()
{
    for (auto& key : m_keys) {
        key = CacheKey{};
    }
}

TSSLevelData& TerrainSurfaceLayer::cached(
    const int lev,
    const FieldState fstate,
    const TSSComputeOptions& opt,
    TSSPartTimer& timer)
{
    const auto sstate = field_impl::dof_state(fstate);
    const auto& vel_lev = m_sim.repo().get_field("velocity").state(sstate)(lev);
    auto& key = m_keys[lev];
    const int step = m_sim.time().time_index();
    if (key.valid && (key.step == step) && (key.state == sstate) &&
        (key.ba == vel_lev.boxArray()) &&
        (key.dm == vel_lev.DistributionMap())) {
        return m_cache[lev];
    }
    compute(lev, fstate, opt, m_cache[lev], timer);
    ++m_num_computes;
    key.valid = true;
    key.step = step;
    key.state = sstate;
    key.ba = vel_lev.boxArray();
    key.dm = vel_lev.DistributionMap();
    return m_cache[lev];
}

void TerrainSurfaceLayer::compute(
    const int lev,
    const FieldState fstate,
    const TSSComputeOptions& opt,
    TSSLevelData& data,
    TSSPartTimer& timer)
{
    namespace tf = tss_fields;
    namespace qc = tss_qc;
    auto& repo = m_sim.repo();
    const auto& time = m_sim.time();
    const auto& geom = m_sim.mesh().Geom(lev);
    const auto& domain = geom.Domain();
    const bool thermal = opt.thermal.active;
    data.k_range = tss_k_range(m_terrain, geom, lev);
    data.ny = domain.length(1);
    data.n_fallback = 0;
    data.groups.clear();
    data.used_halo_copy = false;
    data.skipped = true;
    data.thermal = thermal;
    data.plane = false;
    const int ilo = domain.smallEnd(0);
    const int nx = domain.length(0);
    const int k_lo = data.k_range.lo;
    const int nk = data.k_range.nk();
    if (nk <= 0) {
        return;
    }

    const auto sstate = field_impl::dof_state(fstate);
    auto& vel_state = repo.get_field("velocity").state(sstate);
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

    const TSSGeometry tg{make_terrain_column(m_terrain, geom, lev), opt.z1};

    // B1: read the state directly when its (filled) ghost cells cover the
    // stencil, else a copy with n_g filled ghost cells. Thermal (D1, Q35):
    // always one copy holding (u, theta).
    const int ng = tss_halo_width(opt.z1, geom);
    const amrex::Real t_s = (sstate == FieldState::New) ? time.new_time()
                                                        : time.current_time();
    const amrex::MultiFab* vsrc = &vel_lev;
    if (thermal) {
        data.used_halo_copy = true;
        auto& temp_state = repo.get_field("temperature").state(sstate);
        auto& hv = ensure_halo(m_halo[lev], vel_lev, AMREX_SPACEDIM, ng);
        auto& ht = ensure_halo(m_halo_theta[lev], vel_lev, 1, ng);
        auto& hut =
            ensure_halo(m_halo_ut[lev], vel_lev, AMREX_SPACEDIM + 1, ng);
        vel_state.fillpatch(lev, t_s, hv, amrex::IntVect(ng));
        temp_state.fillpatch(lev, t_s, ht, amrex::IntVect(ng));
        amrex::MultiFab::Copy(hut, hv, 0, 0, AMREX_SPACEDIM, ng);
        amrex::MultiFab::Copy(hut, ht, 0, AMREX_SPACEDIM, 1, ng);
        vsrc = &hut;
    } else {
        const auto& vng = vel_state.num_grow();
        data.used_halo_copy =
            opt.force_halo_copy || (ng > vng[0]) || (ng > vng[2]);
        if (data.used_halo_copy) {
            auto& halo = ensure_halo(m_halo[lev], vel_lev, AMREX_SPACEDIM, ng);
            vel_state.fillpatch(lev, t_s, halo, amrex::IntVect(ng));
            vsrc = &halo;
        }
    }
    timer.mark(tss_part::halo);

    // B2-B4 (and D1) and the per-cell quantities Q of B5b (and D2)
    const int ncomp = thermal ? qc::ncomp_thermal : qc::ncomp;
    data.q = amrex::MultiFab(
        vel_lev.boxArray(), vel_lev.DistributionMap(), ncomp, 0);
    data.q.setVal(0.0_rt);
    const auto& q_arrs = data.q.arrays();
    const auto& v_arrs = vsrc->const_arrays();
    const bool diag = opt.tss_diagnostics;
    const auto vel_out = diag ? repo.get_field(tf::velocity)(lev).arrays()
                              : amrex::MultiArray4<amrex::Real>{};
    const auto w_out = diag ? repo.get_field(tf::weight)(lev).arrays()
                            : amrex::MultiArray4<amrex::Real>{};
    const bool tsf_diag = thermal && repo.field_exists(tsf_fields::theta);
    const auto th_out = tsf_diag
                            ? repo.get_field(tsf_fields::theta)(lev).arrays()
                            : amrex::MultiArray4<amrex::Real>{};
    const bool cell_centre = opt.drag.plane_stats;

    amrex::ParallelFor(
        data.q, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
            const TSSCell m = tg.cell(i, k);
            // velocity, then theta (thermal only)
            amrex::Real U[AMREX_SPACEDIM + 1] = {0.0_rt};
            amrex::Real W = 0.0_rt;
            if (m.terrain_fluid()) {
                const auto& v = v_arrs[nbx];
                const int nsample = thermal ? AMREX_SPACEDIM + 1 : AMREX_SPACEDIM;
                bool fallback = false;
                if (cell_centre || (m.z1m == 0.0_rt)) {
                    // P_M is the cell centre (always with plane statistics,
                    // as ABLVelWallFunc / ABLTempWallFunc read the first cell)
                    W = 1.0_rt;
                    for (int n = 0; n < nsample; ++n) {
                        U[n] = v(i, j, k, n);
                    }
                } else {
                    W = thermal ? tss_sample<AMREX_SPACEDIM + 1>(
                                      v, tg.col, m.i0, j, m.k0, m.a, m.b, U)
                                : tss_sample(
                                      v, tg.col, m.i0, j, m.k0, m.a, m.b, U);
                    if (W == 0.0_rt) {
                        fallback = true;
                        for (int n = 0; n < nsample; ++n) {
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
                qa(i, j, k, qc::zeff) = cell_centre ? m.delta : m.zeff;
                qa(i, j, k, qc::q) = q;
                qa(i, j, k, qc::fallback) = fallback ? 1.0_rt : 0.0_rt;
                qa(i, j, k, qc::q4) = (q * q) * (q * q);
                if (thermal) {
                    // D1, D2: theta_M and q_M theta_M
                    qa(i, j, k, qc::theta) = U[AMREX_SPACEDIM];
                    qa(i, j, k, qc::qtheta) = q * U[AMREX_SPACEDIM];
                }
            }
            if (diag) {
                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                    vel_out[nbx](i, j, k, n) = U[n];
                }
                w_out[nbx](i, j, k) = W;
            }
            if (tsf_diag) {
                th_out[nbx](i, j, k) = U[AMREX_SPACEDIM];
            }
        });
    amrex::Gpu::streamSynchronize();
    timer.mark(tss_part::sample);

    // B5c-f (D3): y-line sums, means, span check, surface layer per (i, k)
    const auto sums = y_line_sums(data.q, domain, k_lo, data.k_range.hi);
    timer.mark(tss_part::ysums);
    const auto ngroup = static_cast<std::size_t>(nx) * nk;
    amrex::Vector<amrex::Real> cd_h(ngroup, 0.0_rt);
    amrex::Vector<amrex::Real> coef_h(3 * ngroup, 0.0_rt);
    data.ustar_h.assign(ngroup, 0.0_rt);
    data.heat_h.clear();
    if (thermal) {
        data.heat_h.assign(ngroup, tss_null_heat_model());
    }
    data.plane = use_plane_statistics(
        sums, ncomp, nx, nk, k_lo, geom, m_terrain, opt, lev);
    if (data.plane) {
        AMREX_ALWAYS_ASSERT(opt.plane_mo != nullptr);
    }
    const TSSSurfaceResult plane_res =
        data.plane ? tss_plane_surface_layer(*opt.plane_mo, opt.drag, thermal)
                   : TSSSurfaceResult{};
    const int mode = data.plane ? 1 : 0;
    if (data.plane && (data.reported_mode != mode)) {
        amrex::Print() << "TerrainTSSForcing: level " << lev
                       << " uses the ABL wall function's plane statistics "
                          "and the first-cell velocity\n";
        data.reported_mode = mode;
    }
    for (int ii = 0; ii < nx; ++ii) {
        for (int kk = 0; kk < nk; ++kk) {
            const std::size_t idx = (static_cast<std::size_t>(ii) * nk) + kk;
            const amrex::Real* s = &sums[idx * ncomp];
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
            if (data.plane) {
                if (thermal) {
                    g.theta = s[qc::theta] * inv_n;
                    g.qtheta = s[qc::qtheta] * inv_n;
                    g.heat = plane_res.heat;
                    data.heat_h[idx] = plane_res.heat_model;
                }
                g.drag = plane_res.drag;
            } else if (thermal) {
                g.theta = s[qc::theta] * inv_n;
                g.qtheta = s[qc::qtheta] * inv_n;
                TSSGroupMeans means;
                means.ut = g.ut;
                means.vt = g.vt;
                means.q = g.q;
                means.qut = g.qut;
                means.qvt = g.qvt;
                means.q4 = g.q4;
                means.zeff = g.zeff;
                means.theta = g.theta;
                means.qtheta = g.qtheta;
                // Q45: Theta0(t) at the time of the sampled fields
                const auto res =
                    tss_surface_layer(means, opt.drag, opt.thermal, t_s);
                g.drag = res.drag;
                g.heat = res.heat;
                data.heat_h[idx] = res.heat_model;
            } else {
                g.drag = tss_stress_coefficients(
                    g.ut, g.vt, g.q, g.qut, g.qvt, g.q4, g.zeff, opt.drag);
            }
            cd_h[idx] = g.drag.cd;
            coef_h[3 * idx] = g.drag.a;
            coef_h[(3 * idx) + 1] = g.drag.bx;
            coef_h[(3 * idx) + 2] = g.drag.by;
            data.ustar_h[idx] = g.drag.ustar;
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
    timer.mark(tss_part::drag);
}

} // namespace kynema_sgf::terraindrag
