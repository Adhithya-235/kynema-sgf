#ifndef TERRAINSURFACELAYER_H
#define TERRAINSURFACELAYER_H

#include <memory>
#include <string>
#include <vector>

#include "src/core/FieldDescTypes.H"
#include "src/physics/TerrainTSSGeometry.H"
#include "src/wind_energy/MOData.H"
#include "src/wind_energy/ShearStress.H"
#include "AMReX_BoxArray.H"
#include "AMReX_DistributionMapping.H"
#include "AMReX_GpuContainers.H"
#include "AMReX_MultiFab.H"
#include "AMReX_REAL.H"
#include "AMReX_Vector.H"

using namespace amrex::literals;

namespace kynema_sgf {
class CFDSim;
} // namespace kynema_sgf

/** \file TerrainSurfaceLayer.H
 *
 *  Code shared by TerrainTSSForcing (momentum) and TerrainTSFForcing
 *  (temperature) on x-z tilted terrain: sampling at the reference point
 *  (B1-B4, D1), y-line sums (B5c, D2) and the per-(i, k) surface layer
 *  (B5e, D3). With temperature active (TerrainTSFForcing listed) both
 *  classes read one cached evaluation per (step, state, level) (Q34).
 */

namespace kynema_sgf::terraindrag {

//! Wall-stress model of the TSS forcing, TerrainTSSForcing.shear_stress_type
enum class TSSShearModel { nonlinear, weibrasseur };

//! Surface-layer constants for the drag coefficient (§5)
struct TSSDragParams
{
    amrex::Real kappa{0.41_rt};
    amrex::Real beta_m{19.0_rt};
    amrex::Real gamma_m{5.0_rt};
    //! Roughness length, ABL.surface_roughness_z0
    amrex::Real z0{0.1_rt};
    TSSShearModel model{TSSShearModel::nonlinear};
    //! Wei-Brasseur fluctuation weight, ABL.wb_beta
    amrex::Real wb_beta{1.0_rt};
    //! TerrainTSSForcing.statistics = plane (flat terrain): do what
    //! ABLVelWallFunc / ABLTempWallFunc do, i.e. the plane MOData of the ABL
    //! wall function on every level and the first-cell (cell-centre)
    //! velocity and theta instead of the sample at P_M
    bool plane_stats{false};
};

/** u*, C_D and stress coefficients of one (i, k) group (§7 B5e)
 *
 *  The terrain-frame stress of a member cell is
 *  tau~ = A (q u~, q v~) + (Bx, By). Nonlinear: A = C_D, B = 0.
 *  Wei-Brasseur: A = u*^2 beta / rms(F_h'),
 *  B = u*^2 (M - beta <F_h> / rms(F_h')). In both, C_D = u*^2 / |<F_h>| and
 *  the y-mean of tau~ is C_D <F_h>.
 */
struct TSSDragResult
{
    static constexpr int ok = 0;
    //! Mean speed |<U~_H>| <= EPS: C_D = 0
    static constexpr int small_speed = 1;
    //! D = |<q U~_H>| <= EPS: C_D = 0
    static constexpr int small_flux = 2;
    //! Wei-Brasseur only: rms(F_h') below the floor, so A = 0 and
    //! tau~ = u*^2 M (the source is still applied)
    static constexpr int no_fluctuation = 3;

    amrex::Real ustar{0.0_rt};
    amrex::Real cd{0.0_rt};
    amrex::Real a{0.0_rt};
    amrex::Real bx{0.0_rt};
    amrex::Real by{0.0_rt};
    int flag{ok};
};

/** Surface temperature condition, read as ABLWallFunction reads it (M25)
 *
 *  ABL.surface_temp_flux (heat-flux mode), else ABL.surface_temp_rate with
 *  surface_temp_init and surface_temp_rate_tstart (surface-temperature
 *  mode), else heat flux 0. The timetable mode is not supported (Q36).
 */
struct TSSSurfaceCondition
{
    //! MOData::ThetaCalcType::HEAT_FLUX (else SURFACE_TEMPERATURE)
    bool heat_flux{true};
    //! Q0, heat-flux mode
    amrex::Real flux{0.0_rt};
    //! Theta0(t) = init + rate max(t - tstart, 0) / 3600 (rate in K/h)
    amrex::Real rate{0.0_rt};
    amrex::Real init{300.0_rt};
    amrex::Real tstart{0.0_rt};

    [[nodiscard]] amrex::Real surface_temperature(amrex::Real t) const;

    //! Set alg_type and surf_temp_flux (heat-flux mode) or surf_temp
    void apply(MOData& mo, amrex::Real t) const;
};

//! Non-neutral surface layer of the TSF (D3); inactive: neutral (S5)
struct TSSThermalParams
{
    //! TerrainTSFForcing is listed in Temperature.source_terms
    bool active{false};
    //! ABL.mo_beta_h, ABL.mo_gamma_h (MOData defaults, Q39)
    amrex::Real beta_h{11.6_rt};
    amrex::Real gamma_h{5.0_rt};
    //! |incflo.gravity|
    amrex::Real gravity{9.81_rt};
    TSSSurfaceCondition surface;
};

//! Heat part of the surface layer of one group (D3)
struct TSSHeatResult
{
    static constexpr int ok = 0;
    //! A momentum guard of B5e fired, no MOData: C_Theta = 0
    static constexpr int no_surface_layer = 1;
    //! ShearStressNonlinear::flux_resolved is false: C_Theta = 0 (Q37)
    static constexpr int unresolved = 2;

    //! Obukhov length L
    amrex::Real obukhov{0.0_rt};
    //! Surface temperature Theta0 and heat flux Q0 (one of them prescribed)
    amrex::Real theta0{0.0_rt};
    amrex::Real q0{0.0_rt};
    //! C_Theta = Q0 / (<q theta> - <q> Theta0) (0 if not resolved)
    amrex::Real ctheta{0.0_rt};
    int flag{no_surface_layer};
};

//! y-means of one (i, k) group (B5c, D2); theta, qtheta used if thermal
struct TSSGroupMeans
{
    amrex::Real ut{0.0_rt};
    amrex::Real vt{0.0_rt};
    amrex::Real q{0.0_rt};
    amrex::Real qut{0.0_rt};
    amrex::Real qvt{0.0_rt};
    amrex::Real q4{0.0_rt};
    amrex::Real zeff{0.0_rt};
    amrex::Real theta{0.0_rt};
    amrex::Real qtheta{0.0_rt};
};

//! ShearStressNonlinear whose calc_theta is 0 (groups without heat model)
ShearStressNonlinear tss_null_heat_model();

//! Shared surface layer of one group (D3)
struct TSSSurfaceResult
{
    TSSDragResult drag;
    TSSHeatResult heat;
    //! Temperature model of the group; calc_theta(q, theta) = -F_tot (M23)
    ShearStressNonlinear heat_model{tss_null_heat_model()};
};

/** §7 B5e for one group, from its y-means
 *
 *  Fills MOData as ABLWallFunction::update_umean does for the nonlinear
 *  model (u* from |<U~_H>|, neutral), and takes C_D = utau^2 / S_mag from
 *  ShearStressNonlinear, so that its stress utau^2 q u~ / S_mag = C_D q u~
 *  (A = C_D, B = 0). params.model is ignored. Aborts if zeff <= z0.
 */
TSSDragResult tss_drag_coefficient(
    amrex::Real ut_mean,
    amrex::Real vt_mean,
    amrex::Real q_mean,
    amrex::Real qut_mean,
    amrex::Real qvt_mean,
    amrex::Real zeff_mean,
    const TSSDragParams& params);

/** §7 B5e for params.model
 *
 *  Nonlinear: the result of tss_drag_coefficient. Wei-Brasseur: the same u*
 *  and C_D, with A and B from ShearStressWeiBrasseur filled from the same
 *  means and <|F_h|^2> = q4_mean (the y-mean of q^4).
 */
TSSDragResult tss_stress_coefficients(
    amrex::Real ut_mean,
    amrex::Real vt_mean,
    amrex::Real q_mean,
    amrex::Real qut_mean,
    amrex::Real qvt_mean,
    amrex::Real q4_mean,
    amrex::Real zeff_mean,
    const TSSDragParams& params);

/** D3: the shared surface layer of one group at time t
 *
 *  Inactive thermal: drag = tss_stress_coefficients (neutral, S5), no heat
 *  model. Active: the same MOData additionally gets theta_mean = <theta>,
 *  Stheta_mean = <q theta>, z0t = z0, beta_h, gamma_h, gravity and the
 *  surface condition at t; one update_fluxes() gives u*, L and Theta0 or
 *  Q0; drag from the same stress code; heat model ShearStressNonlinear.
 */
TSSSurfaceResult tss_surface_layer(
    const TSSGroupMeans& means,
    const TSSDragParams& drag,
    const TSSThermalParams& thermal,
    amrex::Real t);

/** Surface layer from the plane MOData of the ABL wall function
 *  (TerrainTSSForcing.statistics = plane)
 *
 *  Uses mo as filled by ABLWallFunction::update_umean (u*, L, <F_h>,
 *  <|F_h|^2>, <theta>, <|U| theta>, surface condition), so that the stress
 *  is the one of ABLVelWallFunc and, if thermal, the heat model the one of
 *  ABLTempWallFunc. Same guards as tss_surface_layer.
 */
TSSSurfaceResult tss_plane_surface_layer(
    const MOData& mo, const TSSDragParams& drag, bool thermal);

//! TerrainTSSForcing.shear_stress_type and the ABL surface-layer constants;
//! aborts naming where; prints the WB model once if print
TSSDragParams read_tss_drag_params(const std::string& where, bool print);

//! ABL / incflo inputs of the non-neutral surface layer (active = true)
TSSThermalParams
read_tss_thermal_params(const CFDSim& sim, const std::string& where);

//! Scope checks S2, S4, S6 and z not periodic; aborts naming where
void check_tss_scope(const CFDSim& sim, const std::string& where);

//! Components of the per-cell array Q (§7 B5b, D2)
namespace tss_qc {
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
//! Thermal only (D2)
constexpr int theta = 9;
constexpr int qtheta = 10;
constexpr int ncomp_thermal = 11;
} // namespace tss_qc

//! y-means, drag and heat of one (i, k) group of terrain-fluid cells
struct TSSGroup
{
    int i{0};
    int k{0};
    amrex::Real ut{0.0_rt};
    amrex::Real vt{0.0_rt};
    amrex::Real q{0.0_rt};
    amrex::Real qut{0.0_rt};
    amrex::Real qvt{0.0_rt};
    //! y-mean of q^4 = |F_h|^2
    amrex::Real q4{0.0_rt};
    amrex::Real zeff{0.0_rt};
    TSSDragResult drag;
    //! y-mean of S.U (source times cell-centre velocity of the state used,
    //! T6); computed only when the TSS group file is written, else 0
    amrex::Real sdotu{0.0_rt};
    //! Thermal only (D2, D3)
    amrex::Real theta{0.0_rt};
    amrex::Real qtheta{0.0_rt};
    TSSHeatResult heat;
    //! y-means of F_tot and S^theta (U4, U5); only when the TSF group file
    //! is written, else 0
    amrex::Real fmean{0.0_rt};
    amrex::Real smean{0.0_rt};
};

//! Results of the last evaluation on one level
struct TSSLevelData
{
    terraindrag::TSSKRange k_range;
    int ny{0};
    //! No box of the level intersects k_lo..k_hi: nothing was done (P8-D2)
    bool skipped{false};
    //! Cells that used the cell-centre fallback (W = 0, step B2; T9)
    amrex::Long n_fallback{0};
    //! B1 used the fillpatched halo copy instead of the state itself
    bool used_halo_copy{false};
    //! Groups containing terrain-fluid cells
    amrex::Vector<TSSGroup> groups;
    //! C_D per (i, k), index (i - ilo) * nk + (k - k_lo) (B5f, device)
    amrex::Gpu::DeviceVector<amrex::Real> cd;
    //! (A, Bx, By) per (i, k), at 3 * ((i - ilo) * nk + (k - k_lo)) (device)
    amrex::Gpu::DeviceVector<amrex::Real> coef;
    //! u* per (i, k) (host)
    amrex::Vector<amrex::Real> ustar_h;
    //! Q of the last evaluation (no ghost cells)
    amrex::MultiFab q;
    //! Thermal evaluation (theta in Q, heat models filled)
    bool thermal{false};
    //! Temperature model per (i, k), same index as cd (host, D3)
    std::vector<ShearStressNonlinear> heat_h;
    //! Last evaluation used the plane statistics of the ABL wall function
    bool plane{false};
    //! Mode last reported for this level (-1: none, 0: y-line, 1: plane)
    int reported_mode{-1};
};

//! Parts of one evaluation timed for T15
namespace tss_part {
constexpr int halo = 0;
constexpr int sample = 1;
constexpr int ysums = 2;
constexpr int drag = 3;
constexpr int source = 4;
constexpr int diagnostics = 5;
constexpr int count = 6;
} // namespace tss_part

//! Wall-clock time per part of one evaluation; does nothing unless enabled
class TSSPartTimer
{
public:
    explicit TSSPartTimer(bool enabled);

    //! Charge the time since the previous mark to part p
    void mark(int p);

    [[nodiscard]] bool enabled() const { return m_enabled; }

    [[nodiscard]] const amrex::Vector<amrex::Real>& times() const
    {
        return m_times;
    }

private:
    bool m_enabled{false};
    amrex::Real m_last{0.0_rt};
    amrex::Vector<amrex::Real> m_times =
        amrex::Vector<amrex::Real>(tss_part::count, 0.0_rt);
};

//! "new", "old", "nph" or "other"
std::string tss_state_name(FieldState fstate);

//! T15: print the max over ranks of the wall-clock time per part (collective)
void tss_report_timing(
    const std::string& caller,
    int step,
    int lev,
    FieldState fstate,
    amrex::Vector<amrex::Real> times);

//! Options of one evaluation (same for both classes in thermal mode)
struct TSSComputeOptions
{
    //! Sampling distance z~_1
    amrex::Real z1{0.0_rt};
    TSSDragParams drag;
    //! thermal.active selects D1-D3
    TSSThermalParams thermal;
    //! B1 copy even when the state's ghost cells suffice (non-thermal)
    bool force_halo_copy{false};
    //! Write terrain_tss_velocity and terrain_tss_weight
    bool tss_diagnostics{false};
    //! drag.plane_stats: MOData of the ABL wall function and its
    //! ABL.wall_position (set by set_tss_plane_statistics)
    const MOData* plane_mo{nullptr};
    amrex::Real plane_wall_pos{0.0_rt};
};

/** drag.plane_stats: point opt at the MOData of the ABL wall function
 *
 *  Aborts naming where unless ABL is a physics, ABL.wall_shear_stress_type
 *  equals TerrainTSSForcing.shear_stress_type (nonlinear or weibrasseur)
 *  and ABL.wall_het_model is not mol
 */
void set_tss_plane_statistics(
    const CFDSim& sim, const std::string& where, TSSComputeOptions& opt);

/** Sampling, y-sums and surface layer of TerrainTSSForcing and
 *  TerrainTSFForcing (owned by TerrainDrag)
 */
class TerrainSurfaceLayer
{
public:
    TerrainSurfaceLayer(CFDSim& sim, const TerrainDrag& terrain);

    /** B1-B5 (and D1-D3 if opt.thermal.active) of level lev for state
     *  fstate into data, without caching. Writes terrain_tsf_theta if
     *  thermal and the field exists.
     */
    void compute(
        int lev,
        FieldState fstate,
        const TSSComputeOptions& opt,
        TSSLevelData& data,
        TSSPartTimer& timer);

    /** Thermal evaluation through the cache (Q34)
     *
     *  Key: time index, dof_state(fstate), level, BoxArray and
     *  DistributionMapping of the velocity. Computed by the first caller,
     *  reused by the next.
     */
    TSSLevelData& cached(
        int lev,
        FieldState fstate,
        const TSSComputeOptions& opt,
        TSSPartTimer& timer);

    //! Last cached result on level lev
    [[nodiscard]] TSSLevelData& cached_level(int lev) { return m_cache[lev]; }

    //! Forget all cached results (regrid)
    void invalidate();

    //! Number of cache misses (computations) so far
    [[nodiscard]] long num_cache_computes() const { return m_num_computes; }

private:
    struct CacheKey
    {
        bool valid{false};
        int step{-1};
        FieldState state{FieldState::Old};
        amrex::BoxArray ba;
        amrex::DistributionMapping dm;
    };

    CFDSim& m_sim;
    const TerrainDrag& m_terrain;

    //! B1 copies per level, kept between evaluations to avoid reallocation:
    //! velocity (non-thermal copy path, and thermal), temperature, (u, theta)
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_halo;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_halo_theta;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_halo_ut;

    amrex::Vector<TSSLevelData> m_cache;
    amrex::Vector<CacheKey> m_keys;
    long m_num_computes{0};
};

} // namespace kynema_sgf::terraindrag

#endif /* TERRAINSURFACELAYER_H */
