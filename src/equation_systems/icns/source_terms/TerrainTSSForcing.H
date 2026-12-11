#ifndef TERRAINTSSFORCING_H
#define TERRAINTSSFORCING_H

#include <memory>

#include "src/equation_systems/icns/MomentumSource.H"
#include "src/core/SimTime.H"
#include "src/CFDSim.H"
#include "src/physics/TerrainDrag.H"
#include "src/physics/TerrainTSSGeometry.H"
#include "AMReX_GpuContainers.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf::pde::icns {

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

//! y-means and drag of one (i, k) group of terrain-fluid cells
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
    //! T6); computed only when the group file is written, else 0
    amrex::Real sdotu{0.0_rt};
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
};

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
 *  The sign of B8 is the constant tss_source_sign in the .cpp.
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

    [[nodiscard]] const TSSLevelData& level_data(int lev) const
    {
        return m_level[lev];
    }

    [[nodiscard]] const TSSDragParams& drag_params() const { return m_drag; }

    [[nodiscard]] amrex::Real sampling_distance() const { return m_z1; }

private:
    void write_groups(int lev, FieldState fstate) const;

    //! T15: max over ranks of the wall-clock time per part, printed
    void report_timing(
        int lev, FieldState fstate, amrex::Vector<amrex::Real> times) const;

    const SimTime& m_time;
    const amrex::AmrCore& m_mesh;
    const FieldRepo& m_repo;
    //! Non-const for the B1 fillpatch into the halo copy
    Field& m_velocity;
    const terraindrag::TerrainDrag& m_terrain;

    //! Sampling distance z~_1
    amrex::Real m_z1{0.0_rt};
    TSSDragParams m_drag;

    bool m_diagnostics{false};
    bool m_force_halo_copy{false};
    //! > 0: print the fallback count and the wall-clock times (T15)
    int m_verbose{0};
    //! Steps between lines of terrain_tss_groups.txt (0: off)
    int m_group_interval{0};

    //! B1 halo copy per level, kept between evaluations to avoid reallocation
    mutable amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_halo;
    mutable amrex::Vector<TSSLevelData> m_level;
    mutable bool m_group_header_written{false};
};

} // namespace kynema_sgf::pde::icns

#endif /* TERRAINTSSFORCING_H */
