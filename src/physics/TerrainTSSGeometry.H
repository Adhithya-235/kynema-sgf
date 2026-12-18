#ifndef TERRAINTSSGEOMETRY_H
#define TERRAINTSSGEOMETRY_H

#include <cmath>

#include "src/physics/TerrainColumn.H"
#include "AMReX_BoxArray.H"
#include "AMReX_Geometry.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf::terraindrag {

//! Per-cell geometry of a terrain-fluid cell (steps A3-A7); all zero (and
//! c = 1) for any other cell
struct TSSCell
{
    //! A3: solid neighbour below, west, east (n_V = n_w + n_e)
    int n_h{0};
    int n_w{0};
    int n_e{0};
    //! A2: cos and sin of the slope angle of the cell's own column
    amrex::Real c{1.0_rt};
    amrex::Real s{0.0_rt};
    //! A4: normal distance from the terrain plane
    amrex::Real delta{0.0_rt};
    //! A5: offset to the reference point and actual sampling distance
    amrex::Real z1m{0.0_rt};
    amrex::Real zeff{0.0_rt};
    //! A6: reference point (P_y = y_j)
    amrex::Real px{0.0_rt};
    amrex::Real pz{0.0_rt};
    //! A7: stencil low corner and fractions in [0, 1)
    int i0{0};
    int k0{0};
    amrex::Real a{0.0_rt};
    amrex::Real b{0.0_rt};

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
    terrain_fluid() const
    {
        return (n_h + n_w + n_e) > 0;
    }
};

/** Geometry of TerrainTSSForcing on one level (steps A2-A7)
 *
 *  Trivially copyable; captured by value in kernels. With a host column view
 *  (make_terrain_column_host) the same functions run on the host.
 */
struct TSSGeometry
{
    TerrainColumn col;
    //! Sampling distance z~_1 (the same length on all levels)
    amrex::Real z1{0.0_rt};

    //! A2: xi_i, and c_i = 1/sqrt(1 + xi^2), s_i = xi c_i; zero slope at the
    //! two domain-end columns whatever the x boundary condition
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void slope(
        const int i, amrex::Real& xi, amrex::Real& c, amrex::Real& s) const
    {
        if ((i <= col.ilo) || (i >= col.ilo + col.nx - 1)) {
            xi = 0.0_rt;
            c = 1.0_rt;
            s = 0.0_rt;
            return;
        }
        xi = (col.height(i + 1) - col.height(i - 1)) / (2.0_rt * col.dx);
        c = 1.0_rt / std::sqrt(1.0_rt + (xi * xi));
        s = xi * c;
    }

    //! A3-A7 for cell (i, k); a zero TSSCell unless it is a terrain-fluid cell
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE TSSCell
    cell(const int i, const int k) const
    {
        TSSCell m;
        if (!col.exists_k(k) || col.is_solid(i, k)) {
            return m;
        }
        m.n_h = (col.exists_k(k - 1) && col.is_solid(i, k - 1)) ? 1 : 0;
        m.n_w = (col.exists_x(i - 1) && col.is_solid(i - 1, k)) ? 1 : 0;
        m.n_e = (col.exists_x(i + 1) && col.is_solid(i + 1, k)) ? 1 : 0;
        if (!m.terrain_fluid()) {
            return m;
        }

        amrex::Real xi = 0.0_rt;
        slope(i, xi, m.c, m.s);
        const amrex::Real x = col.xlo + ((i + 0.5_rt) * col.dx);
        const amrex::Real z = col.zlo + ((k + 0.5_rt) * col.dz);
        m.delta = (z - col.height(i)) * m.c;
        m.z1m = amrex::max<amrex::Real>(0.0_rt, z1 - m.delta);
        m.zeff = m.delta + m.z1m;
        m.px = x - (m.z1m * m.s);
        m.pz = z + (m.z1m * m.c);

        // SamplingContainer::sample_field convention: subtract half a cell,
        // floor for the index, keep the remainder
        const amrex::Real xr = ((m.px - col.xlo) / col.dx) - 0.5_rt;
        const amrex::Real zr = ((m.pz - col.zlo) / col.dz) - 0.5_rt;
        m.i0 = static_cast<int>(std::floor(xr));
        m.k0 = static_cast<int>(std::floor(zr));
        m.a = xr - m.i0;
        m.b = zr - m.k0;
        return m;
    }
};

/** Step B2 (and D1): weighted bilinear sample at (i0 + a, j, k0 + b) of the
 *  NC components scomp .. scomp + NC - 1
 *
 *  Stencil cells that do not exist or are solid (column-array test) are left
 *  out and the remaining weights rescaled. With all four cells fluid this is
 *  the plain bilinear interpolation and W = 1. Returns W; if W = 0, out is
 *  not written (the caller falls back to the cell-centre value). The
 *  stencil, weights and W do not depend on NC, so velocity and temperature
 *  sampled together use exactly the same cells and weights.
 *  Arr is any type with operator()(i, j, k, n), e.g. amrex::Array4.
 */
template <int NC = AMREX_SPACEDIM, typename Arr>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real tss_sample(
    const Arr& v,
    const TerrainColumn& col,
    const int i0,
    const int j,
    const int k0,
    const amrex::Real a,
    const amrex::Real b,
    amrex::Real* out,
    const int scomp = 0)
{
    const amrex::Real w[4] = {
        (1.0_rt - a) * (1.0_rt - b), a * (1.0_rt - b), (1.0_rt - a) * b,
        a * b};
    const int di[4] = {0, 1, 0, 1};
    const int dk[4] = {0, 0, 1, 1};

    amrex::Real sum[NC] = {0.0_rt};
    amrex::Real wsum = 0.0_rt;
    int nfluid = 0;
    for (int c = 0; c < 4; ++c) {
        const int ii = i0 + di[c];
        const int kk = k0 + dk[c];
        if (col.exists_x(ii) && col.exists_k(kk) && !col.is_solid(ii, kk)) {
            ++nfluid;
            wsum += w[c];
            for (int n = 0; n < NC; ++n) {
                sum[n] += w[c] * v(ii, j, kk, scomp + n);
            }
        }
    }
    if (nfluid == 4) {
        for (int n = 0; n < NC; ++n) {
            out[n] = sum[n];
        }
        return 1.0_rt;
    }
    if (wsum > 0.0_rt) {
        for (int n = 0; n < NC; ++n) {
            out[n] = sum[n] / wsum;
        }
    }
    return wsum;
}

//! Height range k_lo..k_hi in which terrain-fluid cells can occur (§7 B5a)
struct TSSKRange
{
    int lo{0};
    int hi{-1};
    [[nodiscard]] int nk() const { return hi - lo + 1; }
};

//! Static geometry statistics of one level (checked once per init/regrid)
struct TSSGeometryStats
{
    amrex::Long n_terrain_fluid{0};
    amrex::Long n_bad_delta{0};
    amrex::Long n_outside_k{0};
    //! Terrain-fluid valid cells (all j) whose B2 stencil reads a cell outside
    //! the level's valid region, i.e. a ghost value interpolated from the
    //! coarser level (M21); counted only when a BoxArray is given and lev > 0
    amrex::Long n_coarse_fine{0};
    int max_reach{0};
    int halo_width{0};
    TSSKRange k_range;
};

//! TerrainTSSForcing.sampling_distance; aborts if missing or <= 0 (§5)
amrex::Real read_tss_sampling_distance();

//! §7 A7: n_g = ceil(z1 / min(dx, dz)) + 2
int tss_halo_width(amrex::Real z1, const amrex::Geometry& geom);

//! §7 B5a, from the host column array of level lev
TSSKRange
tss_k_range(const TerrainDrag& terrain, const amrex::Geometry& geom, int lev);

//! Terrain-fluid cell count, delta <= 0 count, cells outside k_lo..k_hi and
//! the largest stencil reach, over every (i, k) of the level domain (host).
//! With the level's BoxArray (and lev > 0), also n_coarse_fine.
TSSGeometryStats tss_geometry_stats(
    const TerrainDrag& terrain,
    const amrex::Geometry& geom,
    int lev,
    amrex::Real z1,
    const amrex::BoxArray* ba = nullptr);

//! Abort (steps A4, A7, B5a) if the static checks fail; prints one line,
//! including the coarse-fine stencil count (reported only, Q30)
void check_tss_geometry(
    const TerrainDrag& terrain,
    const amrex::Geometry& geom,
    int lev,
    amrex::Real z1,
    const amrex::BoxArray& ba);

//! Names of the TSS diagnostic output fields
namespace tss_fields {
inline constexpr const char* faces = "terrain_tss_faces";
inline constexpr const char* slope = "terrain_tss_slope";
inline constexpr const char* delta = "terrain_tss_delta";
inline constexpr const char* z1 = "terrain_tss_z1";
inline constexpr const char* zeff = "terrain_tss_zeff";
inline constexpr const char* ref_point = "terrain_tss_ref_point";
inline constexpr const char* velocity = "terrain_tss_velocity";
inline constexpr const char* weight = "terrain_tss_weight";
inline constexpr const char* cd = "terrain_tss_cd";
inline constexpr const char* ustar = "terrain_tss_ustar";
inline constexpr const char* stress = "terrain_tss_stress";
inline constexpr const char* source = "terrain_tss_source";
} // namespace tss_fields

//! Declare and register for output all TSS diagnostic fields
void declare_tss_fields(CFDSim& sim);

//! Names of the TerrainTSFForcing diagnostic output fields (Phase 9)
namespace tsf_fields {
//! theta at P_M (D1)
inline constexpr const char* theta = "terrain_tsf_theta";
//! Total surface temperature flux F_tot = -calc_theta (D4)
inline constexpr const char* flux = "terrain_tsf_flux";
//! Temperature source S^theta (D5)
inline constexpr const char* source = "terrain_tsf_source";
} // namespace tsf_fields

//! Declare and register for output all TSF diagnostic fields
void declare_tsf_fields(CFDSim& sim);

//! Zero the TSF diagnostic fields on level lev (after a column build)
void zero_tsf_fields(const FieldRepo& repo, int lev);

//! Fill the static geometry diagnostic fields on level lev
void fill_tss_geometry(
    const TerrainDrag& terrain,
    const amrex::Geometry& geom,
    int lev,
    amrex::Real z1,
    const FieldRepo& repo);

} // namespace kynema_sgf::terraindrag

#endif /* TERRAINTSSGEOMETRY_H */
