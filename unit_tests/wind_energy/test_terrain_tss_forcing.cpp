#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <memory>
#include <numbers>
#include <sstream>
#include <string>
#include <utility>

#include "ks_test_utils/MeshTest.H"
#include "src/equation_systems/icns/source_terms/TerrainTSSForcing.H"
#include "src/physics/TerrainColumn.H"
#include "src/physics/TerrainDrag.H"
#include "src/physics/TerrainTSSGeometry.H"
#include "src/wind_energy/MOData.H"
#include "src/wind_energy/ShearStress.H"
#include "AMReX_FArrayBox.H"
#include "AMReX_ParReduce.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf_tests {

namespace {
using kynema_sgf::pde::icns::TSSDragParams;
using kynema_sgf::pde::icns::TSSDragResult;
using kynema_sgf::terraindrag::TerrainColumn;
using kynema_sgf::terraindrag::TSSCell;
using kynema_sgf::terraindrag::TSSGeometry;
namespace tf = kynema_sgf::terraindrag::tss_fields;

constexpr int nx = 32;
constexpr int ny = 8;
constexpr int nz = 16;
constexpr amrex::Real two_pi = 2.0_rt * std::numbers::pi_v<amrex::Real>;

//! Host column view on h, unit cells unless dx is given
TerrainColumn host_column(
    const amrex::Vector<amrex::Real>& h,
    const bool periodic,
    const amrex::Real dx = 1.0_rt)
{
    TerrainColumn col;
    col.h = h.data();
    col.nx = static_cast<int>(h.size());
    col.ilo = 0;
    col.nz = nz;
    col.klo = 0;
    col.zlo = 0.0_rt;
    col.dz = 1.0_rt;
    col.periodic_x = periodic;
    col.xlo = 0.0_rt;
    col.dx = dx;
    return col;
}

//! cos^2 ridge sampled at the cell centres x = i + 0.5
amrex::Vector<amrex::Real> ridge_heights()
{
    amrex::Vector<amrex::Real> h(nx);
    for (int i = 0; i < nx; ++i) {
        const amrex::Real s = ((i + 0.5_rt) - 16.0_rt) / 8.0_rt;
        const amrex::Real c =
            std::cos(0.5_rt * std::numbers::pi_v<amrex::Real> * s);
        h[i] = 2.1_rt + ((std::abs(s) < 1.0_rt) ? (5.0_rt * c * c) : 0.0_rt);
    }
    return h;
}

//! Smooth velocity, periodic in x and y, varying in y (cell centre x, y, z)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
vel_fn(const int n, const amrex::Real x, const amrex::Real y, const amrex::Real z)
{
    const amrex::Real ax = two_pi * x / nx;
    const amrex::Real ay = two_pi * y / ny;
    if (n == 0) {
        return 1.0_rt + (0.1_rt * z) + (0.3_rt * std::sin(ax)) +
               (0.4_rt * std::cos(ay));
    }
    if (n == 1) {
        return 0.5_rt + (0.2_rt * std::cos(ax)) + (0.02_rt * z) +
               (0.3_rt * std::sin(ay));
    }
    return (0.4_rt * std::sin(ax + 0.3_rt)) + (0.01_rt * z);
}

//! vel_fn at the centre of cell (i, j, k) of a level with cubic cells of size
//! h and nxl x nyl cells in x, y, with i and j wrapped into the domain;
//! w = 0 if zero_w (then u > 0 and v > 0 everywhere)
struct AnalyticVelocity
{
    amrex::Real h{1.0_rt};
    int nxl{nx};
    int nyl{ny};
    bool zero_w{false};

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
    operator()(const int i, const int j, const int k, const int n) const
    {
        if (zero_w && (n == 2)) {
            return 0.0_rt;
        }
        const int iw = ((i % nxl) + nxl) % nxl;
        const int jw = ((j % nyl) + nyl) % nyl;
        return vel_fn(n, (iw + 0.5_rt) * h, (jw + 0.5_rt) * h, (k + 0.5_rt) * h);
    }
};

//! The same velocity in every cell
struct UniformVelocity
{
    amrex::Real u[AMREX_SPACEDIM]{0.0_rt};

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
    operator()(const int /*i*/, const int /*j*/, const int /*k*/, const int n)
        const
    {
        return u[n];
    }
};

//! B7-B8 with the sign of §7 B8, from the terrain-frame stress tau~
//! (terrain_tss_stress) and the cell geometry
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void expected_source(
    const TSSCell& m,
    const amrex::Real taut_x,
    const amrex::Real taut_y,
    const amrex::Real dx,
    const amrex::Real dz,
    amrex::Real* S)
{
    const amrex::Real fh = m.n_h / dz;
    const amrex::Real fv = (m.n_w + m.n_e) / dx;
    S[0] = -fh * (m.c * taut_x);
    S[1] = -(fh + fv) * taut_y;
    S[2] = -fv * (m.s * taut_x);
}

//! |a - b| > rtol |b| (so b = 0 requires a = 0)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Long
differs(const amrex::Real a, const amrex::Real b, const amrex::Real rtol)
{
    return static_cast<amrex::Long>(std::abs(a - b) > rtol * std::abs(b));
}

//! Terrain file sampled at the cell centres x = i + 0.5 (dx = 1), wrapped
//! periodically, so bilinear interpolation returns h[i] exactly
void write_column_terrain(
    const std::string& fname, const amrex::Vector<amrex::Real>& h)
{
    if (amrex::ParallelDescriptor::IOProcessor()) {
        constexpr int pad = 4;
        const amrex::Vector<amrex::Real> ys{{-1.0_rt, 9.0_rt}};
        std::ofstream os(fname);
        os << std::setprecision(17);
        os << (nx + (2 * pad)) << "\n" << ys.size() << "\n";
        for (int i = -pad; i < nx + pad; ++i) {
            os << (i + 0.5_rt) << "\n";
        }
        for (const auto y : ys) {
            os << y << "\n";
        }
        for (int i = -pad; i < nx + pad; ++i) {
            const amrex::Real hi = h[(i + nx) % nx];
            for (int n = 0; n < static_cast<int>(ys.size()); ++n) {
                os << hi << "\n";
            }
        }
    }
    amrex::ParallelDescriptor::Barrier();
}

//! Reference MOData filled as ABLWallFunction::update_umean fills it for the
//! nonlinear model (neutral), from the means of the first-cell row
kynema_sgf::MOData wall_function_modata(
    const amrex::Real u,
    const amrex::Real v,
    const amrex::Real wspd,
    const amrex::Real su,
    const amrex::Real sv,
    const amrex::Real zref,
    const TSSDragParams& p)
{
    kynema_sgf::MOData mo{};
    mo.kappa = p.kappa;
    mo.beta_m = p.beta_m;
    mo.gamma_m = p.gamma_m;
    mo.z0 = p.z0;
    mo.z0t = p.z0;
    mo.zref = zref;
    mo.use_mean_vel_mag = true;
    mo.alg_type = kynema_sgf::MOData::ThetaCalcType::HEAT_FLUX;
    mo.surf_temp_flux = 0.0_rt;
    mo.vel_mean = {u, v, 0.0_rt};
    mo.vmag_mean = wspd;
    mo.Su_mean = su;
    mo.Sv_mean = sv;
    mo.FhFh_mean = 0.0_rt;
    mo.Stheta_mean = 0.0_rt;
    mo.theta_mean = 300.0_rt;
    mo.vmean_mag = std::sqrt((u * u) + (v * v));
    mo.update_fluxes();
    return mo;
}
} // namespace

// ---------------------------------------------------------------------------
// Phase 4: geometry (A2-A7)
// ---------------------------------------------------------------------------

// T2: uniform slope h = 2.2 + sigma x on cells with dx = 2 dz
TEST(TSSGeometryHost, uniform_slope)
{
    constexpr int ncol = 16;
    constexpr amrex::Real dx = 2.0_rt;
    constexpr amrex::Real sigma = 0.25_rt;
    amrex::Vector<amrex::Real> h(ncol);
    for (int i = 0; i < ncol; ++i) {
        h[i] = 2.2_rt + (sigma * ((i + 0.5_rt) * dx));
    }
    const TSSGeometry tg{host_column(h, false, dx), 2.5_rt};
    const amrex::Real phi = std::atan(sigma);
    constexpr amrex::Real tol = 1.0e-12_rt;

    int n_checked = 0;
    for (int i = 0; i < ncol; ++i) {
        amrex::Real xi = 0.0_rt;
        amrex::Real c = 0.0_rt;
        amrex::Real s = 0.0_rt;
        tg.slope(i, xi, c, s);
        if ((i == 0) || (i == ncol - 1)) {
            EXPECT_EQ(xi, 0.0_rt);
            EXPECT_EQ(c, 1.0_rt);
            EXPECT_EQ(s, 0.0_rt);
            continue;
        }
        EXPECT_NEAR(xi, sigma, tol);
        EXPECT_NEAR(c, std::cos(phi), tol);
        EXPECT_NEAR(s, std::sin(phi), tol);

        const amrex::Real x = (i + 0.5_rt) * dx;
        for (int k = 0; k < nz; ++k) {
            const TSSCell m = tg.cell(i, k);
            if (!m.terrain_fluid()) {
                continue;
            }
            ++n_checked;
            const amrex::Real z = k + 0.5_rt;
            EXPECT_GT(m.delta, 0.0_rt);
            EXPECT_NEAR(m.delta, (z - h[i]) * std::cos(phi), tol);
            EXPECT_NEAR(m.zeff, amrex::max<amrex::Real>(m.delta, 2.5_rt), tol);
            // Normal distance of P from the plane through (x_i, h_i)
            const amrex::Real dist =
                ((m.pz - h[i]) - (sigma * (m.px - x))) * std::cos(phi);
            EXPECT_NEAR(dist, m.zeff, tol);
            // P lies on the normal through the cell centre
            EXPECT_NEAR(m.px - x, -m.z1m * std::sin(phi), tol);
            // A7 index and fractions
            EXPECT_GE(m.a, 0.0_rt);
            EXPECT_LT(m.a, 1.0_rt);
            EXPECT_GE(m.b, 0.0_rt);
            EXPECT_LT(m.b, 1.0_rt);
            EXPECT_NEAR(m.i0 + m.a, (m.px / dx) - 0.5_rt, tol);
            EXPECT_NEAR(m.k0 + m.b, m.pz - 0.5_rt, tol);
        }
    }
    EXPECT_GT(n_checked, 0);
}

// T3 (geometry part): flat terrain
TEST(TSSGeometryHost, flat)
{
    const amrex::Vector<amrex::Real> h(nx, 5.3_rt);
    const TSSGeometry tg{host_column(h, true), 2.5_rt};
    for (int i = 0; i < nx; ++i) {
        for (int k = 0; k < nz; ++k) {
            const TSSCell m = tg.cell(i, k);
            EXPECT_EQ(m.n_w + m.n_e, 0);
            EXPECT_EQ(m.n_h, (k == 5) ? 1 : 0);
            if (k != 5) {
                continue;
            }
            EXPECT_EQ(m.c, 1.0_rt);
            EXPECT_EQ(m.s, 0.0_rt);
            EXPECT_NEAR(m.delta, 0.2_rt, 1.0e-12_rt);
            EXPECT_NEAR(m.z1m, 2.3_rt, 1.0e-12_rt);
            EXPECT_NEAR(m.zeff, 2.5_rt, 1.0e-12_rt);
            EXPECT_EQ(m.px, i + 0.5_rt);
            EXPECT_NEAR(m.pz, 7.8_rt, 1.0e-12_rt);
            EXPECT_EQ(m.i0, i);
            EXPECT_EQ(m.a, 0.0_rt);
            EXPECT_EQ(m.k0, 7);
            EXPECT_NEAR(m.b, 0.3_rt, 1.0e-12_rt);
        }
    }

    // delta >= z1: P is the cell centre
    const TSSGeometry near{host_column(h, true), 0.1_rt};
    const TSSCell m = near.cell(3, 5);
    EXPECT_EQ(m.z1m, 0.0_rt);
    EXPECT_EQ(m.px, 3.5_rt);
    EXPECT_EQ(m.pz, 5.5_rt);
}

// A3 branches that F/S/R do not reach: a notch (n_W = n_E = 1) and steps
// (n_H with n_W or n_E in the same cell)
TEST(TSSGeometryHost, notch_and_step)
{
    amrex::Vector<amrex::Real> h(nx, 3.2_rt);
    h[10] = 1.2_rt;
    for (int i = 20; i < 24; ++i) {
        h[i] = 6.2_rt;
    }
    const TSSGeometry tg{host_column(h, true), 1.5_rt};
    const auto solid = [&h](int i, int k) {
        return (k >= 0) && ((k + 0.5_rt) <= h[(i + nx) % nx]);
    };

    int n_notch = 0;
    int n_step_w = 0;
    int n_step_e = 0;
    for (int i = 0; i < nx; ++i) {
        for (int k = 0; k < nz; ++k) {
            const TSSCell m = tg.cell(i, k);
            const bool fluid = !solid(i, k);
            const int nh = (fluid && solid(i, k - 1)) ? 1 : 0;
            const int nw = (fluid && solid(i - 1, k)) ? 1 : 0;
            const int ne = (fluid && solid(i + 1, k)) ? 1 : 0;
            EXPECT_EQ(m.n_h, nh) << "i = " << i << ", k = " << k;
            EXPECT_EQ(m.n_w, nw) << "i = " << i << ", k = " << k;
            EXPECT_EQ(m.n_e, ne) << "i = " << i << ", k = " << k;
            n_notch += static_cast<int>((nw == 1) && (ne == 1));
            n_step_w += static_cast<int>((nh == 1) && (nw == 1));
            n_step_e += static_cast<int>((nh == 1) && (ne == 1));
            if (m.terrain_fluid()) {
                EXPECT_GT(m.delta, 0.0_rt);
            }
        }
    }
    EXPECT_GT(n_notch, 0);
    EXPECT_GT(n_step_w, 0);
    EXPECT_GT(n_step_e, 0);
}

// ---------------------------------------------------------------------------
// Phase 5: sampling at P (B2)
// ---------------------------------------------------------------------------

namespace {
//! Host FAB over i = -2..nx+1, j = 0..1, k = -2..nz+1 filled with f(i, j, k, n)
template <typename F>
amrex::FArrayBox host_fab(const F& f)
{
    const amrex::Box bx(
        amrex::IntVect(-2, 0, -2), amrex::IntVect(nx + 1, 1, nz + 1));
    amrex::FArrayBox fab(bx, AMREX_SPACEDIM, amrex::The_Cpu_Arena());
    const auto arr = fab.array();
    for (int k = -2; k <= nz + 1; ++k) {
        for (int j = 0; j <= 1; ++j) {
            for (int i = -2; i <= nx + 1; ++i) {
                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                    arr(i, j, k, n) = f(i, j, k, n);
                }
            }
        }
    }
    return fab;
}
} // namespace

// T14: exact for a linear field with four fluid cells
TEST(TSSSample, linear_field)
{
    const amrex::Vector<amrex::Real> h(nx, -1.0_rt);
    const auto col = host_column(h, true);
    const auto fab = host_fab([](int i, int /*j*/, int k, int n) {
        return (1.0_rt + n) + ((0.3_rt - (0.1_rt * n)) * (i + 0.5_rt)) +
               ((0.7_rt + (0.2_rt * n)) * (k + 0.5_rt));
    });
    const auto arr = fab.const_array();
    const int i0s[] = {0, 5, 17, 30};
    const int k0s[] = {0, 3, 9, 13};
    const amrex::Real as[] = {0.0_rt, 0.25_rt, 0.6_rt, 0.999_rt};
    const amrex::Real bs[] = {0.5_rt, 0.0_rt, 0.875_rt, 0.1_rt};
    for (int c = 0; c < 4; ++c) {
        amrex::Real out[AMREX_SPACEDIM] = {0.0_rt};
        const amrex::Real W = kynema_sgf::terraindrag::tss_sample(
            arr, col, i0s[c], 0, k0s[c], as[c], bs[c], out);
        EXPECT_EQ(W, 1.0_rt);
        for (int n = 0; n < AMREX_SPACEDIM; ++n) {
            const amrex::Real expected =
                (1.0_rt + n) +
                ((0.3_rt - (0.1_rt * n)) * (i0s[c] + as[c] + 0.5_rt)) +
                ((0.7_rt + (0.2_rt * n)) * (k0s[c] + bs[c] + 0.5_rt));
            EXPECT_NEAR(out[n], expected, 1.0e-12_rt);
        }
    }
}

// T14: with four fluid cells, equal to SamplingContainer::sample_field's
// trilinear formula at y = y_j (y weight 0)
TEST(TSSSample, matches_sampling_weights)
{
    const amrex::Vector<amrex::Real> h(nx, -1.0_rt);
    const auto col = host_column(h, true);
    const auto fab = host_fab([](int i, int j, int k, int n) {
        return std::sin((0.3_rt * i) + n) * std::cos(0.2_rt * k) +
               (0.1_rt * j * j);
    });
    const auto farr = fab.const_array();
    const int i = 11;
    const int j = 0;
    const int k = 6;
    const amrex::Real wx_hi = 0.37_rt;
    const amrex::Real wy_hi = 0.0_rt;
    const amrex::Real wz_hi = 0.81_rt;
    const amrex::Real wx_lo = 1.0_rt - wx_hi;
    const amrex::Real wy_lo = 1.0_rt - wy_hi;
    const amrex::Real wz_lo = 1.0_rt - wz_hi;
    amrex::Real out[AMREX_SPACEDIM] = {0.0_rt};
    kynema_sgf::terraindrag::tss_sample(farr, col, i, j, k, wx_hi, wz_hi, out);
    for (int ic = 0; ic < AMREX_SPACEDIM; ++ic) {
        // Copied from SamplingContainer::sample_field
        const amrex::Real expected =
            (wx_lo * wy_lo * wz_lo * farr(i, j, k, ic)) +
            (wx_lo * wy_lo * wz_hi * farr(i, j, k + 1, ic)) +
            (wx_lo * wy_hi * wz_lo * farr(i, j + 1, k, ic)) +
            (wx_lo * wy_hi * wz_hi * farr(i, j + 1, k + 1, ic)) +
            (wx_hi * wy_lo * wz_lo * farr(i + 1, j, k, ic)) +
            (wx_hi * wy_lo * wz_hi * farr(i + 1, j, k + 1, ic)) +
            (wx_hi * wy_hi * wz_lo * farr(i + 1, j + 1, k, ic)) +
            (wx_hi * wy_hi * wz_hi * farr(i + 1, j + 1, k + 1, ic));
        EXPECT_NEAR(out[ic], expected, 1.0e-14_rt);
    }
}

// T14: one solid cell gives the rescaled mean of the other three; four solid
// cells give W = 0; columns beyond a non-periodic x boundary are left out
TEST(TSSSample, solid_and_missing_cells)
{
    const auto f = [](int i, int /*j*/, int k, int n) {
        return (2.0_rt * i) - (0.5_rt * k * k) + (3.0_rt * n);
    };
    const auto fab = host_fab(f);
    const auto arr = fab.const_array();
    const amrex::Real a = 0.3_rt;
    const amrex::Real b = 0.6_rt;
    constexpr amrex::Real tol = 1.0e-12_rt;

    // (4, 2) solid; (5, 2), (4, 3), (5, 3) fluid
    {
        amrex::Vector<amrex::Real> h(nx, -1.0_rt);
        h[4] = 2.7_rt;
        const auto col = host_column(h, true);
        amrex::Real out[AMREX_SPACEDIM] = {0.0_rt};
        const amrex::Real W =
            kynema_sgf::terraindrag::tss_sample(arr, col, 4, 0, 2, a, b, out);
        const amrex::Real w1 = a * (1.0_rt - b);
        const amrex::Real w2 = (1.0_rt - a) * b;
        const amrex::Real w3 = a * b;
        EXPECT_NEAR(W, w1 + w2 + w3, tol);
        for (int n = 0; n < AMREX_SPACEDIM; ++n) {
            const amrex::Real expected =
                ((w1 * f(5, 0, 2, n)) + (w2 * f(4, 0, 3, n)) +
                 (w3 * f(5, 0, 3, n))) /
                (w1 + w2 + w3);
            EXPECT_NEAR(out[n], expected, tol);
        }
    }
    // All four solid
    {
        amrex::Vector<amrex::Real> h(nx, -1.0_rt);
        h[4] = 10.0_rt;
        h[5] = 10.0_rt;
        const auto col = host_column(h, true);
        amrex::Real out[AMREX_SPACEDIM] = {123.0_rt, 123.0_rt, 123.0_rt};
        const amrex::Real W =
            kynema_sgf::terraindrag::tss_sample(arr, col, 4, 0, 2, a, b, out);
        EXPECT_EQ(W, 0.0_rt);
        for (int n = 0; n < AMREX_SPACEDIM; ++n) {
            EXPECT_EQ(out[n], 123.0_rt);
        }
    }
    // Stencil across the x boundary: excluded if not periodic, read if periodic
    {
        const amrex::Vector<amrex::Real> h(nx, -1.0_rt);
        const int i0 = nx - 1;
        amrex::Real out[AMREX_SPACEDIM] = {0.0_rt};
        const amrex::Real W = kynema_sgf::terraindrag::tss_sample(
            arr, host_column(h, false), i0, 0, 2, a, b, out);
        EXPECT_NEAR(W, 1.0_rt - a, tol);
        for (int n = 0; n < AMREX_SPACEDIM; ++n) {
            const amrex::Real expected =
                (((1.0_rt - a) * (1.0_rt - b) * f(i0, 0, 2, n)) +
                 ((1.0_rt - a) * b * f(i0, 0, 3, n))) /
                (1.0_rt - a);
            EXPECT_NEAR(out[n], expected, tol);
        }
        EXPECT_EQ(
            kynema_sgf::terraindrag::tss_sample(
                arr, host_column(h, true), i0, 0, 2, a, b, out),
            1.0_rt);
    }
}

// ---------------------------------------------------------------------------
// Phase 6: drag coefficient (B5e)
// ---------------------------------------------------------------------------

// T17 (host part): same u* and stress as the nonlinear wall model filled from
// the same means
TEST(TSSDrag, matches_nonlinear_wall_model)
{
    TSSDragParams p;
    p.kappa = 0.4_rt;
    p.z0 = 0.01_rt;
    const amrex::Real ut = 3.0_rt;
    const amrex::Real vt = 1.2_rt;
    const amrex::Real q = 3.4_rt;
    const amrex::Real qut = 10.5_rt;
    const amrex::Real qvt = 4.1_rt;
    const amrex::Real zeff = 0.5_rt;

    const auto res = kynema_sgf::pde::icns::tss_drag_coefficient(
        ut, vt, q, qut, qvt, zeff, p);
    EXPECT_EQ(res.flag, TSSDragResult::ok);

    const auto mo = wall_function_modata(ut, vt, q, qut, qvt, zeff, p);
    const kynema_sgf::ShearStressNonlinear tau(mo);
    EXPECT_NEAR(res.ustar, mo.utau, 1.0e-14_rt * mo.utau);
    const amrex::Real speed = std::sqrt((ut * ut) + (vt * vt));
    EXPECT_NEAR(
        res.ustar, p.kappa * speed / std::log(zeff / p.z0), 1.0e-13_rt);

    // Member stresses tau~ = C_D q u~ equal the wall model's
    const amrex::Real members[3][2] = {
        {2.5_rt, 1.0_rt}, {3.5_rt, 1.4_rt}, {-0.3_rt, 0.2_rt}};
    for (const auto& uv : members) {
        const amrex::Real qm = std::sqrt((uv[0] * uv[0]) + (uv[1] * uv[1]));
        const amrex::Real tx = tau.calc_vel_x(uv[0], qm);
        const amrex::Real ty = tau.calc_vel_y(uv[1], qm);
        EXPECT_NEAR(res.cd * qm * uv[0], tx, 1.0e-13_rt * std::abs(tx));
        EXPECT_NEAR(res.cd * qm * uv[1], ty, 1.0e-13_rt * std::abs(ty));
    }
    // T4 identity for the group: |C_D <q U~_H>| = u*^2
    EXPECT_NEAR(
        res.cd * std::sqrt((qut * qut) + (qvt * qvt)), res.ustar * res.ustar,
        1.0e-13_rt);
}

// B5e guards: C_D = 0, not the 1e-6 u* floor of MOData
TEST(TSSDrag, guards)
{
    const TSSDragParams p;
    const auto still = kynema_sgf::pde::icns::tss_drag_coefficient(
        0.0_rt, 0.0_rt, 0.0_rt, 0.0_rt, 0.0_rt, 1.0_rt, p);
    EXPECT_EQ(still.flag, TSSDragResult::small_speed);
    EXPECT_EQ(still.cd, 0.0_rt);
    EXPECT_EQ(still.ustar, 0.0_rt);

    const auto no_flux = kynema_sgf::pde::icns::tss_drag_coefficient(
        1.0_rt, 0.0_rt, 1.0_rt, 0.0_rt, 0.0_rt, 1.0_rt, p);
    EXPECT_EQ(no_flux.flag, TSSDragResult::small_flux);
    EXPECT_EQ(no_flux.cd, 0.0_rt);
}

// Default (nonlinear) tss_stress_coefficients is tss_drag_coefficient in the
// affine form A = C_D, B = 0
TEST(TSSDrag, nonlinear_affine_form)
{
    TSSDragParams p;
    p.z0 = 0.01_rt;
    const auto ref = kynema_sgf::pde::icns::tss_drag_coefficient(
        3.0_rt, 1.2_rt, 3.4_rt, 10.5_rt, 4.1_rt, 0.5_rt, p);
    const auto res = kynema_sgf::pde::icns::tss_stress_coefficients(
        3.0_rt, 1.2_rt, 3.4_rt, 10.5_rt, 4.1_rt, 40.0_rt, 0.5_rt, p);
    EXPECT_EQ(res.flag, TSSDragResult::ok);
    EXPECT_EQ(res.ustar, ref.ustar);
    EXPECT_EQ(res.cd, ref.cd);
    EXPECT_EQ(res.a, ref.cd);
    EXPECT_EQ(res.bx, 0.0_rt);
    EXPECT_EQ(res.by, 0.0_rt);
}

namespace {
//! y-means of a group of terrain-frame (u~, v~) samples: ut, vt, q, qut, qvt,
//! q4
std::array<amrex::Real, 6>
group_means(const amrex::Vector<std::array<amrex::Real, 2>>& uv)
{
    std::array<amrex::Real, 6> m{};
    for (const auto& s : uv) {
        const amrex::Real q = std::sqrt((s[0] * s[0]) + (s[1] * s[1]));
        m[0] += s[0];
        m[1] += s[1];
        m[2] += q;
        m[3] += q * s[0];
        m[4] += q * s[1];
        m[5] += (q * q) * (q * q);
    }
    for (auto& v : m) {
        v /= static_cast<amrex::Real>(uv.size());
    }
    return m;
}
} // namespace

// Wei-Brasseur: A q u~ + B equals ShearStressWeiBrasseur filled from the same
// means for every member, u* and C_D equal the nonlinear ones, and the group
// mean stress is C_D <F_h> (as for the nonlinear model)
TEST(TSSDrag, matches_weibrasseur_wall_model)
{
    TSSDragParams p;
    p.kappa = 0.4_rt;
    p.z0 = 0.01_rt;
    p.model = kynema_sgf::pde::icns::TSSShearModel::weibrasseur;
    p.wb_beta = 0.7_rt;
    const amrex::Real zeff = 0.5_rt;
    const amrex::Vector<std::array<amrex::Real, 2>> uv{
        {{2.5_rt, 1.0_rt}},
        {{3.5_rt, 1.4_rt}},
        {{-0.3_rt, 0.2_rt}},
        {{4.1_rt, -0.6_rt}}};
    const auto m = group_means(uv);

    const auto res = kynema_sgf::pde::icns::tss_stress_coefficients(
        m[0], m[1], m[2], m[3], m[4], m[5], zeff, p);
    EXPECT_EQ(res.flag, TSSDragResult::ok);
    EXPECT_GT(res.a, 0.0_rt);

    const auto nl = kynema_sgf::pde::icns::tss_drag_coefficient(
        m[0], m[1], m[2], m[3], m[4], zeff, p);
    EXPECT_EQ(res.ustar, nl.ustar);
    EXPECT_EQ(res.cd, nl.cd);

    auto mo = wall_function_modata(m[0], m[1], m[2], m[3], m[4], zeff, p);
    mo.FhFh_mean = m[5];
    const kynema_sgf::ShearStressWeiBrasseur tau(mo, p.wb_beta);
    amrex::Real tx_mean = 0.0_rt;
    amrex::Real ty_mean = 0.0_rt;
    for (const auto& s : uv) {
        const amrex::Real q = std::sqrt((s[0] * s[0]) + (s[1] * s[1]));
        const amrex::Real tx = tau.calc_vel_x(s[0], s[1], q);
        const amrex::Real ty = tau.calc_vel_y(s[0], s[1], q);
        const amrex::Real ax = (res.a * q * s[0]) + res.bx;
        const amrex::Real ay = (res.a * q * s[1]) + res.by;
        EXPECT_NEAR(ax, tx, 1.0e-12_rt * (1.0_rt + std::abs(tx)));
        EXPECT_NEAR(ay, ty, 1.0e-12_rt * (1.0_rt + std::abs(ty)));
        tx_mean += ax / static_cast<amrex::Real>(uv.size());
        ty_mean += ay / static_cast<amrex::Real>(uv.size());
    }
    EXPECT_NEAR(tx_mean, res.cd * m[3], 1.0e-12_rt);
    EXPECT_NEAR(ty_mean, res.cd * m[4], 1.0e-12_rt);
}

// Wei-Brasseur guards: no fluctuation (identical members) or beta = 0 give
// A = 0, B = u*^2 M; the speed and flux guards return zeros
TEST(TSSDrag, weibrasseur_guards)
{
    TSSDragParams p;
    p.z0 = 0.01_rt;
    p.model = kynema_sgf::pde::icns::TSSShearModel::weibrasseur;

    const auto m = group_means({{{3.0_rt, 4.0_rt}}, {{3.0_rt, 4.0_rt}}});
    const auto uniform = kynema_sgf::pde::icns::tss_stress_coefficients(
        m[0], m[1], m[2], m[3], m[4], m[5], 0.5_rt, p);
    EXPECT_EQ(uniform.flag, TSSDragResult::no_fluctuation);
    EXPECT_EQ(uniform.a, 0.0_rt);
    const amrex::Real us2 = uniform.ustar * uniform.ustar;
    EXPECT_NEAR(uniform.bx, us2 * 0.6_rt, 1.0e-13_rt);
    EXPECT_NEAR(uniform.by, us2 * 0.8_rt, 1.0e-13_rt);

    p.wb_beta = 0.0_rt;
    const auto m2 = group_means({{{2.0_rt, 1.0_rt}}, {{4.0_rt, -1.0_rt}}});
    const auto no_beta = kynema_sgf::pde::icns::tss_stress_coefficients(
        m2[0], m2[1], m2[2], m2[3], m2[4], m2[5], 0.5_rt, p);
    EXPECT_EQ(no_beta.flag, TSSDragResult::ok);
    EXPECT_EQ(no_beta.a, 0.0_rt);
    EXPECT_NEAR(no_beta.bx, no_beta.cd * m2[3], 1.0e-13_rt);
    EXPECT_NEAR(no_beta.by, no_beta.cd * m2[4], 1.0e-13_rt);

    const auto still = kynema_sgf::pde::icns::tss_stress_coefficients(
        0.0_rt, 0.0_rt, 0.0_rt, 0.0_rt, 0.0_rt, 0.0_rt, 1.0_rt, p);
    EXPECT_EQ(still.flag, TSSDragResult::small_speed);
    EXPECT_EQ(still.a, 0.0_rt);
    EXPECT_EQ(still.bx, 0.0_rt);
    EXPECT_EQ(still.by, 0.0_rt);
    const auto no_flux = kynema_sgf::pde::icns::tss_stress_coefficients(
        1.0_rt, 0.0_rt, 1.0_rt, 0.0_rt, 0.0_rt, 1.0_rt, 1.0_rt, p);
    EXPECT_EQ(no_flux.flag, TSSDragResult::small_flux);
    EXPECT_EQ(no_flux.a, 0.0_rt);
    EXPECT_EQ(no_flux.bx, 0.0_rt);
}

// ---------------------------------------------------------------------------
// Mesh tests (Phases 4-6 through TerrainDrag and TerrainTSSForcing)
// ---------------------------------------------------------------------------

class TerrainTSSTest : public MeshTest
{
protected:
    void populate_parameters() override
    {
        MeshTest::populate_parameters();
        {
            amrex::ParmParse pp("amr");
            amrex::Vector<int> ncell{{nx, ny, nz}};
            pp.addarr("n_cell", ncell);
            pp.add("max_grid_size", 8);
            pp.add("blocking_factor", 8);
            pp.add("max_level", m_refine_boxes.empty() ? 0 : 1);
        }
        {
            amrex::ParmParse pp("geometry");
            amrex::Vector<amrex::Real> probhi{
                {static_cast<amrex::Real>(nx), static_cast<amrex::Real>(ny),
                 static_cast<amrex::Real>(nz)}};
            amrex::Vector<int> periodic{{m_periodic_x ? 1 : 0, 1, 0}};
            pp.addarr("prob_hi", probhi);
            pp.addarr("is_periodic", periodic);
        }
        if (!m_periodic_x) {
            amrex::ParmParse pp_lo("xlo");
            pp_lo.add("type", std::string("slip_wall"));
            amrex::ParmParse pp_hi("xhi");
            pp_hi.add("type", std::string("slip_wall"));
        }
        {
            amrex::ParmParse pp("zlo");
            pp.add("type", std::string("slip_wall"));
        }
        {
            amrex::ParmParse pp("zhi");
            pp.add("type", std::string("slip_wall"));
        }
        {
            amrex::ParmParse pp("incflo");
            amrex::Vector<std::string> physics{"TerrainDrag"};
            pp.addarr("physics", physics);
        }
        {
            // S7: TerrainTSSForcing requires TerrainMirrorForcing, which
            // requires the C4 masking
            amrex::ParmParse pp("ICNS");
            amrex::Vector<std::string> sources{
                "TerrainMirrorForcing", "TerrainTSSForcing"};
            pp.addarr("source_terms", sources);
        }
        {
            amrex::ParmParse pp("velocity_diffusion");
            pp.add("mask_terrain_faces", true);
        }
        {
            amrex::ParmParse pp("TerrainTSSForcing");
            pp.add("sampling_distance", m_z1);
            pp.add("output_diagnostics", true);
        }
        {
            amrex::ParmParse pp("ABL");
            pp.add("surface_roughness_z0", 1.0e-3_rt);
        }
    }

    void setup_terrain(
        const std::string& fname, const amrex::Vector<amrex::Real>& h)
    {
        write_column_terrain(fname, h);
        {
            amrex::ParmParse pp("TerrainDrag");
            pp.add("terrain_file", fname);
        }
        populate_parameters();
        if (!m_refine_boxes.empty()) {
            // Level 1 tagged on the level-0 boxes (lo, hi corners)
            create_mesh_instance<RefineMesh>();
            std::stringstream ss;
            ss << "1\n" << m_refine_boxes.size() << "\n";
            for (const auto& b : m_refine_boxes) {
                ss << b << "\n";
            }
            auto box_refine =
                std::make_unique<kynema_sgf::CartBoxRefinement>(sim());
            box_refine->read_inputs(mesh(), ss);
            mesh<RefineMesh>()->refine_criteria_vec().push_back(
                std::move(box_refine));
        }
        initialize_mesh();
        sim().pde_manager().register_icns();
        sim().init_physics();
        for (int lev = 0; lev < sim().repo().num_active_levels(); ++lev) {
            for (auto& pp : sim().physics()) {
                pp->initialize_fields(lev, sim().repo().mesh().Geom(lev));
            }
        }
    }

    const kynema_sgf::terraindrag::TerrainDrag& terrain()
    {
        return sim().physics_manager().get<kynema_sgf::terraindrag::TerrainDrag>();
    }

    //! vel_fn on level lev (cubic cells)
    AnalyticVelocity analytic(const int lev, const bool zero_w = false)
    {
        const auto& geom = sim().repo().mesh().Geom(lev);
        AnalyticVelocity fn;
        fn.h = geom.CellSize(0);
        fn.nxl = geom.Domain().length(0);
        fn.nyl = geom.Domain().length(1);
        fn.zero_w = zero_w;
        return fn;
    }

    //! fns(lev) in the valid cells of every level, ghost cells by fillpatch
    //! (periodic + BC)
    template <typename MakeFn>
    void set_velocity_from(const MakeFn& fns)
    {
        auto& vel = sim().repo().get_field("velocity");
        for (int lev = 0; lev < sim().repo().num_active_levels(); ++lev) {
            const auto fn = fns(lev);
            const auto& arrs = vel(lev).arrays();
            amrex::ParallelFor(
                vel(lev), [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
                    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                        arrs[nbx](i, j, k, n) = fn(i, j, k, n);
                    }
                });
        }
        amrex::Gpu::streamSynchronize();
        vel.fillpatch(0.0_rt);
    }

    //! vel_fn (w = 0 if zero_w) on every level
    void set_velocity(const bool zero_w = false)
    {
        set_velocity_from([this, zero_w](int lev) {
            return analytic(lev, zero_w);
        });
    }

    void set_uniform_velocity(const UniformVelocity& fn)
    {
        set_velocity_from([fn](int /*lev*/) { return fn; });
    }

    amrex::MultiFab make_src(const int lev = 0)
    {
        const auto& vel = sim().repo().get_field("velocity")(lev);
        amrex::MultiFab src(vel.boxArray(), vel.DistributionMap(), 3, 0);
        src.setVal(0.0_rt);
        return src;
    }

    /** T10: sampled velocity, C_D and source of one evaluation on level lev
     *  (src starting at 0) equal a host re-evaluation of B2-B8 with vel_fn on
     *  that level's own geometry, i.e. a single-level computation at that
     *  resolution
     */
    void expect_level_matches_host(
        const kynema_sgf::pde::icns::TerrainTSSForcing& tss,
        const int lev,
        const amrex::MultiFab& src)
    {
        const auto& geom = sim().repo().mesh().Geom(lev);
        const auto& dom = geom.Domain();
        const int nxl = dom.length(0);
        const int nyl = dom.length(1);
        const int nzl = dom.length(2);
        const amrex::Real dx = geom.CellSize(0);
        const amrex::Real dz = geom.CellSize(2);
        const TSSGeometry tg{
            kynema_sgf::terraindrag::make_terrain_column_host(
                terrain(), geom, lev),
            m_z1};
        const auto fn = analytic(lev);

        // Per cell: U (3), C_D, S (3); per (i, k): sums of ut, vt, q, qut,
        // qvt, zeff and the count
        constexpr int nv = 7;
        constexpr int ng = 7;
        const auto cell = [=](int i, int j, int k) {
            return ((((static_cast<std::size_t>(i) * nyl) + j) * nzl) + k) * nv;
        };
        const auto group = [=](int i, int k) {
            return ((static_cast<std::size_t>(i) * nzl) + k) * ng;
        };
        amrex::Vector<amrex::Real> table(
            static_cast<std::size_t>(nxl) * nyl * nzl * nv, 0.0_rt);
        amrex::Vector<amrex::Real> gsum(
            static_cast<std::size_t>(nxl) * nzl * ng, 0.0_rt);
        const auto terrain_frame = [](const TSSCell& m, const amrex::Real* U,
                                      amrex::Real& ut, amrex::Real& vt,
                                      amrex::Real& q) {
            ut = (m.c * U[0]) + (m.s * U[2]);
            vt = U[1];
            q = std::sqrt((ut * ut) + (vt * vt));
        };

        for (int i = 0; i < nxl; ++i) {
            for (int k = 0; k < nzl; ++k) {
                const TSSCell m = tg.cell(i, k);
                if (!m.terrain_fluid()) {
                    continue;
                }
                for (int j = 0; j < nyl; ++j) {
                    amrex::Real* U = &table[cell(i, j, k)];
                    amrex::Real W = 1.0_rt;
                    if (m.z1m > 0.0_rt) {
                        W = kynema_sgf::terraindrag::tss_sample(
                            fn, tg.col, m.i0, j, m.k0, m.a, m.b, U);
                    }
                    if ((m.z1m == 0.0_rt) || (W == 0.0_rt)) {
                        for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                            U[n] = fn(i, j, k, n);
                        }
                    }
                    amrex::Real ut = 0.0_rt;
                    amrex::Real vt = 0.0_rt;
                    amrex::Real q = 0.0_rt;
                    terrain_frame(m, U, ut, vt, q);
                    amrex::Real* g = &gsum[group(i, k)];
                    g[0] += ut;
                    g[1] += vt;
                    g[2] += q;
                    g[3] += q * ut;
                    g[4] += q * vt;
                    g[5] += m.zeff;
                    g[6] += 1.0_rt;
                }
            }
        }

        int ngroups = 0;
        for (int i = 0; i < nxl; ++i) {
            for (int k = 0; k < nzl; ++k) {
                const amrex::Real* g = &gsum[group(i, k)];
                if (g[6] == 0.0_rt) {
                    continue;
                }
                ++ngroups;
                EXPECT_EQ(g[6], static_cast<amrex::Real>(nyl));
                const auto res = kynema_sgf::pde::icns::tss_drag_coefficient(
                    g[0] / nyl, g[1] / nyl, g[2] / nyl, g[3] / nyl, g[4] / nyl,
                    g[5] / nyl, tss.drag_params());
                const TSSCell m = tg.cell(i, k);
                for (int j = 0; j < nyl; ++j) {
                    amrex::Real* row = &table[cell(i, j, k)];
                    amrex::Real ut = 0.0_rt;
                    amrex::Real vt = 0.0_rt;
                    amrex::Real q = 0.0_rt;
                    terrain_frame(m, row, ut, vt, q);
                    row[3] = res.cd;
                    expected_source(
                        m, res.cd * q * ut, res.cd * q * vt, dx, dz, &row[4]);
                }
            }
        }
        EXPECT_GT(ngroups, 0);
        EXPECT_EQ(
            ngroups, static_cast<int>(tss.level_data(lev).groups.size()));

        amrex::Gpu::DeviceVector<amrex::Real> table_d(table.size());
        amrex::Gpu::copy(
            amrex::Gpu::hostToDevice, table.begin(), table.end(),
            table_d.begin());
        const amrex::Real* tp = table_d.data();
        auto& repo = sim().repo();
        const auto& vel = repo.get_field(tf::velocity)(lev).const_arrays();
        const auto& cd = repo.get_field(tf::cd)(lev).const_arrays();
        const auto& s = src.const_arrays();
        // One reduction type: ParReduce returns the value, not a tuple
        amrex::Long bad = amrex::ParReduce(
            amrex::TypeList<amrex::ReduceOpSum>{},
            amrex::TypeList<amrex::Long>{}, src, amrex::IntVect(0),
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k)
                -> amrex::GpuTuple<amrex::Long> {
                const amrex::Real* row =
                    &tp[((((static_cast<std::size_t>(i) * nyl) + j) * nzl) +
                         k) *
                        nv];
                amrex::Long b = 0;
                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                    b += static_cast<amrex::Long>(
                        std::abs(vel[nbx](i, j, k, n) - row[n]) >
                        1.0e-13_rt * (1.0_rt + std::abs(row[n])));
                    b += static_cast<amrex::Long>(
                        std::abs(s[nbx](i, j, k, n) - row[4 + n]) >
                        (1.0e-11_rt * std::abs(row[4 + n])) + 1.0e-15_rt);
                }
                b += static_cast<amrex::Long>(
                    std::abs(cd[nbx](i, j, k) - row[3]) >
                    (1.0e-11_rt * row[3]) + 1.0e-15_rt);
                return {b};
            });
        amrex::ParallelDescriptor::ReduceLongSum(bad);
        EXPECT_EQ(bad, 0) << "level " << lev;
    }

    //! Cells where terrain_tss_velocity differs from the sample of vel_fn
    //! by more than 1e-13 (1 + |U|), and the number of terrain-fluid cells
    std::pair<amrex::Long, amrex::Long> sampling_mismatches()
    {
        const auto& geom = sim().repo().mesh().Geom(0);
        const TSSGeometry tg{
            kynema_sgf::terraindrag::make_terrain_column(terrain(), geom, 0),
            m_z1};
        const auto& out_mf = sim().repo().get_field(tf::velocity)(0);
        const auto& out = out_mf.const_arrays();
        const AnalyticVelocity fn;
        const auto counts = amrex::ParReduce(
            amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
            amrex::TypeList<amrex::Long, amrex::Long>{}, out_mf,
            amrex::IntVect(0),
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k)
                -> amrex::GpuTuple<amrex::Long, amrex::Long> {
                const TSSCell m = tg.cell(i, k);
                if (!m.terrain_fluid()) {
                    return {0, 0};
                }
                amrex::Real U[AMREX_SPACEDIM] = {0.0_rt};
                amrex::Real W = 1.0_rt;
                if (m.z1m > 0.0_rt) {
                    W = kynema_sgf::terraindrag::tss_sample(
                        fn, tg.col, m.i0, j, m.k0, m.a, m.b, U);
                }
                if ((m.z1m == 0.0_rt) || (W == 0.0_rt)) {
                    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                        U[n] = fn(i, j, k, n);
                    }
                }
                amrex::Long bad = 0;
                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                    const amrex::Real err = std::abs(out[nbx](i, j, k, n) - U[n]);
                    bad += static_cast<amrex::Long>(
                        err > 1.0e-13_rt * (1.0_rt + std::abs(U[n])));
                }
                return {bad, 1};
            });
        amrex::Long bad = amrex::get<0>(counts);
        amrex::Long ntf = amrex::get<1>(counts);
        amrex::ParallelDescriptor::ReduceLongSum(bad);
        amrex::ParallelDescriptor::ReduceLongSum(ntf);
        return {bad, ntf};
    }

    amrex::Real m_z1{2.5_rt};
    bool m_periodic_x{true};
    //! Level-1 refinement boxes "xlo ylo zlo xhi yhi zhi" (empty: one level)
    amrex::Vector<std::string> m_refine_boxes;
};

// Phase 4: static checks pass on the ridge, and n_g covers the stencil
TEST_F(TerrainTSSTest, static_checks_ridge)
{
    m_z1 = 2.5_rt;
    setup_terrain("terrain_tss_ridge_static.amrwind", ridge_heights());
    const auto& geom = sim().repo().mesh().Geom(0);
    const auto st =
        kynema_sgf::terraindrag::tss_geometry_stats(terrain(), geom, 0, m_z1);
    EXPECT_GT(st.n_terrain_fluid, 0);
    EXPECT_EQ(st.n_bad_delta, 0);
    EXPECT_EQ(st.n_outside_k, 0);
    EXPECT_EQ(st.halo_width, 5);
    EXPECT_LE(st.max_reach, st.halo_width);
    EXPECT_GE(st.k_range.lo, 0);
    EXPECT_LE(st.k_range.hi, nz - 1);
}

// Phase 4: the device-filled diagnostic fields equal TSSGeometry on the host
TEST_F(TerrainTSSTest, geometry_fields_match_host)
{
    m_z1 = 2.5_rt;
    setup_terrain("terrain_tss_ridge_fields.amrwind", ridge_heights());
    const auto& geom = sim().repo().mesh().Geom(0);
    const TSSGeometry tg{
        kynema_sgf::terraindrag::make_terrain_column_host(terrain(), geom, 0),
        m_z1};

    // Host table per (i, k): faces, phi, delta, z1m, zeff, px, pz
    constexpr int nv = 7;
    amrex::Vector<amrex::Real> table(static_cast<std::size_t>(nx) * nz * nv);
    for (int i = 0; i < nx; ++i) {
        for (int k = 0; k < nz; ++k) {
            amrex::Real xi = 0.0_rt;
            amrex::Real c = 1.0_rt;
            amrex::Real s = 0.0_rt;
            tg.slope(i, xi, c, s);
            const TSSCell m = tg.cell(i, k);
            amrex::Real* row = &table[((i * nz) + k) * nv];
            row[0] = m.n_h + (2 * m.n_w) + (4 * m.n_e);
            row[1] = std::atan(xi);
            row[2] = m.delta;
            row[3] = m.z1m;
            row[4] = m.zeff;
            row[5] = m.px;
            row[6] = m.pz;
        }
    }
    amrex::Gpu::DeviceVector<amrex::Real> table_d(table.size());
    amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, table.begin(), table.end(), table_d.begin());
    const amrex::Real* tp = table_d.data();

    auto& repo = sim().repo();
    const auto& faces = repo.get_int_field(tf::faces)(0).const_arrays();
    const auto& slope = repo.get_field(tf::slope)(0).const_arrays();
    const auto& delta = repo.get_field(tf::delta)(0).const_arrays();
    const auto& z1m = repo.get_field(tf::z1)(0).const_arrays();
    const auto& zeff = repo.get_field(tf::zeff)(0).const_arrays();
    const auto& refp = repo.get_field(tf::ref_point)(0).const_arrays();
    const auto& mf = repo.get_field(tf::delta)(0);
    const auto counts = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
        amrex::TypeList<amrex::Long, amrex::Long>{}, mf, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k)
            -> amrex::GpuTuple<amrex::Long, amrex::Long> {
            const amrex::Real* row = &tp[((i * nz) + k) * nv];
            const auto differs = [](amrex::Real a, amrex::Real b) {
                return std::abs(a - b) >
                       1.0e-14_rt * amrex::max<amrex::Real>(1.0_rt, std::abs(b));
            };
            amrex::Long bad = 0;
            bad += static_cast<amrex::Long>(faces[nbx](i, j, k) != static_cast<int>(row[0]));
            bad += static_cast<amrex::Long>(differs(slope[nbx](i, j, k), row[1]));
            bad += static_cast<amrex::Long>(differs(delta[nbx](i, j, k), row[2]));
            bad += static_cast<amrex::Long>(differs(z1m[nbx](i, j, k), row[3]));
            bad += static_cast<amrex::Long>(differs(zeff[nbx](i, j, k), row[4]));
            bad += static_cast<amrex::Long>(differs(refp[nbx](i, j, k, 0), row[5]));
            const amrex::Real py = (row[0] > 0.0_rt) ? (j + 0.5_rt) : 0.0_rt;
            bad += static_cast<amrex::Long>(differs(refp[nbx](i, j, k, 1), py));
            bad += static_cast<amrex::Long>(differs(refp[nbx](i, j, k, 2), row[6]));
            return {bad, static_cast<amrex::Long>(row[0] > 0.0_rt)};
        });
    amrex::Long bad = amrex::get<0>(counts);
    amrex::Long ntf = amrex::get<1>(counts);
    amrex::ParallelDescriptor::ReduceLongSum(bad);
    amrex::ParallelDescriptor::ReduceLongSum(ntf);
    EXPECT_EQ(bad, 0);
    EXPECT_GT(ntf, 0);
}

// Phase 5 (T11 on one level, direct vs copy): with n_g = 3 the state is read
// directly; forcing the halo copy must give bit-identical samples, and both
// must equal the sample of the analytic field
TEST_F(TerrainTSSTest, sampling_direct_matches_copy)
{
    m_z1 = 0.75_rt;
    setup_terrain("terrain_tss_ridge_direct.amrwind", ridge_heights());
    set_velocity();
    auto src = make_src();

    kynema_sgf::pde::icns::TerrainTSSForcing direct(sim());
    direct(0, kynema_sgf::FieldState::New, src);
    EXPECT_FALSE(direct.level_data(0).used_halo_copy);
    const auto [bad_direct, ntf] = sampling_mismatches();
    EXPECT_EQ(bad_direct, 0);
    EXPECT_GT(ntf, 0);

    const auto& out = sim().repo().get_field(tf::velocity)(0);
    amrex::MultiFab saved(out.boxArray(), out.DistributionMap(), 3, 0);
    amrex::MultiFab::Copy(saved, out, 0, 0, 3, 0);

    {
        amrex::ParmParse pp("TerrainTSSForcing");
        pp.add("force_halo_copy", true);
    }
    auto src_copy = make_src();
    kynema_sgf::pde::icns::TerrainTSSForcing copy(sim());
    copy(0, kynema_sgf::FieldState::New, src_copy);
    EXPECT_TRUE(copy.level_data(0).used_halo_copy);

    const auto& a = saved.const_arrays();
    const auto& b = out.const_arrays();
    const auto& sa = src.const_arrays();
    const auto& sb = src_copy.const_arrays();
    amrex::Long ndiff = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Long>{},
        saved, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k)
            -> amrex::GpuTuple<amrex::Long> {
            amrex::Long d = 0;
            for (int n = 0; n < 3; ++n) {
                d += static_cast<amrex::Long>(
                    a[nbx](i, j, k, n) != b[nbx](i, j, k, n));
                d += static_cast<amrex::Long>(
                    sa[nbx](i, j, k, n) != sb[nbx](i, j, k, n));
            }
            return {d};
        });
    amrex::ParallelDescriptor::ReduceLongSum(ndiff);
    EXPECT_EQ(ndiff, 0);

    // Both paths add the (same, non-zero) wall-stress source
    EXPECT_GT(src.norminf(0), 0.0_rt);
}

// Phase 5 (T11, T14 through the forcing): z1 = 2.5 cells needs n_g = 5, so
// the halo copy is used, and stencils cross the 8-cell box boundaries
TEST_F(TerrainTSSTest, sampling_across_boxes)
{
    m_z1 = 2.5_rt;
    setup_terrain("terrain_tss_ridge_copy.amrwind", ridge_heights());
    EXPECT_GT(sim().repo().mesh().boxArray(0).size(), 4);
    set_velocity();
    auto src = make_src();

    kynema_sgf::pde::icns::TerrainTSSForcing tss(sim());
    tss(0, kynema_sgf::FieldState::New, src);
    EXPECT_TRUE(tss.level_data(0).used_halo_copy);
    const auto [bad, ntf] = sampling_mismatches();
    EXPECT_EQ(bad, 0);
    EXPECT_GT(ntf, 0);

    // T9: fallback count against an independent host count of terrain-fluid
    // cells whose four stencil cells are all solid (x periodic)
    const auto h = ridge_heights();
    const auto& geom = sim().repo().mesh().Geom(0);
    const TSSGeometry tg{
        kynema_sgf::terraindrag::make_terrain_column_host(terrain(), geom, 0),
        m_z1};
    amrex::Long expected_fallback = 0;
    for (int i = 0; i < nx; ++i) {
        for (int k = 0; k < nz; ++k) {
            const TSSCell m = tg.cell(i, k);
            if (!m.terrain_fluid() || (m.z1m == 0.0_rt)) {
                continue;
            }
            bool all_solid = true;
            for (int di = 0; di < 2; ++di) {
                for (int dk = 0; dk < 2; ++dk) {
                    const int kk = m.k0 + dk;
                    const bool fluid =
                        (kk >= 0) && (kk < nz) &&
                        ((kk + 0.5_rt) > h[(m.i0 + di + nx) % nx]);
                    all_solid = all_solid && !fluid;
                }
            }
            expected_fallback += static_cast<amrex::Long>(all_solid) * ny;
        }
    }
    EXPECT_EQ(tss.level_data(0).n_fallback, expected_fallback);
}

// T17 through the forcing: flat terrain on a cell face, z1 = dz / 2, so P is
// the first fluid cell centre; u* and C_D of each column equal the nonlinear
// wall model filled from the row means at zref = dz / 2
TEST_F(TerrainTSSTest, drag_flat_matches_nonlinear)
{
    m_z1 = 0.5_rt;
    setup_terrain(
        "terrain_tss_flat_face.amrwind", amrex::Vector<amrex::Real>(nx, 5.0_rt));
    set_velocity();
    auto src = make_src();

    kynema_sgf::pde::icns::TerrainTSSForcing tss(sim());
    tss(0, kynema_sgf::FieldState::New, src);
    const auto& data = tss.level_data(0);
    ASSERT_EQ(static_cast<int>(data.groups.size()), nx);

    const AnalyticVelocity fn;
    constexpr int k1 = 5;
    for (const auto& g : data.groups) {
        EXPECT_EQ(g.k, k1);
        amrex::Real u = 0.0_rt;
        amrex::Real v = 0.0_rt;
        amrex::Real wspd = 0.0_rt;
        amrex::Real su = 0.0_rt;
        amrex::Real sv = 0.0_rt;
        for (int j = 0; j < ny; ++j) {
            const amrex::Real uj = fn(g.i, j, k1, 0);
            const amrex::Real vj = fn(g.i, j, k1, 1);
            const amrex::Real sj = std::sqrt((uj * uj) + (vj * vj));
            u += uj / ny;
            v += vj / ny;
            wspd += sj / ny;
            su += sj * uj / ny;
            sv += sj * vj / ny;
        }
        constexpr amrex::Real tol = 1.0e-12_rt;
        EXPECT_NEAR(g.ut, u, tol);
        EXPECT_NEAR(g.vt, v, tol);
        EXPECT_NEAR(g.q, wspd, tol);
        EXPECT_NEAR(g.qut, su, tol);
        EXPECT_NEAR(g.qvt, sv, tol);
        EXPECT_NEAR(g.zeff, 0.5_rt, tol);

        const auto mo =
            wall_function_modata(u, v, wspd, su, sv, 0.5_rt, tss.drag_params());
        const kynema_sgf::ShearStressNonlinear tau(mo);
        EXPECT_EQ(g.drag.flag, TSSDragResult::ok);
        EXPECT_NEAR(g.drag.ustar, mo.utau, 1.0e-12_rt * mo.utau);
        EXPECT_NEAR(
            g.drag.cd, tau.utau2 / tau.S_mag, 1.0e-12_rt * g.drag.cd);
    }
}

// Wei-Brasseur on flat terrain with P at the first fluid cell centre: the
// source in every first-row cell is -(A q u~ + Bx, A q v~ + By, 0) / dz with
// (A, B) of the group means (incl. <q^4>), and its y-mean equals the
// nonlinear model's -C_D <q U~_H> / dz
TEST_F(TerrainTSSTest, source_flat_weibrasseur)
{
    m_z1 = 0.5_rt;
    setup_terrain(
        "terrain_tss_flat_wb.amrwind", amrex::Vector<amrex::Real>(nx, 5.0_rt));
    {
        amrex::ParmParse pp("TerrainTSSForcing");
        pp.add("shear_stress_type", std::string("WeiBrasseur"));
        amrex::ParmParse pp_abl("ABL");
        pp_abl.add("wb_beta", 0.6_rt);
    }
    set_velocity();
    auto src = make_src();

    kynema_sgf::pde::icns::TerrainTSSForcing tss(sim());
    const auto& p = tss.drag_params();
    ASSERT_EQ(p.model, kynema_sgf::pde::icns::TSSShearModel::weibrasseur);
    EXPECT_EQ(p.wb_beta, 0.6_rt);
    tss(0, kynema_sgf::FieldState::New, src);
    const auto& data = tss.level_data(0);
    ASSERT_EQ(static_cast<int>(data.groups.size()), nx);

    // Host (A, Bx, By) per column from the cell-centre velocity
    constexpr int k1 = 5;
    const AnalyticVelocity fn;
    amrex::Vector<amrex::Real> coef(static_cast<std::size_t>(3) * nx);
    for (const auto& g : data.groups) {
        EXPECT_EQ(g.k, k1);
        amrex::Vector<std::array<amrex::Real, 2>> uv(ny);
        for (int j = 0; j < ny; ++j) {
            uv[j] = {fn(g.i, j, k1, 0), fn(g.i, j, k1, 1)};
        }
        const auto m = group_means(uv);
        EXPECT_NEAR(g.q4, m[5], 1.0e-12_rt * m[5]);
        const auto res = kynema_sgf::pde::icns::tss_stress_coefficients(
            m[0], m[1], m[2], m[3], m[4], m[5], 0.5_rt, p);
        EXPECT_EQ(g.drag.flag, TSSDragResult::ok);
        EXPECT_GT(g.drag.a, 0.0_rt);
        EXPECT_NEAR(g.drag.a, res.a, 1.0e-10_rt * res.a);
        EXPECT_NEAR(g.drag.cd, res.cd, 1.0e-12_rt * res.cd);
        coef[3 * g.i] = res.a;
        coef[(3 * g.i) + 1] = res.bx;
        coef[(3 * g.i) + 2] = res.by;
        // y-mean of A q U~_H + B is the nonlinear mean stress C_D <q U~_H>
        EXPECT_NEAR(
            (g.drag.a * g.qut) + g.drag.bx, g.drag.cd * g.qut,
            1.0e-12_rt * (1.0_rt + std::abs(g.drag.cd * g.qut)));
        EXPECT_NEAR(
            (g.drag.a * g.qvt) + g.drag.by, g.drag.cd * g.qvt,
            1.0e-12_rt * (1.0_rt + std::abs(g.drag.cd * g.qvt)));
        const auto nl = kynema_sgf::pde::icns::tss_drag_coefficient(
            g.ut, g.vt, g.q, g.qut, g.qvt, g.zeff, p);
        EXPECT_EQ(g.drag.cd, nl.cd);
        EXPECT_EQ(g.drag.ustar, nl.ustar);
    }

    amrex::Gpu::DeviceVector<amrex::Real> coef_d(coef.size());
    amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, coef.begin(), coef.end(), coef_d.begin());
    const amrex::Real* cp = coef_d.data();
    auto& repo = sim().repo();
    const auto& tau = repo.get_field(tf::stress)(0).const_arrays();
    const auto& s = src.const_arrays();
    const auto counts = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
        amrex::TypeList<amrex::Long, amrex::Long>{}, src, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k)
            -> amrex::GpuTuple<amrex::Long, amrex::Long> {
            amrex::Real expected[3] = {0.0_rt, 0.0_rt, 0.0_rt};
            const bool first = (k == k1);
            if (first) {
                const amrex::Real u = fn(i, j, k, 0);
                const amrex::Real v = fn(i, j, k, 1);
                const amrex::Real q = std::sqrt((u * u) + (v * v));
                const amrex::Real* c = &cp[3 * i];
                // dz = 1
                expected[0] = -((c[0] * q * u) + c[1]);
                expected[1] = -((c[0] * q * v) + c[2]);
            }
            amrex::Long bad = 0;
            const auto off = [](amrex::Real a, amrex::Real b) {
                return static_cast<amrex::Long>(
                    std::abs(a - b) > 1.0e-10_rt * (1.0_rt + std::abs(b)));
            };
            for (int n = 0; n < 3; ++n) {
                bad += off(s[nbx](i, j, k, n), expected[n]);
            }
            if (first) {
                for (int n = 0; n < 2; ++n) {
                    bad += off(-tau[nbx](i, j, k, n), expected[n]);
                }
            }
            return {bad, static_cast<amrex::Long>(first)};
        });
    amrex::Long bad = amrex::get<0>(counts);
    amrex::Long nfirst = amrex::get<1>(counts);
    amrex::ParallelDescriptor::ReduceLongSum(bad);
    amrex::ParallelDescriptor::ReduceLongSum(nfirst);
    EXPECT_EQ(bad, 0);
    EXPECT_EQ(nfirst, static_cast<amrex::Long>(nx) * ny);
}

// statistics = plane: on flat terrain every group gets the coefficients of
// ShearStressWeiBrasseur filled from the x-y plane means (the ABL wall
// function's MOData) and the first-cell velocity is used even with
// z~_1 > delta, so A q u + B is its calc_vel_x/y with the cell-centre
// velocity in every cell, as in ABLVelWallFunc, at any wall-function height
TEST_F(TerrainTSSTest, plane_statistics_flat_weibrasseur)
{
    m_z1 = 1.5_rt;
    constexpr amrex::Real h0 = 5.0_rt;
    setup_terrain(
        "terrain_tss_flat_plane.amrwind", amrex::Vector<amrex::Real>(nx, h0));
    {
        amrex::ParmParse pp("TerrainTSSForcing");
        pp.add("shear_stress_type", std::string("weibrasseur"));
        pp.add("statistics", std::string("plane"));
        amrex::ParmParse pp_abl("ABL");
        pp_abl.add("wb_beta", -0.35_rt);
    }
    set_velocity();

    // Plane means of the first fluid row, as ABLWallFunction::update_umean
    constexpr int k1 = 5;
    const AnalyticVelocity fn;
    amrex::Vector<std::array<amrex::Real, 2>> uv;
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            uv.push_back({fn(i, j, k1, 0), fn(i, j, k1, 1)});
        }
    }
    const auto m = group_means(uv);

    kynema_sgf::terraindrag::TSSComputeOptions opt;
    opt.z1 = m_z1;
    opt.drag = kynema_sgf::terraindrag::read_tss_drag_params("test", false);
    ASSERT_TRUE(opt.drag.plane_stats);
    auto mo = wall_function_modata(m[0], m[1], m[2], m[3], m[4], 0.5_rt, opt.drag);
    mo.FhFh_mean = m[5];
    mo.update_fluxes();
    opt.plane_mo = &mo;
    opt.plane_wall_pos = h0;

    auto& layer = terrain().surface_layer();
    kynema_sgf::terraindrag::TSSPartTimer timer(false);
    kynema_sgf::terraindrag::TSSLevelData data;
    layer.compute(0, kynema_sgf::FieldState::New, opt, data, timer);
    ASSERT_TRUE(data.plane);
    ASSERT_EQ(static_cast<int>(data.groups.size()), nx);

    const kynema_sgf::ShearStressWeiBrasseur tau(mo, -0.35_rt);
    for (const auto& g : data.groups) {
        EXPECT_EQ(g.k, k1);
        EXPECT_EQ(g.drag.flag, TSSDragResult::ok);
        EXPECT_EQ(g.drag.ustar, mo.utau);
        amrex::Real qu_mean = 0.0_rt;
        for (int j = 0; j < ny; ++j) {
            const amrex::Real u = fn(g.i, j, k1, 0);
            const amrex::Real v = fn(g.i, j, k1, 1);
            const amrex::Real q = std::sqrt((u * u) + (v * v));
            qu_mean += q * u / ny;
            const amrex::Real tx = tau.calc_vel_x(u, v, q);
            const amrex::Real ty = tau.calc_vel_y(u, v, q);
            EXPECT_NEAR(
                (g.drag.a * q * u) + g.drag.bx, tx,
                1.0e-12_rt * (1.0_rt + std::abs(tx)));
            EXPECT_NEAR(
                (g.drag.a * q * v) + g.drag.by, ty,
                1.0e-12_rt * (1.0_rt + std::abs(ty)));
        }
        // First-cell velocity, not the sample at z~_1 above the terrain
        EXPECT_NEAR(g.qut, qu_mean, 1.0e-12_rt * (1.0_rt + std::abs(qu_mean)));
        EXPECT_NEAR(g.zeff, 0.5_rt, 1.0e-12_rt);
    }
    // The y-line coefficients differ (the means vary with x)
    const auto& g0 = data.groups.front();
    const auto yline = kynema_sgf::pde::icns::tss_stress_coefficients(
        g0.ut, g0.vt, g0.q, g0.qut, g0.qvt, g0.q4, g0.zeff, opt.drag);
    EXPECT_GT(std::abs(yline.bx - g0.drag.bx), 1.0e-6_rt);

    // The plane MOData is used whatever its height (as on a coarser level)
    mo.zref = 1.5_rt;
    mo.update_fluxes();
    kynema_sgf::terraindrag::TSSLevelData data2;
    layer.compute(0, kynema_sgf::FieldState::New, opt, data2, timer);
    ASSERT_TRUE(data2.plane);
    EXPECT_EQ(data2.groups.front().drag.ustar, mo.utau);
}

// T4: on the ridge, the y-mean of the terrain-frame stress has magnitude
// u*^2 in every group with D > EPS (from the output fields)
TEST_F(TerrainTSSTest, spanwise_mean_stress)
{
    m_z1 = 1.5_rt;
    setup_terrain("terrain_tss_ridge_t4.amrwind", ridge_heights());
    set_velocity();
    auto src = make_src();

    kynema_sgf::pde::icns::TerrainTSSForcing tss(sim());
    tss(0, kynema_sgf::FieldState::New, src);

    // Per (i, k): count, sum tau_x, sum tau_y, sum u*
    constexpr int nv = 4;
    amrex::Gpu::DeviceVector<amrex::Real> acc(
        static_cast<std::size_t>(nx) * nz * nv, 0.0_rt);
    amrex::Real* ap = acc.data();
    auto& repo = sim().repo();
    const auto& faces = repo.get_int_field(tf::faces)(0).const_arrays();
    const auto& tau = repo.get_field(tf::stress)(0).const_arrays();
    const auto& ustar = repo.get_field(tf::ustar)(0).const_arrays();
    amrex::ParallelFor(
        repo.get_field(tf::stress)(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
            if (faces[nbx](i, j, k) == 0) {
                return;
            }
            amrex::Real* row = &ap[((i * nz) + k) * nv];
            amrex::Gpu::Atomic::AddNoRet(&row[0], 1.0_rt);
            amrex::Gpu::Atomic::AddNoRet(&row[1], tau[nbx](i, j, k, 0));
            amrex::Gpu::Atomic::AddNoRet(&row[2], tau[nbx](i, j, k, 1));
            amrex::Gpu::Atomic::AddNoRet(&row[3], ustar[nbx](i, j, k));
        });
    amrex::Gpu::streamSynchronize();
    amrex::Vector<amrex::Real> sums(acc.size());
    amrex::Gpu::copy(
        amrex::Gpu::deviceToHost, acc.begin(), acc.end(), sums.begin());
    amrex::ParallelDescriptor::ReduceRealSum(
        sums.data(), static_cast<int>(sums.size()));

    int n_checked = 0;
    for (int i = 0; i < nx; ++i) {
        for (int k = 0; k < nz; ++k) {
            const amrex::Real* row = &sums[((i * nz) + k) * nv];
            if (row[0] == 0.0_rt) {
                continue;
            }
            EXPECT_EQ(row[0], static_cast<amrex::Real>(ny));
            const amrex::Real tx = row[1] / ny;
            const amrex::Real ty = row[2] / ny;
            const amrex::Real us = row[3] / ny;
            if (us == 0.0_rt) {
                continue;
            }
            ++n_checked;
            EXPECT_NEAR(
                std::sqrt((tx * tx) + (ty * ty)), us * us, 1.0e-10_rt * us * us)
                << "i = " << i << ", k = " << k;
        }
    }
    EXPECT_GT(n_checked, 0);
    int n_ok = 0;
    for (const auto& g : tss.level_data(0).groups) {
        n_ok += static_cast<int>(g.drag.flag == TSSDragResult::ok);
    }
    EXPECT_EQ(n_checked, n_ok);
}

// ---------------------------------------------------------------------------
// Phase 7: stress and source term (B6-B8)
// ---------------------------------------------------------------------------

// T3: flat terrain, y-varying velocity. In the first fluid row
// S = -(tau~_x, tau~_y, 0) / dz with tau~ from terrain_tss_stress; every
// other cell, solid ones included, keeps its src_term value; and the
// span-averaged source opposes the span-averaged cell-centre velocity
TEST_F(TerrainTSSTest, source_flat)
{
    m_z1 = 2.5_rt;
    setup_terrain(
        "terrain_tss_flat_source.amrwind",
        amrex::Vector<amrex::Real>(nx, 5.3_rt));
    set_velocity();
    auto src = make_src();
    constexpr amrex::Real s0_c = 0.7_rt;
    src.setVal(s0_c);

    kynema_sgf::pde::icns::TerrainTSSForcing tss(sim());
    tss(0, kynema_sgf::FieldState::New, src);
    const auto& data = tss.level_data(0);
    ASSERT_EQ(static_cast<int>(data.groups.size()), nx);

    const auto& geom = sim().repo().mesh().Geom(0);
    const TSSGeometry tg{
        kynema_sgf::terraindrag::make_terrain_column(terrain(), geom, 0),
        m_z1};
    auto& repo = sim().repo();
    const auto& tau = repo.get_field(tf::stress)(0).const_arrays();
    const auto& sout = repo.get_field(tf::source)(0).const_arrays();
    const auto& s = src.const_arrays();
    const amrex::Real s0 = s0_c;
    const auto counts = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
        amrex::TypeList<amrex::Long, amrex::Long>{}, src, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k)
            -> amrex::GpuTuple<amrex::Long, amrex::Long> {
            const TSSCell m = tg.cell(i, k);
            const bool tfc = m.terrain_fluid();
            amrex::Real expected[3] = {0.0_rt, 0.0_rt, 0.0_rt};
            amrex::Long bad = 0;
            if (tfc) {
                // dz = 1
                expected[0] = -tau[nbx](i, j, k, 0);
                expected[1] = -tau[nbx](i, j, k, 1);
                bad += static_cast<amrex::Long>(
                    (k != 5) || (m.n_h != 1) || ((m.n_w + m.n_e) != 0) ||
                    (m.s != 0.0_rt));
            }
            for (int n = 0; n < 3; ++n) {
                const amrex::Real val = s[nbx](i, j, k, n);
                if (tfc) {
                    bad += static_cast<amrex::Long>(
                        std::abs((val - s0) - expected[n]) >
                        1.0e-12_rt * (1.0_rt + std::abs(expected[n])));
                } else {
                    bad += static_cast<amrex::Long>(val != s0);
                }
                bad += static_cast<amrex::Long>(
                    sout[nbx](i, j, k, n) != expected[n]);
            }
            return {bad, static_cast<amrex::Long>(tfc)};
        });
    amrex::Long bad = amrex::get<0>(counts);
    amrex::Long ntf = amrex::get<1>(counts);
    amrex::ParallelDescriptor::ReduceLongSum(bad);
    amrex::ParallelDescriptor::ReduceLongSum(ntf);
    EXPECT_EQ(bad, 0);
    EXPECT_EQ(ntf, static_cast<amrex::Long>(nx) * ny);

    // <S> = -C_D <q U~_H> / dz against <U> at the cell centres
    const AnalyticVelocity fn;
    for (const auto& g : data.groups) {
        amrex::Real ubar = 0.0_rt;
        amrex::Real vbar = 0.0_rt;
        for (int j = 0; j < ny; ++j) {
            ubar += fn(g.i, j, g.k, 0) / ny;
            vbar += fn(g.i, j, g.k, 1) / ny;
        }
        EXPECT_GT(g.drag.cd, 0.0_rt);
        const amrex::Real sx = -g.drag.cd * g.qut;
        const amrex::Real sy = -g.drag.cd * g.qvt;
        EXPECT_LT((sx * ubar) + (sy * vbar), 0.0_rt) << "i = " << g.i;
    }
}

// T6: on the ridge, with u > 0, v > 0 and w = 0, the y-sum of S.U (cell-centre
// velocity) is <= 0 in every group and < 0 where C_D > 0; TSSGroup::sdotu
// (the SdotU column of the group file) is its y-mean
TEST_F(TerrainTSSTest, source_opposes_flow)
{
    m_z1 = 1.5_rt;
    setup_terrain("terrain_tss_ridge_t6.amrwind", ridge_heights());
    set_velocity(true);
    {
        amrex::ParmParse pp("TerrainTSSForcing");
        pp.add("group_output_interval", 1);
    }
    auto src = make_src();
    kynema_sgf::pde::icns::TerrainTSSForcing tss(sim());
    tss(0, kynema_sgf::FieldState::New, src);

    amrex::Gpu::DeviceVector<amrex::Real> acc(
        static_cast<std::size_t>(nx) * nz, 0.0_rt);
    amrex::Real* ap = acc.data();
    const auto fn = analytic(0, true);
    const auto& s = src.const_arrays();
    amrex::ParallelFor(src, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
        amrex::Real sdu = 0.0_rt;
        for (int n = 0; n < AMREX_SPACEDIM; ++n) {
            sdu += s[nbx](i, j, k, n) * fn(i, j, k, n);
        }
        if (sdu != 0.0_rt) {
            amrex::Gpu::Atomic::AddNoRet(&ap[(i * nz) + k], sdu);
        }
    });
    amrex::Gpu::streamSynchronize();
    amrex::Vector<amrex::Real> sums(acc.size());
    amrex::Gpu::copy(
        amrex::Gpu::deviceToHost, acc.begin(), acc.end(), sums.begin());
    amrex::ParallelDescriptor::ReduceRealSum(
        sums.data(), static_cast<int>(sums.size()));

    int n_checked = 0;
    for (const auto& g : tss.level_data(0).groups) {
        const amrex::Real sum = sums[(g.i * nz) + g.k];
        EXPECT_LE(sum, 0.0_rt) << "i = " << g.i << ", k = " << g.k;
        EXPECT_NEAR(g.sdotu * ny, sum, (1.0e-12_rt * std::abs(sum)) + 1.0e-15_rt)
            << "i = " << g.i << ", k = " << g.k;
        if (g.drag.cd > 0.0_rt) {
            EXPECT_LT(sum, 0.0_rt) << "i = " << g.i << ", k = " << g.k;
            ++n_checked;
        }
    }
    EXPECT_GT(n_checked, 0);
}

// T5: non-periodic uniform slope sigma, velocity U0 (cos phi, 0, sin phi)
// parallel to it. Every terrain-fluid cell follows B7-B8; away from the two
// end columns tau~_x = C_D U0^2, and where both a z-face and an x-face are
// walls the recovered global stress has tau_z / tau_x = tan phi
TEST_F(TerrainTSSTest, source_slope_parallel)
{
    constexpr amrex::Real sigma = 0.25_rt;
    const amrex::Real u0 = 2.0_rt;
    m_periodic_x = false;
    m_z1 = 1.5_rt;
    amrex::Vector<amrex::Real> h(nx);
    for (int i = 0; i < nx; ++i) {
        h[i] = 2.2_rt + (sigma * (i + 0.5_rt));
    }
    setup_terrain("terrain_tss_slope_t5.amrwind", h);
    const amrex::Real phi = std::atan(sigma);
    UniformVelocity uvel;
    uvel.u[0] = u0 * std::cos(phi);
    uvel.u[2] = u0 * std::sin(phi);
    set_uniform_velocity(uvel);
    auto src = make_src();
    kynema_sgf::pde::icns::TerrainTSSForcing tss(sim());
    tss(0, kynema_sgf::FieldState::New, src);

    const auto& geom = sim().repo().mesh().Geom(0);
    const TSSGeometry tg{
        kynema_sgf::terraindrag::make_terrain_column(terrain(), geom, 0),
        m_z1};
    auto& repo = sim().repo();
    const auto& tau = repo.get_field(tf::stress)(0).const_arrays();
    const auto& cd = repo.get_field(tf::cd)(0).const_arrays();
    const auto& s = src.const_arrays();
    const amrex::Real dx = geom.CellSize(0);
    const amrex::Real dz = geom.CellSize(2);
    const amrex::Real u0sq = u0 * u0;
    const amrex::Real tan_phi = sigma;
    const auto counts = amrex::ParReduce(
        amrex::TypeList<
            amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum>{},
        amrex::TypeList<amrex::Long, amrex::Long, amrex::Long>{}, src,
        amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k)
            -> amrex::GpuTuple<amrex::Long, amrex::Long, amrex::Long> {
            const TSSCell m = tg.cell(i, k);
            if (!m.terrain_fluid()) {
                return {0, 0, 0};
            }
            const amrex::Real taut_x = tau[nbx](i, j, k, 0);
            const amrex::Real taut_y = tau[nbx](i, j, k, 1);
            amrex::Real S[3] = {0.0_rt};
            expected_source(m, taut_x, taut_y, dx, dz, S);
            amrex::Long bad = 0;
            for (int n = 0; n < 3; ++n) {
                bad += differs(s[nbx](i, j, k, n), S[n], 1.0e-13_rt);
            }
            bad += static_cast<amrex::Long>(taut_y != 0.0_rt);
            const bool interior = (i >= 1) && (i <= nx - 2);
            amrex::Long both = 0;
            if (interior) {
                bad += static_cast<amrex::Long>(!(taut_x > 0.0_rt));
                bad += differs(taut_x, cd[nbx](i, j, k) * u0sq, 1.0e-12_rt);
                const int nv = m.n_w + m.n_e;
                if ((m.n_h > 0) && (nv > 0)) {
                    const amrex::Real tx = -s[nbx](i, j, k, 0) * dz / m.n_h;
                    const amrex::Real tz = -s[nbx](i, j, k, 2) * dx / nv;
                    bad += differs(tz / tx, tan_phi, 1.0e-12_rt);
                    both = 1;
                }
            }
            return {bad, static_cast<amrex::Long>(interior), both};
        });
    amrex::Long bad = amrex::get<0>(counts);
    amrex::Long n_interior = amrex::get<1>(counts);
    amrex::Long n_both = amrex::get<2>(counts);
    amrex::ParallelDescriptor::ReduceLongSum(bad);
    amrex::ParallelDescriptor::ReduceLongSum(n_interior);
    amrex::ParallelDescriptor::ReduceLongSum(n_both);
    EXPECT_EQ(bad, 0);
    EXPECT_GT(n_interior, 0);
    EXPECT_GT(n_both, 0);
}

// B8 with n_V = 2: in a one-column notch both side faces are walls, so
// S_y = -(n_H / dz + 2 / dx) tau~_y; every terrain-fluid cell (notch, steps,
// flat) follows B7-B8
TEST_F(TerrainTSSTest, source_notch_counts_twice)
{
    m_z1 = 1.5_rt;
    amrex::Vector<amrex::Real> h(nx, 3.2_rt);
    h[10] = 1.2_rt;
    for (int i = 20; i < 24; ++i) {
        h[i] = 6.2_rt;
    }
    setup_terrain("terrain_tss_notch_source.amrwind", h);
    set_velocity();
    auto src = make_src();
    kynema_sgf::pde::icns::TerrainTSSForcing tss(sim());
    tss(0, kynema_sgf::FieldState::New, src);

    const auto& geom = sim().repo().mesh().Geom(0);
    const TSSGeometry tg{
        kynema_sgf::terraindrag::make_terrain_column(terrain(), geom, 0),
        m_z1};
    const auto& tau = sim().repo().get_field(tf::stress)(0).const_arrays();
    const auto& s = src.const_arrays();
    const amrex::Real dx = geom.CellSize(0);
    const amrex::Real dz = geom.CellSize(2);
    const auto counts = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
        amrex::TypeList<amrex::Long, amrex::Long>{}, src, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k)
            -> amrex::GpuTuple<amrex::Long, amrex::Long> {
            const TSSCell m = tg.cell(i, k);
            if (!m.terrain_fluid()) {
                return {0, 0};
            }
            const amrex::Real taut_y = tau[nbx](i, j, k, 1);
            amrex::Real S[3] = {0.0_rt};
            expected_source(m, tau[nbx](i, j, k, 0), taut_y, dx, dz, S);
            amrex::Long bad = 0;
            for (int n = 0; n < 3; ++n) {
                bad += differs(s[nbx](i, j, k, n), S[n], 1.0e-13_rt);
            }
            amrex::Long notch = 0;
            if ((m.n_w == 1) && (m.n_e == 1)) {
                bad += differs(
                    s[nbx](i, j, k, 1),
                    -((m.n_h / dz) + (2.0_rt / dx)) * taut_y, 1.0e-13_rt);
                notch = static_cast<amrex::Long>(taut_y != 0.0_rt);
            }
            return {bad, notch};
        });
    amrex::Long bad = amrex::get<0>(counts);
    amrex::Long n_notch = amrex::get<1>(counts);
    amrex::ParallelDescriptor::ReduceLongSum(bad);
    amrex::ParallelDescriptor::ReduceLongSum(n_notch);
    EXPECT_EQ(bad, 0);
    EXPECT_GT(n_notch, 0);
}

// The sign of B8 (tss_source_sign = -1). Uniform U on flat terrain on a face,
// z1 = dz / 2 so P is the first-cell centre: S = -C_D |U| (u, v, 0) / dz with
// the neutral C_D = (kappa / ln(z~_eff / z0))^2, hence S.U < 0. Fails if the
// sign constant is flipped.
TEST_F(TerrainTSSTest, source_sign_constant)
{
    m_z1 = 0.5_rt;
    setup_terrain(
        "terrain_tss_flat_sign.amrwind", amrex::Vector<amrex::Real>(nx, 5.0_rt));
    UniformVelocity uvel;
    uvel.u[0] = 1.0_rt;
    uvel.u[1] = 0.5_rt;
    set_uniform_velocity(uvel);
    auto src = make_src();
    kynema_sgf::pde::icns::TerrainTSSForcing tss(sim());
    tss(0, kynema_sgf::FieldState::New, src);

    const auto& p = tss.drag_params();
    const amrex::Real lg = std::log(0.5_rt / p.z0);
    const amrex::Real cd = (p.kappa * p.kappa) / (lg * lg);
    for (const auto& g : tss.level_data(0).groups) {
        EXPECT_NEAR(g.drag.cd, cd, 1.0e-12_rt * cd);
    }
    const amrex::Real q = std::sqrt(
        (uvel.u[0] * uvel.u[0]) + (uvel.u[1] * uvel.u[1]));
    const amrex::Real sx = -cd * q * uvel.u[0];
    const amrex::Real sy = -cd * q * uvel.u[1];
    const amrex::Real ux = uvel.u[0];
    const amrex::Real uy = uvel.u[1];
    const auto& s = src.const_arrays();
    const auto counts = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
        amrex::TypeList<amrex::Long, amrex::Long>{}, src, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k)
            -> amrex::GpuTuple<amrex::Long, amrex::Long> {
            const auto& a = s[nbx];
            if (k != 5) {
                return {
                    static_cast<amrex::Long>(
                        (a(i, j, k, 0) != 0.0_rt) || (a(i, j, k, 1) != 0.0_rt) ||
                        (a(i, j, k, 2) != 0.0_rt)),
                    0};
            }
            amrex::Long bad = differs(a(i, j, k, 0), sx, 1.0e-12_rt) +
                              differs(a(i, j, k, 1), sy, 1.0e-12_rt);
            bad += static_cast<amrex::Long>(a(i, j, k, 2) != 0.0_rt);
            bad += static_cast<amrex::Long>(
                !(((a(i, j, k, 0) * ux) + (a(i, j, k, 1) * uy)) < 0.0_rt));
            return {bad, 1};
        });
    amrex::Long bad = amrex::get<0>(counts);
    amrex::Long n = amrex::get<1>(counts);
    amrex::ParallelDescriptor::ReduceLongSum(bad);
    amrex::ParallelDescriptor::ReduceLongSum(n);
    EXPECT_EQ(bad, 0);
    EXPECT_EQ(n, static_cast<amrex::Long>(nx) * ny);
}

// ---------------------------------------------------------------------------
// Phase 8: mesh refinement and configuration
// ---------------------------------------------------------------------------

// T10: level 1 covering the whole domain (ratio 2). On each level one
// evaluation equals a host single-level computation at that level's
// resolution, and no stencil reaches a coarse-interpolated cell
TEST_F(TerrainTSSTest, two_level_whole_domain)
{
    m_z1 = 2.5_rt;
    m_refine_boxes = {"0 0 0 32 8 16"};
    setup_terrain("terrain_tss_ridge_2lev.amrwind", ridge_heights());
    ASSERT_EQ(sim().repo().num_active_levels(), 2);
    const auto& amr = sim().repo().mesh();
    ASSERT_EQ(
        amr.boxArray(1).numPts(), static_cast<amrex::Long>(8) * nx * ny * nz);
    set_velocity();

    kynema_sgf::pde::icns::TerrainTSSForcing tss(sim());
    for (int lev = 0; lev < 2; ++lev) {
        auto src = make_src(lev);
        tss(lev, kynema_sgf::FieldState::New, src);
        EXPECT_FALSE(tss.level_data(lev).skipped);
        EXPECT_TRUE(tss.level_data(lev).used_halo_copy);
        expect_level_matches_host(tss, lev, src);
        const auto& ba = amr.boxArray(lev);
        const auto st = kynema_sgf::terraindrag::tss_geometry_stats(
            terrain(), amr.Geom(lev), lev, m_z1, &ba);
        EXPECT_EQ(st.n_coarse_fine, 0);
    }
}

// Level 0 reads the state directly (n_g = 3); level 1 needs n_g = 4 and uses
// the fillpatched copy. Both match the host computation, with stencils
// crossing the 8-cell boxes.
TEST_F(TerrainTSSTest, two_level_halo_paths)
{
    m_z1 = 0.75_rt;
    m_refine_boxes = {"0 0 0 32 8 16"};
    setup_terrain("terrain_tss_ridge_2lev_halo.amrwind", ridge_heights());
    ASSERT_EQ(sim().repo().num_active_levels(), 2);
    set_velocity();

    kynema_sgf::pde::icns::TerrainTSSForcing tss(sim());
    for (int lev = 0; lev < 2; ++lev) {
        auto src = make_src(lev);
        tss(lev, kynema_sgf::FieldState::New, src);
        expect_level_matches_host(tss, lev, src);
    }
    EXPECT_FALSE(tss.level_data(0).used_halo_copy);
    EXPECT_TRUE(tss.level_data(1).used_halo_copy);
}

// A level refined only above the terrain band is skipped: no halo fill, no
// groups, nothing added to src_term
TEST_F(TerrainTSSTest, level_skip)
{
    m_z1 = 2.5_rt;
    m_refine_boxes = {"0 0 10 32 8 16"};
    setup_terrain(
        "terrain_tss_flat_skip.amrwind", amrex::Vector<amrex::Real>(nx, 3.2_rt));
    ASSERT_EQ(sim().repo().num_active_levels(), 2);
    const auto& amr = sim().repo().mesh();
    const auto band =
        kynema_sgf::terraindrag::tss_k_range(terrain(), amr.Geom(1), 1);
    ASSERT_GT(amr.boxArray(1).minimalBox().smallEnd(2), band.hi);
    set_velocity();

    kynema_sgf::pde::icns::TerrainTSSForcing tss(sim());
    auto src0 = make_src(0);
    auto src1 = make_src(1);
    tss(0, kynema_sgf::FieldState::New, src0);
    tss(1, kynema_sgf::FieldState::New, src1);

    const auto& d0 = tss.level_data(0);
    EXPECT_FALSE(d0.skipped);
    EXPECT_EQ(static_cast<int>(d0.groups.size()), nx);
    EXPECT_GT(src0.norminf(0), 0.0_rt);

    const auto& d1 = tss.level_data(1);
    EXPECT_TRUE(d1.skipped);
    EXPECT_TRUE(d1.groups.empty());
    EXPECT_FALSE(d1.used_halo_copy);
    for (int n = 0; n < 3; ++n) {
        EXPECT_EQ(src1.norminf(n), 0.0_rt);
    }
}

// M21: level 1 over the middle half of x (all y and z). Stencils near its x
// ends read coarse-interpolated ghost cells; the count equals a direct
// per-cell count, and is zero without the BoxArray
TEST_F(TerrainTSSTest, coarse_fine_count)
{
    m_z1 = 2.5_rt;
    m_refine_boxes = {"8 0 0 24 8 16"};
    setup_terrain("terrain_tss_ridge_cf.amrwind", ridge_heights());
    ASSERT_EQ(sim().repo().num_active_levels(), 2);
    const auto& amr = sim().repo().mesh();
    const auto& geom = amr.Geom(1);
    const auto& ba = amr.boxArray(1);
    ASSERT_LT(ba.minimalBox().length(0), geom.Domain().length(0));

    const TSSGeometry tg{
        kynema_sgf::terraindrag::make_terrain_column_host(terrain(), geom, 1),
        m_z1};
    const auto& col = tg.col;
    amrex::Long expected = 0;
    for (int b = 0; b < static_cast<int>(ba.size()); ++b) {
        const amrex::Box bx = ba[b];
        for (int k = bx.smallEnd(2); k <= bx.bigEnd(2); ++k) {
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    const TSSCell m = tg.cell(i, k);
                    if (!m.terrain_fluid() || (m.z1m == 0.0_rt)) {
                        continue;
                    }
                    bool outside = false;
                    for (int c = 0; c < 4; ++c) {
                        const int ii = m.i0 + (c % 2);
                        const int kk = m.k0 + (c / 2);
                        if (!col.exists_x(ii) || !col.exists_k(kk) ||
                            col.is_solid(ii, kk)) {
                            continue;
                        }
                        const int iw = col.periodic_x ? col.wrap_i(ii) : ii;
                        outside = outside ||
                                  !ba.contains(amrex::IntVect(iw, j, kk));
                    }
                    expected += static_cast<amrex::Long>(outside);
                }
            }
        }
    }
    EXPECT_GT(expected, 0);
    const auto st =
        kynema_sgf::terraindrag::tss_geometry_stats(terrain(), geom, 1, m_z1, &ba);
    EXPECT_EQ(st.n_coarse_fine, expected);
    EXPECT_EQ(
        kynema_sgf::terraindrag::tss_geometry_stats(terrain(), geom, 1, m_z1)
            .n_coarse_fine,
        0);
}

// T13 (rules): S7 with TerrainMirrorForcing allowed alone (Q29); the drag
// rule is reported first
TEST(TerrainIBMConfig, rules)
{
    using kynema_sgf::terraindrag::terrain_ibm_configuration;
    using kynema_sgf::terraindrag::TerrainIBMConfig;
    using V = amrex::Vector<std::string>;
    const std::string mirror = "TerrainMirrorForcing";
    const std::string tss = "TerrainTSSForcing";
    const std::string drag = "DragForcing";
    const std::string body = "BodyForce";

    EXPECT_EQ(terrain_ibm_configuration(V{}), TerrainIBMConfig::ok);
    EXPECT_EQ(terrain_ibm_configuration(V{body}), TerrainIBMConfig::ok);
    EXPECT_EQ(terrain_ibm_configuration(V{body, drag}), TerrainIBMConfig::ok);
    EXPECT_EQ(terrain_ibm_configuration(V{mirror}), TerrainIBMConfig::ok);
    EXPECT_EQ(
        terrain_ibm_configuration(V{body, mirror, tss}), TerrainIBMConfig::ok);
    EXPECT_EQ(
        terrain_ibm_configuration(V{tss, mirror}), TerrainIBMConfig::ok);
    EXPECT_EQ(
        terrain_ibm_configuration(V{tss}),
        TerrainIBMConfig::tss_without_mirror);
    EXPECT_EQ(
        terrain_ibm_configuration(V{body, tss}),
        TerrainIBMConfig::tss_without_mirror);
    EXPECT_EQ(
        terrain_ibm_configuration(V{drag, mirror}),
        TerrainIBMConfig::drag_with_terrain_ibm);
    EXPECT_EQ(
        terrain_ibm_configuration(V{mirror, tss, drag}),
        TerrainIBMConfig::drag_with_terrain_ibm);
    EXPECT_EQ(
        terrain_ibm_configuration(V{drag, tss}),
        TerrainIBMConfig::drag_with_terrain_ibm);
}

} // namespace kynema_sgf_tests
