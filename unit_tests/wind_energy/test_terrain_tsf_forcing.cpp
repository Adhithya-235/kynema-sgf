#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <numbers>
#include <string>
#include <vector>

#include "ks_test_utils/MeshTest.H"
#include "src/equation_systems/PDEBase.H"
#include "src/equation_systems/icns/source_terms/TerrainTSSForcing.H"
#include "src/equation_systems/temperature/source_terms/TerrainSolidTempForcing.H"
#include "src/equation_systems/temperature/source_terms/TerrainTSFForcing.H"
#include "src/physics/TerrainColumn.H"
#include "src/physics/TerrainDrag.H"
#include "src/physics/TerrainSurfaceLayer.H"
#include "src/physics/TerrainTSSGeometry.H"
#include "src/utilities/YLineSums.H"
#include "src/utilities/tensor_ops.H"
#include "src/wind_energy/MOData.H"
#include "src/wind_energy/ShearStress.H"
#include "AMReX_FArrayBox.H"
#include "AMReX_GpuAsyncArray.H"
#include "AMReX_ParReduce.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf_tests {

namespace {
namespace td = kynema_sgf::terraindrag;
using td::TSSCell;
using td::TSSGeometry;
using td::TSSThermalParams;

constexpr int nx = 16;
constexpr int ny = 8;
constexpr int nz = 16;
constexpr amrex::Real two_pi = 2.0_rt * std::numbers::pi_v<amrex::Real>;

//! Velocity varying in x, y, z (cell centre x, y, z; dx = 1)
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
        return 0.5_rt + (0.2_rt * std::cos(ax)) + (0.3_rt * std::sin(ay));
    }
    return 0.1_rt * std::sin(ax + 0.3_rt);
}

//! Potential temperature varying in x, y, z
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
theta_fn(const amrex::Real x, const amrex::Real y, const amrex::Real z)
{
    const amrex::Real ax = two_pi * x / nx;
    const amrex::Real ay = two_pi * y / ny;
    return 300.0_rt + (0.02_rt * z) + (0.3_rt * std::sin(ay + 0.5_rt)) +
           (0.2_rt * std::cos(ax));
}

//! Terrain file sampled at the cell centres x = i + 0.5 (dx = 1), wrapped
//! periodically, so bilinear interpolation returns h[i] exactly
void write_column_terrain(
    const std::string& fname, const amrex::Vector<amrex::Real>& h)
{
    if (amrex::ParallelDescriptor::IOProcessor()) {
        constexpr int pad = 4;
        const amrex::Vector<amrex::Real> ys{{-1.0_rt, ny + 1.0_rt}};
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

amrex::Vector<amrex::Real> ridge_heights()
{
    amrex::Vector<amrex::Real> h(nx);
    for (int i = 0; i < nx; ++i) {
        const amrex::Real s = ((i + 0.5_rt) - 8.0_rt) / 4.0_rt;
        const amrex::Real c =
            std::cos(0.5_rt * std::numbers::pi_v<amrex::Real> * s);
        h[i] = 2.1_rt + ((std::abs(s) < 1.0_rt) ? (4.0_rt * c * c) : 0.0_rt);
    }
    return h;
}

//! Group means of a set of y-samples (terrain frame = global, flat)
td::TSSGroupMeans means_of(
    const amrex::Vector<amrex::Real>& u,
    const amrex::Vector<amrex::Real>& v,
    const amrex::Vector<amrex::Real>& th,
    const amrex::Real zeff)
{
    td::TSSGroupMeans g;
    const auto n = static_cast<amrex::Real>(u.size());
    for (amrex::Long j = 0; j < u.size(); ++j) {
        const amrex::Real q = std::sqrt((u[j] * u[j]) + (v[j] * v[j]));
        g.ut += u[j] / n;
        g.vt += v[j] / n;
        g.q += q / n;
        g.qut += q * u[j] / n;
        g.qvt += q * v[j] / n;
        g.q4 += (q * q) * (q * q) / n;
        g.theta += th[j] / n;
        g.qtheta += q * th[j] / n;
    }
    g.zeff = zeff;
    return g;
}

//! MOData filled as ABLWallFunction (constructor + update_umean) fills it
//! for the nonlinear model, from the same means
kynema_sgf::MOData wall_function_modata(
    const td::TSSGroupMeans& g,
    const td::TSSDragParams& p,
    const TSSThermalParams& th,
    const amrex::Real t)
{
    kynema_sgf::MOData mo{};
    mo.kappa = p.kappa;
    mo.beta_m = p.beta_m;
    mo.gamma_m = p.gamma_m;
    mo.beta_h = th.beta_h;
    mo.gamma_h = th.gamma_h;
    mo.gravity = th.gravity;
    mo.z0 = p.z0;
    mo.z0t = p.z0;
    mo.zref = g.zeff;
    mo.use_mean_vel_mag = true;
    if (th.surface.heat_flux) {
        mo.alg_type = kynema_sgf::MOData::ThetaCalcType::HEAT_FLUX;
        mo.surf_temp_flux = th.surface.flux;
        mo.surf_temp = 0.0_rt;
    } else {
        mo.alg_type = kynema_sgf::MOData::ThetaCalcType::SURFACE_TEMPERATURE;
        mo.surf_temp_flux = 0.0_rt;
        mo.surf_temp = th.surface.surface_temperature(t);
    }
    mo.vel_mean = {g.ut, g.vt, 0.0_rt};
    mo.vmag_mean = g.q;
    mo.Su_mean = g.qut;
    mo.Sv_mean = g.qvt;
    mo.FhFh_mean = 0.0_rt;
    mo.Stheta_mean = g.qtheta;
    mo.theta_mean = g.theta;
    mo.vmean_mag = std::sqrt((g.ut * g.ut) + (g.vt * g.vt));
    mo.utau = 0.0_rt;
    mo.update_fluxes();
    return mo;
}

//! A spanwise-varying group of 8 samples, air cooler than ~300 K
void sample_group(
    amrex::Vector<amrex::Real>& u,
    amrex::Vector<amrex::Real>& v,
    amrex::Vector<amrex::Real>& th)
{
    u.resize(ny);
    v.resize(ny);
    th.resize(ny);
    for (int j = 0; j < ny; ++j) {
        const amrex::Real y = j + 0.5_rt;
        u[j] = vel_fn(0, 3.5_rt, y, 4.5_rt);
        v[j] = vel_fn(1, 3.5_rt, y, 4.5_rt);
        th[j] = theta_fn(3.5_rt, y, 4.5_rt);
    }
}

TSSThermalParams heat_flux_params(const amrex::Real q0)
{
    TSSThermalParams th;
    th.active = true;
    th.surface.heat_flux = true;
    th.surface.flux = q0;
    return th;
}
} // namespace

// ---------------------------------------------------------------------------
// Host tests
// ---------------------------------------------------------------------------

// D1: one call with 4 components gives exactly the 3-component velocity
// sample and the 1-component theta sample (same stencil, weights and W)
TEST(TSSSample, n_components)
{
    const amrex::Box bx(amrex::IntVect(-2, 0, -2), amrex::IntVect(nx + 1, 1, nz + 1));
    amrex::FArrayBox fab(bx, 4, amrex::The_Cpu_Arena());
    const auto arr = fab.array();
    for (int k = -2; k <= nz + 1; ++k) {
        for (int j = 0; j <= 1; ++j) {
            for (int i = -2; i <= nx + 1; ++i) {
                for (int n = 0; n < 4; ++n) {
                    arr(i, j, k, n) =
                        std::sin((0.3_rt * i) + n) * std::cos(0.2_rt * k) +
                        (0.1_rt * j) + (300.0_rt * (n == 3 ? 1 : 0));
                }
            }
        }
    }
    const auto carr = fab.const_array();
    amrex::Vector<amrex::Real> h(nx, -1.0_rt);
    h[4] = 2.7_rt; // (4, 2) solid: rescaled weights
    td::TerrainColumn col;
    col.h = h.data();
    col.nx = nx;
    col.nz = nz;
    col.dz = 1.0_rt;
    col.dx = 1.0_rt;
    col.periodic_x = true;

    for (const amrex::Real a : {0.0_rt, 0.3_rt, 0.8_rt}) {
        for (const amrex::Real b : {0.1_rt, 0.6_rt}) {
            amrex::Real out4[4] = {0.0_rt};
            amrex::Real out3[3] = {0.0_rt};
            amrex::Real out1[1] = {0.0_rt};
            const amrex::Real w4 =
                td::tss_sample<4>(carr, col, 4, 0, 2, a, b, out4);
            const amrex::Real w3 = td::tss_sample(carr, col, 4, 0, 2, a, b, out3);
            const amrex::Real w1 =
                td::tss_sample<1>(carr, col, 4, 0, 2, a, b, out1, 3);
            EXPECT_EQ(w4, w3);
            EXPECT_EQ(w4, w1);
            for (int n = 0; n < 3; ++n) {
                EXPECT_EQ(out4[n], out3[n]);
            }
            // Same cells and weights; the compiler may contract the
            // multiply-adds differently for NC = 1 and 4 (1 ulp)
            EXPECT_NEAR(out4[3], out1[0], 1.0e-14_rt * std::abs(out1[0]));
        }
    }
}

// U2 (host): heat flux 0 gives bit-identical momentum coefficients and no
// heat flux, for both wall models
TEST(TSSSurfaceLayer, neutral_limit)
{
    amrex::Vector<amrex::Real> u;
    amrex::Vector<amrex::Real> v;
    amrex::Vector<amrex::Real> th;
    sample_group(u, v, th);
    const auto g = means_of(u, v, th, 0.75_rt);
    for (const auto model :
         {td::TSSShearModel::nonlinear, td::TSSShearModel::weibrasseur}) {
        td::TSSDragParams p;
        p.z0 = 1.0e-3_rt;
        p.model = model;
        p.wb_beta = 0.7_rt;
        const auto neutral = td::tss_stress_coefficients(
            g.ut, g.vt, g.q, g.qut, g.qvt, g.q4, g.zeff, p);
        const auto res =
            td::tss_surface_layer(g, p, heat_flux_params(0.0_rt), 0.0_rt);
        EXPECT_EQ(res.drag.ustar, neutral.ustar);
        EXPECT_EQ(res.drag.cd, neutral.cd);
        EXPECT_EQ(res.drag.a, neutral.a);
        EXPECT_EQ(res.drag.bx, neutral.bx);
        EXPECT_EQ(res.drag.by, neutral.by);
        EXPECT_EQ(res.drag.flag, neutral.flag);
        EXPECT_EQ(res.heat.ctheta, 0.0_rt);
        EXPECT_EQ(res.heat.flag, td::TSSHeatResult::unresolved);
        EXPECT_EQ(res.heat_model.calc_theta(g.q, g.theta), 0.0_rt);
    }
}

// U3 / U4 (host): same u*, L, Theta0 and calc_theta as the wall function
// filled from the same means; the y-mean of F_tot = -calc_theta is Q0
TEST(TSSSurfaceLayer, matches_abl_wall_function)
{
    amrex::Vector<amrex::Real> u;
    amrex::Vector<amrex::Real> v;
    amrex::Vector<amrex::Real> th;
    sample_group(u, v, th);
    const auto g = means_of(u, v, th, 0.5_rt);
    td::TSSDragParams p;
    p.z0 = 1.0e-3_rt;
    for (const amrex::Real q0 : {0.05_rt, -0.02_rt}) {
        const auto thp = heat_flux_params(q0);
        const auto res = td::tss_surface_layer(g, p, thp, 0.0_rt);
        const auto mo = wall_function_modata(g, p, thp, 0.0_rt);
        const kynema_sgf::ShearStressNonlinear ref(mo);
        constexpr amrex::Real tol = 1.0e-12_rt;
        EXPECT_NEAR(res.drag.ustar, mo.utau, tol * mo.utau);
        EXPECT_NEAR(res.heat.obukhov, mo.L, tol * std::abs(mo.L));
        EXPECT_NEAR(res.heat.theta0, mo.surf_temp, tol * mo.surf_temp);
        EXPECT_EQ(res.heat.q0, q0);
        EXPECT_EQ(res.heat.flag, td::TSSHeatResult::ok);
        // Stable (q0 < 0): L > 0; unstable: L < 0
        EXPECT_LT(res.heat.obukhov * q0, 0.0_rt);

        amrex::Real fmean = 0.0_rt;
        for (int j = 0; j < ny; ++j) {
            const amrex::Real q = std::sqrt((u[j] * u[j]) + (v[j] * v[j]));
            const amrex::Real wall = res.heat_model.calc_theta(q, th[j]);
            EXPECT_NEAR(
                wall, ref.calc_theta(q, th[j]),
                1.0e-10_rt * std::abs(ref.calc_theta(q, th[j])));
            // F_tot = C_Theta q (theta - Theta0) = -calc_theta (M23)
            EXPECT_NEAR(
                -wall, res.heat.ctheta * q * (th[j] - res.heat.theta0),
                1.0e-10_rt * std::abs(wall));
            fmean += -wall / ny;
        }
        EXPECT_NEAR(fmean, q0, 1.0e-10_rt * std::abs(q0));
    }
}

// Surface-temperature mode: Theta0(t) from the rate law, Q0 returned
TEST(TSSSurfaceLayer, surface_temperature_mode)
{
    amrex::Vector<amrex::Real> u;
    amrex::Vector<amrex::Real> v;
    amrex::Vector<amrex::Real> th;
    sample_group(u, v, th);
    const auto g = means_of(u, v, th, 0.5_rt);
    td::TSSDragParams p;
    p.z0 = 1.0e-3_rt;
    TSSThermalParams thp;
    thp.active = true;
    thp.surface.heat_flux = false;
    thp.surface.init = 300.0_rt;
    thp.surface.rate = 3.6_rt;
    thp.surface.tstart = 100.0_rt;
    const amrex::Real t = 1100.0_rt;
    EXPECT_NEAR(thp.surface.surface_temperature(t), 301.0_rt, 1.0e-12_rt);
    EXPECT_EQ(thp.surface.surface_temperature(50.0_rt), 300.0_rt);

    const auto res = td::tss_surface_layer(g, p, thp, t);
    const auto mo = wall_function_modata(g, p, thp, t);
    EXPECT_EQ(res.heat.theta0, thp.surface.surface_temperature(t));
    EXPECT_NEAR(
        res.heat.q0, mo.surf_temp_flux, 1.0e-12_rt * std::abs(mo.surf_temp_flux));
    // Surface warmer than the air: heat flux into the air
    EXPECT_GT(res.heat.q0, 0.0_rt);
    EXPECT_EQ(res.heat.flag, td::TSSHeatResult::ok);
}

// Guards: Theta0 = <theta> with uniform theta gives Q0 = 0 (unresolved);
// still air gives no surface layer at all
TEST(TSSSurfaceLayer, flux_guard)
{
    amrex::Vector<amrex::Real> u;
    amrex::Vector<amrex::Real> v;
    amrex::Vector<amrex::Real> th;
    sample_group(u, v, th);
    for (auto& t : th) {
        t = 301.0_rt;
    }
    const auto g = means_of(u, v, th, 0.5_rt);
    td::TSSDragParams p;
    p.z0 = 1.0e-3_rt;
    TSSThermalParams thp;
    thp.active = true;
    thp.surface.heat_flux = false;
    thp.surface.init = 301.0_rt;
    const auto res = td::tss_surface_layer(g, p, thp, 0.0_rt);
    EXPECT_EQ(res.heat.ctheta, 0.0_rt);
    EXPECT_EQ(res.heat.flag, td::TSSHeatResult::unresolved);
    EXPECT_GT(res.drag.cd, 0.0_rt);

    const amrex::Vector<amrex::Real> zero(ny, 0.0_rt);
    const auto still = td::tss_surface_layer(
        means_of(zero, zero, th, 0.5_rt), p, heat_flux_params(0.05_rt), 0.0_rt);
    EXPECT_EQ(still.drag.flag, td::TSSDragResult::small_speed);
    EXPECT_EQ(still.heat.flag, td::TSSHeatResult::no_surface_layer);
    EXPECT_EQ(still.heat.ctheta, 0.0_rt);
    EXPECT_EQ(still.heat_model.calc_theta(1.0_rt, 290.0_rt), 0.0_rt);
}

// U8: every S8 rule
TEST(TerrainTSFConfig, rules)
{
    using td::terrain_tsf_configuration;
    using td::TerrainTSFConfig;
    using V = amrex::Vector<std::string>;
    const V icns{"TerrainMirrorForcing", "TerrainTSSForcing"};
    const V both{"TerrainTSFForcing", "TerrainSolidTempForcing"};

    EXPECT_EQ(
        terrain_tsf_configuration(icns, V{}, false, false),
        TerrainTSFConfig::ok);
    EXPECT_EQ(
        terrain_tsf_configuration(V{}, V{"DragTempForcing"}, false, false),
        TerrainTSFConfig::ok);
    EXPECT_EQ(
        terrain_tsf_configuration(icns, both, true, false),
        TerrainTSFConfig::ok);
    EXPECT_EQ(
        terrain_tsf_configuration(icns, V{"TerrainTSFForcing"}, true, false),
        TerrainTSFConfig::tsf_without_solid);
    EXPECT_EQ(
        terrain_tsf_configuration(
            icns, V{"TerrainSolidTempForcing"}, true, false),
        TerrainTSFConfig::solid_without_tsf);
    EXPECT_EQ(
        terrain_tsf_configuration(
            icns,
            V{"TerrainTSFForcing", "TerrainSolidTempForcing",
              "DragTempForcing"},
            true, false),
        TerrainTSFConfig::drag_temp_with_tsf);
    EXPECT_EQ(
        terrain_tsf_configuration(
            V{"TerrainMirrorForcing"}, both, true, false),
        TerrainTSFConfig::tsf_without_tss);
    EXPECT_EQ(
        terrain_tsf_configuration(V{"TerrainTSSForcing"}, both, true, false),
        TerrainTSFConfig::tsf_without_mirror);
    EXPECT_EQ(
        terrain_tsf_configuration(icns, both, false, false),
        TerrainTSFConfig::tsf_without_temp_mask);
    EXPECT_EQ(
        terrain_tsf_configuration(icns, both, true, true),
        TerrainTSFConfig::tsf_with_timetable);
}

// ---------------------------------------------------------------------------
// Fixture tests
// ---------------------------------------------------------------------------

class TerrainTSFTest : public MeshTest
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
            pp.add("max_level", 0);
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
        for (const std::string side : {"zlo", "zhi"}) {
            amrex::ParmParse pp(side);
            pp.add("type", std::string("slip_wall"));
        }
        {
            amrex::ParmParse pp("incflo");
            amrex::Vector<std::string> physics{"TerrainDrag"};
            pp.addarr("physics", physics);
            pp.add("use_godunov", 1);
        }
        {
            amrex::ParmParse pp("ICNS");
            amrex::Vector<std::string> sources{
                "TerrainMirrorForcing", "TerrainTSSForcing"};
            pp.addarr("source_terms", sources);
        }
        if (m_list_temperature) {
            amrex::ParmParse pp("Temperature");
            amrex::Vector<std::string> sources{
                "TerrainTSFForcing", "TerrainSolidTempForcing"};
            pp.addarr("source_terms", sources);
        }
        {
            amrex::ParmParse pp("velocity_diffusion");
            pp.add("mask_terrain_faces", true);
        }
        {
            amrex::ParmParse pp("temperature_diffusion");
            pp.add("mask_terrain_faces", true);
        }
        {
            amrex::ParmParse pp("TerrainTSSForcing");
            pp.add("sampling_distance", m_z1);
            pp.add("output_diagnostics", true);
        }
        {
            amrex::ParmParse pp("TerrainTSFForcing");
            pp.add("output_diagnostics", true);
        }
        {
            amrex::ParmParse pp("TerrainSolidTempForcing");
            pp.add("soil_temperature", m_soil);
            pp.add("forcing_time_factor", m_ctheta);
        }
        {
            amrex::ParmParse pp("ABL");
            pp.add("surface_roughness_z0", 1.0e-3_rt);
            pp.add("surface_temp_flux", m_q0);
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
        initialize_mesh();
        sim().pde_manager().register_icns();
        sim().pde_manager().register_transport_pde("Temperature");
        sim().init_physics();
        for (auto& pp : sim().physics()) {
            pp->initialize_fields(0, sim().repo().mesh().Geom(0));
        }
    }

    const td::TerrainDrag& terrain()
    {
        return sim().physics_manager().get<td::TerrainDrag>();
    }

    //! vel_fn and theta_fn in the valid cells (New), ghosts by fillpatch
    void set_fields()
    {
        auto& vel = sim().repo().get_field("velocity");
        auto& temp = sim().repo().get_field("temperature");
        const auto& varrs = vel(0).arrays();
        const auto& tarrs = temp(0).arrays();
        amrex::ParallelFor(
            vel(0), [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
                const amrex::Real x = i + 0.5_rt;
                const amrex::Real y = j + 0.5_rt;
                const amrex::Real z = k + 0.5_rt;
                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                    varrs[nbx](i, j, k, n) = vel_fn(n, x, y, z);
                }
                tarrs[nbx](i, j, k) = theta_fn(x, y, z);
            });
        amrex::Gpu::streamSynchronize();
        vel.fillpatch(0.0_rt);
        temp.fillpatch(0.0_rt);
        vel.copy_state(kynema_sgf::FieldState::Old, kynema_sgf::FieldState::New);
        temp.copy_state(
            kynema_sgf::FieldState::Old, kynema_sgf::FieldState::New);
    }

    amrex::MultiFab make_src(const int ncomp, const amrex::Real val = 0.0_rt)
    {
        const auto& vel = sim().repo().get_field("velocity")(0);
        amrex::MultiFab src(vel.boxArray(), vel.DistributionMap(), ncomp, 0);
        src.setVal(val);
        return src;
    }

    //! y-sums of component 0 of mf over the k band of the last evaluation
    amrex::Vector<amrex::Real>
    ysums(const amrex::MultiFab& mf, const td::TSSLevelData& data)
    {
        const auto& dom = sim().repo().mesh().Geom(0).Domain();
        amrex::MultiFab one(mf.boxArray(), mf.DistributionMap(), 1, 0);
        amrex::MultiFab::Copy(one, mf, 0, 0, 1, 0);
        return kynema_sgf::y_line_sums(
            one, dom, data.k_range.lo, data.k_range.hi);
    }

    static amrex::Real max_abs_diff(
        const amrex::MultiFab& a, const amrex::MultiFab& b, const int ncomp)
    {
        amrex::MultiFab d(a.boxArray(), a.DistributionMap(), ncomp, 0);
        amrex::MultiFab::Copy(d, a, 0, 0, ncomp, 0);
        amrex::MultiFab::Subtract(d, b, 0, 0, ncomp, 0);
        amrex::Real m = 0.0_rt;
        for (int n = 0; n < ncomp; ++n) {
            m = amrex::max(m, d.norm0(n));
        }
        return m;
    }

    amrex::Real m_z1{0.75_rt};
    amrex::Real m_q0{0.05_rt};
    amrex::Real m_soil{300.0_rt};
    amrex::Real m_ctheta{1.0_rt};
    bool m_periodic_x{true};
    bool m_list_temperature{true};
};

// U3: flat terrain, P at the cell centre (z~_1 = dz / 2): S dz equals
// -calc_theta of the wall model filled from the same first-row means, in
// magnitude and sign; no other cell is touched
TEST_F(TerrainTSFTest, flat_matches_wall_bc)
{
    m_z1 = 0.5_rt;
    setup_terrain("terrain_tsf_flat.amrwind", amrex::Vector<amrex::Real>(nx, 5.0_rt));
    set_fields();
    auto src = make_src(1);
    kynema_sgf::pde::temperature::TerrainTSFForcing tsf(sim());
    tsf(0, kynema_sgf::FieldState::New, src);

    constexpr int kf = 5;
    const auto& opt = tsf.options();
    std::vector<kynema_sgf::ShearStressNonlinear> refs;
    for (int i = 0; i < nx; ++i) {
        amrex::Vector<amrex::Real> u(ny);
        amrex::Vector<amrex::Real> v(ny);
        amrex::Vector<amrex::Real> th(ny);
        for (int j = 0; j < ny; ++j) {
            u[j] = vel_fn(0, i + 0.5_rt, j + 0.5_rt, kf + 0.5_rt);
            v[j] = vel_fn(1, i + 0.5_rt, j + 0.5_rt, kf + 0.5_rt);
            th[j] = theta_fn(i + 0.5_rt, j + 0.5_rt, kf + 0.5_rt);
        }
        const auto g = means_of(u, v, th, 0.5_rt);
        refs.emplace_back(
            wall_function_modata(g, opt.drag, opt.thermal, 0.0_rt));
    }
    amrex::AsyncArray<kynema_sgf::ShearStressNonlinear> refs_d(
        refs.data(), refs.size());
    const auto* rp = refs_d.data();
    const auto& sarrs = src.const_arrays();
    amrex::Long nbad = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Long>{},
        src, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) -> amrex::Long {
            const amrex::Real s = sarrs[nbx](i, j, k);
            if (k != kf) {
                return static_cast<amrex::Long>(s != 0.0_rt);
            }
            const amrex::Real x = i + 0.5_rt;
            const amrex::Real y = j + 0.5_rt;
            const amrex::Real z = kf + 0.5_rt;
            const amrex::Real u = vel_fn(0, x, y, z);
            const amrex::Real v = vel_fn(1, x, y, z);
            const amrex::Real q = std::sqrt((u * u) + (v * v));
            // dz = 1, n_H = 1
            const amrex::Real expected = -rp[i].calc_theta(q, theta_fn(x, y, z));
            return static_cast<amrex::Long>(
                (expected == 0.0_rt) ||
                (std::abs(s - expected) > 1.0e-9_rt * std::abs(expected)));
        });
    amrex::ParallelDescriptor::ReduceLongSum(nbad);
    EXPECT_EQ(nbad, 0);
    // Q0 > 0 heats the air
    EXPECT_GT(src.sum(0), 0.0_rt);
}

// U4: heat-flux mode, the y-mean of F_tot is Q0 for every resolved group
TEST_F(TerrainTSFTest, spanwise_mean)
{
    setup_terrain("terrain_tsf_ridge_u4.amrwind", ridge_heights());
    set_fields();
    auto src = make_src(1);
    kynema_sgf::pde::temperature::TerrainTSFForcing tsf(sim());
    tsf(0, kynema_sgf::FieldState::New, src);

    const auto& data = tsf.level_data(0);
    const auto sums = ysums(
        sim().repo().get_field(td::tsf_fields::flux)(0), data);
    const int nk = data.k_range.nk();
    int nok = 0;
    for (const auto& g : data.groups) {
        EXPECT_EQ(g.heat.q0, m_q0);
        if (g.heat.flag != td::TSSHeatResult::ok) {
            continue;
        }
        ++nok;
        const std::size_t idx =
            (static_cast<std::size_t>(g.i) * nk) + (g.k - data.k_range.lo);
        EXPECT_NEAR(sums[idx] / ny, m_q0, 1.0e-9_rt * m_q0)
            << "i = " << g.i << ", k = " << g.k;
    }
    EXPECT_GT(nok, 0);
}

// U5: the span mean of S^theta has the sign of Q0 in every resolved group
TEST_F(TerrainTSFTest, sign_heating)
{
    m_q0 = 0.05_rt;
    setup_terrain("terrain_tsf_ridge_u5h.amrwind", ridge_heights());
    set_fields();
    auto src = make_src(1);
    kynema_sgf::pde::temperature::TerrainTSFForcing tsf(sim());
    tsf(0, kynema_sgf::FieldState::New, src);
    const auto& data = tsf.level_data(0);
    const auto sums = ysums(src, data);
    const int nk = data.k_range.nk();
    int nok = 0;
    for (const auto& g : data.groups) {
        if (g.heat.flag != td::TSSHeatResult::ok) {
            continue;
        }
        ++nok;
        const std::size_t idx =
            (static_cast<std::size_t>(g.i) * nk) + (g.k - data.k_range.lo);
        EXPECT_GT(sums[idx], 0.0_rt) << "i = " << g.i << ", k = " << g.k;
    }
    EXPECT_GT(nok, 0);
}

TEST_F(TerrainTSFTest, sign_cooling)
{
    m_q0 = -0.02_rt;
    setup_terrain("terrain_tsf_ridge_u5c.amrwind", ridge_heights());
    set_fields();
    auto src = make_src(1);
    kynema_sgf::pde::temperature::TerrainTSFForcing tsf(sim());
    tsf(0, kynema_sgf::FieldState::New, src);
    const auto& data = tsf.level_data(0);
    const auto sums = ysums(src, data);
    const int nk = data.k_range.nk();
    int nok = 0;
    for (const auto& g : data.groups) {
        if (g.heat.flag != td::TSSHeatResult::ok) {
            continue;
        }
        ++nok;
        const std::size_t idx =
            (static_cast<std::size_t>(g.i) * nk) + (g.k - data.k_range.lo);
        EXPECT_LT(sums[idx], 0.0_rt) << "i = " << g.i << ", k = " << g.k;
    }
    EXPECT_GT(nok, 0);
}

// U7: on a uniform slope, sum(S V) per unit span = Q0 x staircase area per
// unit span (sum over resolved groups of n_H dx + n_V dz)
TEST_F(TerrainTSFTest, heat_budget_slope)
{
    constexpr amrex::Real sigma = 0.25_rt;
    m_periodic_x = false;
    amrex::Vector<amrex::Real> h(nx);
    for (int i = 0; i < nx; ++i) {
        h[i] = 2.2_rt + (sigma * (i + 0.5_rt));
    }
    setup_terrain("terrain_tsf_slope.amrwind", h);
    set_fields();
    auto src = make_src(1);
    kynema_sgf::pde::temperature::TerrainTSFForcing tsf(sim());
    tsf(0, kynema_sgf::FieldState::New, src);

    const auto& geom = sim().repo().mesh().Geom(0);
    const TSSGeometry tg{
        td::make_terrain_column_host(terrain(), geom, 0), m_z1};
    const auto& data = tsf.level_data(0);
    amrex::Real area = 0.0_rt;
    int nskip = 0;
    for (const auto& g : data.groups) {
        const TSSCell m = tg.cell(g.i, g.k);
        if (g.heat.flag != td::TSSHeatResult::ok) {
            ++nskip;
            continue;
        }
        area += (m.n_h * geom.CellSize(0)) +
                ((m.n_w + m.n_e) * geom.CellSize(2));
    }
    // Groups whose heat model is unresolved add no source and no area
    EXPECT_LT(nskip, static_cast<int>(data.groups.size()));
    const amrex::Real span = ny * geom.CellSize(1);
    const amrex::Real vol =
        geom.CellSize(0) * geom.CellSize(1) * geom.CellSize(2);
    const amrex::Real total = src.sum(0) * vol / span;
    EXPECT_NEAR(total, m_q0 * area, 1.0e-9_rt * m_q0 * area);
    const amrex::Real true_length =
        nx * geom.CellSize(0) * std::sqrt(1.0_rt + (sigma * sigma));
    amrex::Print() << "U7: sum(S V) / span = " << total
                   << ", Q0 x staircase area = " << m_q0 * area
                   << ", Q0 x true length = " << m_q0 * true_length << '\n';
}

// U6 (one evaluation): solid cells get -(theta - T_s) / (c_theta dt), every
// other cell is untouched
TEST_F(TerrainTSFTest, solid_forcing)
{
    m_soil = 299.5_rt;
    m_ctheta = 2.0_rt;
    setup_terrain("terrain_tsf_ridge_u6.amrwind", ridge_heights());
    set_fields();
    sim().time().delta_t() = 0.5_rt;
    auto src = make_src(1, 1.0_rt);
    kynema_sgf::pde::temperature::TerrainSolidTempForcing solid(sim());
    EXPECT_EQ(solid.soil_temperature(), m_soil);
    solid(0, kynema_sgf::FieldState::New, src);

    const auto& sarrs = src.const_arrays();
    const auto& barrs =
        sim().repo().get_int_field("terrain_blank")(0).const_arrays();
    const amrex::Real soil = m_soil;
    const amrex::Real rate = 1.0_rt / (m_ctheta * 0.5_rt);
    amrex::Long nbad = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Long>{},
        src, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) -> amrex::Long {
            const amrex::Real theta =
                theta_fn(i + 0.5_rt, j + 0.5_rt, k + 0.5_rt);
            const amrex::Real expected =
                (barrs[nbx](i, j, k) == 1)
                    ? 1.0_rt - (rate * (theta - soil))
                    : 1.0_rt;
            // Absolute tolerance: with T_s = 299.5 and rate = 1 the expected
            // value crosses zero, where a relative tolerance is meaningless
            return static_cast<amrex::Long>(
                std::abs(sarrs[nbx](i, j, k) - expected) > 1.0e-12_rt);
        });
    amrex::ParallelDescriptor::ReduceLongSum(nbad);
    EXPECT_EQ(nbad, 0);
}

// U1 / U2: TSS without TerrainTSFForcing listed is neutral (no theta read);
// listing it with Q0 = 0 gives a bit-identical momentum source
TEST_F(TerrainTSFTest, neutral_limit_momentum)
{
    m_q0 = 0.0_rt;
    m_list_temperature = false;
    setup_terrain("terrain_tsf_ridge_u2.amrwind", ridge_heights());
    set_fields();

    auto src_neutral = make_src(3);
    kynema_sgf::pde::icns::TerrainTSSForcing neutral(sim());
    EXPECT_FALSE(neutral.thermal_params().active);
    neutral(0, kynema_sgf::FieldState::New, src_neutral);
    EXPECT_FALSE(neutral.level_data(0).thermal);

    {
        amrex::ParmParse pp("Temperature");
        amrex::Vector<std::string> sources{
            "TerrainTSFForcing", "TerrainSolidTempForcing"};
        pp.addarr("source_terms", sources);
    }
    auto src_thermal = make_src(3);
    kynema_sgf::pde::icns::TerrainTSSForcing thermal(sim());
    EXPECT_TRUE(thermal.thermal_params().active);
    thermal(0, kynema_sgf::FieldState::New, src_thermal);
    EXPECT_TRUE(thermal.level_data(0).thermal);

    EXPECT_EQ(max_abs_diff(src_neutral, src_thermal, 3), 0.0_rt);
    const auto& gn = neutral.level_data(0).groups;
    const auto& gt = thermal.level_data(0).groups;
    ASSERT_EQ(gn.size(), gt.size());
    for (amrex::Long n = 0; n < gn.size(); ++n) {
        EXPECT_EQ(gn[n].drag.ustar, gt[n].drag.ustar);
        EXPECT_EQ(gn[n].drag.cd, gt[n].drag.cd);
        EXPECT_EQ(gt[n].heat.ctheta, 0.0_rt);
    }
}

// Q34: one computation per (step, state, level), shared by both classes and
// bit-identical to an uncached one
TEST_F(TerrainTSFTest, cache_reuse)
{
    setup_terrain("terrain_tsf_ridge_cache.amrwind", ridge_heights());
    set_fields();
    auto& layer = terrain().surface_layer();
    const long n0 = layer.num_cache_computes();

    kynema_sgf::pde::icns::TerrainTSSForcing tss(sim());
    kynema_sgf::pde::temperature::TerrainTSFForcing tsf(sim());
    auto src_u = make_src(3);
    tss(0, kynema_sgf::FieldState::New, src_u);
    EXPECT_EQ(layer.num_cache_computes(), n0 + 1);
    auto src_t = make_src(1);
    tsf(0, kynema_sgf::FieldState::New, src_t);
    EXPECT_EQ(layer.num_cache_computes(), n0 + 1);

    // Recomputed after invalidation (TSF first this time): same source
    layer.invalidate();
    auto src_t2 = make_src(1);
    tsf(0, kynema_sgf::FieldState::New, src_t2);
    EXPECT_EQ(layer.num_cache_computes(), n0 + 2);
    EXPECT_EQ(max_abs_diff(src_t, src_t2, 1), 0.0_rt);
    auto src_u2 = make_src(3);
    tss(0, kynema_sgf::FieldState::New, src_u2);
    EXPECT_EQ(layer.num_cache_computes(), n0 + 2);
    EXPECT_EQ(max_abs_diff(src_u, src_u2, 3), 0.0_rt);

    // A new step or another state recomputes
    tsf(0, kynema_sgf::FieldState::Old, src_t2);
    EXPECT_EQ(layer.num_cache_computes(), n0 + 3);
    sim().time().time_index() += 1;
    tsf(0, kynema_sgf::FieldState::Old, src_t2);
    EXPECT_EQ(layer.num_cache_computes(), n0 + 4);
    tss(0, kynema_sgf::FieldState::NPH, src_u2);
    EXPECT_EQ(layer.num_cache_computes(), n0 + 4);
}

} // namespace kynema_sgf_tests
