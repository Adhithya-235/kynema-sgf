#include <cmath>
#include <fstream>
#include <iomanip>
#include <numbers>

#include "ks_test_utils/MeshTest.H"
#include "src/equation_systems/icns/source_terms/DragForcing.H"
#include "src/equation_systems/icns/source_terms/TerrainMirrorForcing.H"
#include "src/physics/TerrainColumn.H"
#include "src/physics/TerrainDrag.H"
#include "src/utilities/TerrainLeakage.H"
#include "AMReX_ParReduce.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf_tests {

namespace {
using kynema_sgf::terraindrag::TerrainColumn;

constexpr int nx = 32;
constexpr int ny = 8;
constexpr int nz = 16;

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

//! Expected step-A8 flags, written independently of TerrainColumn
int expected_flags(const amrex::Vector<amrex::Real>& h, int i, int k)
{
    const auto solid = [&h](int ii, int kk) {
        return (kk + 0.5_rt) <= h[(ii + nx) % nx];
    };
    if (!solid(i, k)) {
        return 0;
    }
    int flags = 0;
    if ((k + 1 < nz) && !solid(i, k + 1)) {
        flags |= TerrainColumn::mirror_up;
    }
    if (!solid(i - 1, k)) {
        flags |= TerrainColumn::mirror_west;
    }
    if (!solid(i + 1, k)) {
        flags |= TerrainColumn::mirror_east;
    }
    return flags;
}

//! Base terrain at 3.2 (solid k <= 2), a plateau at 6.2 (solid k <= 5) on
//! columns 8-15, and a one-column fin at 9.2 (solid k <= 8) on column 24
amrex::Vector<amrex::Real> step_and_fin()
{
    amrex::Vector<amrex::Real> h(nx, 3.2_rt);
    for (int i = 8; i < 16; ++i) {
        h[i] = 6.2_rt;
    }
    h[24] = 9.2_rt;
    return h;
}
} // namespace

class TerrainMirrorTest : public MeshTest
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
        }
        {
            amrex::ParmParse pp("geometry");
            amrex::Vector<amrex::Real> probhi{
                {static_cast<amrex::Real>(nx), static_cast<amrex::Real>(ny),
                 static_cast<amrex::Real>(nz)}};
            amrex::Vector<int> periodic{{1, 1, 0}};
            pp.addarr("prob_hi", probhi);
            pp.addarr("is_periodic", periodic);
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
            amrex::ParmParse pp("ICNS");
            amrex::Vector<std::string> sources{"TerrainMirrorForcing"};
            pp.addarr("source_terms", sources);
        }
        {
            amrex::ParmParse pp("velocity_diffusion");
            pp.add("mask_terrain_faces", true);
        }
        {
            amrex::ParmParse pp("TerrainMirrorForcing");
            pp.add("output_mirror_flags", true);
        }
    }

    //! Build mesh, ICNS fields and TerrainDrag (through the physics manager)
    //! on column heights h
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
        sim().init_physics();
        for (int lev = 0; lev < sim().repo().num_active_levels(); ++lev) {
            for (auto& pp : sim().physics()) {
                pp->initialize_fields(lev, sim().repo().mesh().Geom(lev));
            }
        }
    }

    //! Smooth, x-periodic velocity in valid and ghost cells
    void set_velocity()
    {
        auto& vel = sim().repo().get_field("velocity");
        const auto& arrs = vel(0).arrays();
        constexpr amrex::Real two_pi_l =
            2.0_rt * std::numbers::pi_v<amrex::Real> / nx;
        amrex::ParallelFor(
            vel(0), vel(0).nGrowVect(),
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
                const amrex::Real x = i + 0.5_rt;
                const amrex::Real y = j + 0.5_rt;
                const amrex::Real z = k + 0.5_rt;
                arrs[nbx](i, j, k, 0) =
                    1.0_rt + std::sin(two_pi_l * x) + (0.1_rt * z) +
                    (0.05_rt * y);
                arrs[nbx](i, j, k, 1) =
                    2.0_rt + (0.3_rt * std::cos(two_pi_l * x)) + (0.02_rt * z);
                arrs[nbx](i, j, k, 2) =
                    (0.5_rt * std::sin((two_pi_l * x) + 0.3_rt)) +
                    (0.01_rt * z);
            });
        amrex::Gpu::streamSynchronize();
    }

    amrex::MultiFab make_src()
    {
        const auto& vel = sim().repo().get_field("velocity")(0);
        amrex::MultiFab src(vel.boxArray(), vel.DistributionMap(), 3, 0);
        src.setVal(0.0_rt);
        return src;
    }
};

TEST_F(TerrainMirrorTest, zero_targets_match_drag_forcing)
{
    // cos^2 ridge sampled at the cell centres
    amrex::Vector<amrex::Real> h(nx);
    for (int i = 0; i < nx; ++i) {
        const amrex::Real s = ((i + 0.5_rt) - 16.0_rt) / 8.0_rt;
        const amrex::Real c =
            std::cos(0.5_rt * std::numbers::pi_v<amrex::Real> * s);
        h[i] = 2.1_rt + ((std::abs(s) < 1.0_rt) ? (5.0_rt * c * c) : 0.0_rt);
    }
    {
        amrex::ParmParse pp("TerrainMirrorForcing");
        pp.add("use_mirror_targets", false);
    }
    setup_terrain("terrain_mirror_ridge.amrwind", h);
    set_velocity();
    sim().time().delta_t() = 0.1_rt;

    kynema_sgf::pde::icns::DragForcing drag(sim());
    kynema_sgf::pde::icns::TerrainMirrorForcing mirror(sim());
    auto src_drag = make_src();
    auto src_mirror = make_src();
    drag(0, kynema_sgf::FieldState::New, src_drag);
    mirror(0, kynema_sgf::FieldState::New, src_mirror);

    const auto& blank_arrs =
        sim().repo().get_int_field("terrain_blank")(0).const_arrays();
    const auto& d_arrs = src_drag.const_arrays();
    const auto& m_arrs = src_mirror.const_arrays();
    const auto counts = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
        amrex::TypeList<amrex::Long, amrex::Long>{}, src_drag,
        amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k)
            -> amrex::GpuTuple<amrex::Long, amrex::Long> {
            if (blank_arrs[nbx](i, j, k) != 1) {
                return {0, 0};
            }
            amrex::Long diff = 0;
            for (int n = 0; n < 3; ++n) {
                diff += static_cast<amrex::Long>(
                    d_arrs[nbx](i, j, k, n) != m_arrs[nbx](i, j, k, n));
            }
            return {1, diff};
        });
    amrex::Long n_solid = amrex::get<0>(counts);
    amrex::Long n_diff = amrex::get<1>(counts);
    amrex::ParallelDescriptor::ReduceLongSum(n_solid);
    amrex::ParallelDescriptor::ReduceLongSum(n_diff);
    EXPECT_GT(n_solid, 0);
    EXPECT_EQ(n_diff, 0);
}

TEST_F(TerrainMirrorTest, mirror_targets)
{
    const auto h = step_and_fin();
    setup_terrain("terrain_mirror_fin.amrwind", h);
    set_velocity();
    sim().time().delta_t() = 1.0_rt;

    // Expected flags on the host; each branch must occur
    amrex::Vector<int> flags_h(nx * nz);
    int n_up_only = 0;
    int n_west_only = 0;
    int n_east_only = 0;
    int n_fin = 0;
    int n_deep = 0;
    for (int i = 0; i < nx; ++i) {
        for (int k = 0; k < nz; ++k) {
            const int f = expected_flags(h, i, k);
            flags_h[(i * nz) + k] = f;
            const bool solid = (k + 0.5_rt) <= h[i];
            const int fx =
                f & (TerrainColumn::mirror_west | TerrainColumn::mirror_east);
            n_up_only += static_cast<int>(f == TerrainColumn::mirror_up);
            n_west_only += static_cast<int>(fx == TerrainColumn::mirror_west);
            n_east_only += static_cast<int>(fx == TerrainColumn::mirror_east);
            n_fin += static_cast<int>(
                fx == (TerrainColumn::mirror_west | TerrainColumn::mirror_east));
            n_deep += static_cast<int>(solid && (f == 0));
        }
    }
    EXPECT_GT(n_up_only, 0);
    EXPECT_GT(n_west_only, 0);
    EXPECT_GT(n_east_only, 0);
    EXPECT_GT(n_fin, 0);
    EXPECT_GT(n_deep, 0);
    amrex::Gpu::DeviceVector<int> flags_d(flags_h.size());
    amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, flags_h.begin(), flags_h.end(),
        flags_d.begin());
    const int* fptr = flags_d.data();

    kynema_sgf::pde::icns::TerrainMirrorForcing mirror(sim());
    auto src = make_src();
    mirror(0, kynema_sgf::FieldState::New, src);

    const auto& vel_arrs =
        sim().repo().get_field("velocity")(0).const_arrays();
    const auto& out_flag_arrs =
        sim().repo().get_int_field("terrain_mirror_flags")(0).const_arrays();
    const auto& blank_arrs =
        sim().repo().get_int_field("terrain_blank")(0).const_arrays();
    const auto& src_arrs = src.const_arrays();
    const auto counts = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
        amrex::TypeList<amrex::Long, amrex::Long>{}, src, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k)
            -> amrex::GpuTuple<amrex::Long, amrex::Long> {
            const auto& vel = vel_arrs[nbx];
            const int f = fptr[(i * nz) + k];
            const auto flag_diff =
                static_cast<amrex::Long>(out_flag_arrs[nbx](i, j, k) != f);

            // c_tau = 1, dt = 1: src = -(u - target) in solid cells
            const bool solid = blank_arrs[nbx](i, j, k) == 1;
            const bool up = (f & TerrainColumn::mirror_up) != 0;
            const bool west = (f & TerrainColumn::mirror_west) != 0;
            const bool east = (f & TerrainColumn::mirror_east) != 0;
            amrex::Real expected[3] = {0.0_rt, 0.0_rt, 0.0_rt};
            if (solid) {
                const amrex::Real u = vel(i, j, k, 0);
                expected[0] = (east && !west) ? -(u + vel(i + 1, j, k, 0))
                              : (west && !east) ? -(u + vel(i - 1, j, k, 0))
                                                : -u;
                expected[1] = -vel(i, j, k, 1);
                expected[2] = up ? -(vel(i, j, k, 2) + vel(i, j, k + 1, 2))
                                 : -vel(i, j, k, 2);
            }
            amrex::Long src_diff = 0;
            for (int n = 0; n < 3; ++n) {
                src_diff += static_cast<amrex::Long>(
                    src_arrs[nbx](i, j, k, n) != expected[n]);
            }
            return {flag_diff, src_diff};
        });
    amrex::Long n_flag_diff = amrex::get<0>(counts);
    amrex::Long n_src_diff = amrex::get<1>(counts);
    amrex::ParallelDescriptor::ReduceLongSum(n_flag_diff);
    amrex::ParallelDescriptor::ReduceLongSum(n_src_diff);
    EXPECT_EQ(n_flag_diff, 0);
    EXPECT_EQ(n_src_diff, 0);
}

TEST_F(TerrainMirrorTest, terrain_leakage_counts)
{
    // Flat base with a plateau on columns 8-15 (no fin)
    amrex::Vector<amrex::Real> h(nx, 3.2_rt);
    for (int i = 8; i < 16; ++i) {
        h[i] = 6.2_rt;
    }
    setup_terrain("terrain_leakage_step.amrwind", h);

    auto& vel = sim().repo().get_field("velocity");
    vel.setVal(amrex::Vector<amrex::Real>{{3.0_rt, 0.0_rt, 1.5_rt}}, 0);
    sim().repo().get_field("u_mac").setVal(2.0_rt);
    sim().repo().get_field("v_mac").setVal(0.0_rt);
    sim().repo().get_field("w_mac").setVal(-0.5_rt);

    kynema_sgf::terraindrag::TerrainLeakage leakage(sim(), 1);
    const auto s = leakage.compute(0, vel);

    // z-faces: top of every column; x-faces: k = 3, 4, 5 on both plateau
    // sides; unit face areas
    constexpr amrex::Real tol = 1.0e-12_rt;
    EXPECT_NEAR(s.n_z, nx * ny, tol);
    EXPECT_NEAR(std::sqrt(s.sum_wf2 / s.n_z), 0.5_rt, tol);
    EXPECT_NEAR(std::sqrt(s.sum_wc2 / s.n_z), 1.5_rt, tol);
    EXPECT_NEAR(s.n_x, 2 * 3 * ny, tol);
    EXPECT_NEAR(std::sqrt(s.sum_uf2 / s.n_x), 2.0_rt, tol);
    EXPECT_NEAR(std::sqrt(s.sum_uc2 / s.n_x), 3.0_rt, tol);
    // Outward: -w on z-faces (+0.5 each); +u where solid is east and -u where
    // solid is west, which cancel
    EXPECT_NEAR(s.net_flux, 0.5_rt * nx * ny, tol);
    EXPECT_NEAR(s.abs_flux, (0.5_rt * nx * ny) + (2.0_rt * 2 * 3 * ny), tol);
}

} // namespace kynema_sgf_tests
