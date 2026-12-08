#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <numbers>

#include "ks_test_utils/MeshTest.H"
#include "ks_test_utils/iter_tools.H"
#include "ks_test_utils/test_utils.H"
#include "src/physics/TerrainDrag.H"
#include "src/physics/TerrainColumn.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace {
using HeightFunc = std::function<amrex::Real(amrex::Real, amrex::Real)>;

//! Terrain file on x in [-4, 36] (spacing 0.25) and y in {-1, 9}, which covers
//! the TerrainColumnTest domain and its ghost cells
void write_terrain_file(const std::string& fname, const HeightFunc& height)
{
    if (amrex::ParallelDescriptor::IOProcessor()) {
        constexpr int nx = 161;
        const amrex::Vector<amrex::Real> ys{{-1.0_rt, 9.0_rt}};
        amrex::Vector<amrex::Real> xs(nx);
        for (int n = 0; n < nx; ++n) {
            xs[n] = -4.0_rt + (0.25_rt * n);
        }
        std::ofstream os(fname);
        os << std::setprecision(17);
        os << xs.size() << "\n" << ys.size() << "\n";
        for (const auto x : xs) {
            os << x << "\n";
        }
        for (const auto y : ys) {
            os << y << "\n";
        }
        for (const auto x : xs) {
            for (const auto y : ys) {
                os << height(x, y) << "\n";
            }
        }
    }
    amrex::ParallelDescriptor::Barrier();
}

//! Flip terrain_blank in valid cell (i0, j0, k0) of level 0
void flip_blank(kynema_sgf::IntField& blank, int i0, int j0, int k0)
{
    const auto& arrs = blank(0).arrays();
    amrex::ParallelFor(
        blank(0), [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
            if ((i == i0) && (j == j0) && (k == k0)) {
                arrs[nbx](i, j, k) = 1 - arrs[nbx](i, j, k);
            }
        });
    amrex::Gpu::streamSynchronize();
}

void write_terrain(const std::string& fname)
{
    std::ofstream os(fname);
    // Write terrain height
    os << "6\n";
    os << "2\n";
    os << "0.0\n";
    os << "448.0\n";
    os << "449.0\n";
    os << "576.0\n";
    os << "577.0\n";
    os << "1024.0\n";
    os << "0.0\n";
    os << "1024.0\n";
    os << "0.0\n";
    os << "0.0\n";
    os << "0.0\n";
    os << "0.0\n";
    os << "100.0\n";
    os << "100.0\n";
    os << "100.0\n";
    os << "100.0\n";
    os << "0.0\n";
    os << "0.0\n";
    os << "0.0\n";
    os << "0.0\n";
}

} // namespace

namespace kynema_sgf_tests {

// Testing the terrain drag reading to ensure that terrain is properly setup
class TerrainTest : public MeshTest
{
protected:
    void populate_parameters() override
    {
        MeshTest::populate_parameters();
        // Make computational domain like ABL mesh
        {
            amrex::ParmParse pp("amr");
            amrex::Vector<int> ncell{{32, 32, 16}};
            pp.addarr("n_cell", ncell);
            pp.add("blocking_factor", 2);
        }

        {
            amrex::ParmParse pp("geometry");
            amrex::Vector<amrex::Real> probhi{{1024.0_rt, 1024.0_rt, 512.0_rt}};
            pp.addarr("prob_hi", probhi);
        }
    }
    std::string m_terrain_fname = "terrain.amrwind";
};

TEST_F(TerrainTest, terrain)
{
    constexpr amrex::Real tol = 0;
    // Write target wind file
    write_terrain(m_terrain_fname);
    populate_parameters();
    initialize_mesh();
    auto& pde_mgr = sim().pde_manager();
    pde_mgr.register_icns();
    sim().init_physics();
    amrex::ParmParse pp("incflo");
    amrex::Vector<std::string> physics{"terrainDrag"};
    pp.addarr("physics", physics);
    kynema_sgf::terraindrag::TerrainDrag terrain_drag(sim());
    const int nlevels = sim().repo().num_active_levels();
    for (int lev = 0; lev < nlevels; ++lev) {
        const auto& geom = sim().repo().mesh().Geom(lev);
        terrain_drag.initialize_fields(lev, geom);
    }
    const auto& terrain_blank = sim().repo().get_int_field("terrain_blank");
    // Outside Point
    const int value_out = utils::field_probe(terrain_blank, 0, 5, 5, 1);
    EXPECT_EQ(value_out, tol);
    // Inside Point
    const int value_in = utils::field_probe(terrain_blank, 0, 15, 10, 1);
    EXPECT_EQ(value_in, 1 + tol);
}

// Terrain column array h_i (step A1) on a unit-spacing mesh split into
// several boxes, so each rank must hold columns it does not own
class TerrainColumnTest : public MeshTest
{
protected:
    void populate_parameters() override
    {
        MeshTest::populate_parameters();
        {
            amrex::ParmParse pp("amr");
            amrex::Vector<int> ncell{{m_nx, m_ny, m_nz}};
            pp.addarr("n_cell", ncell);
            pp.add("max_grid_size", 8);
            pp.add("blocking_factor", 8);
        }
        {
            amrex::ParmParse pp("geometry");
            amrex::Vector<amrex::Real> probhi{
                {static_cast<amrex::Real>(m_nx),
                 static_cast<amrex::Real>(m_ny),
                 static_cast<amrex::Real>(m_nz)}};
            pp.addarr("prob_hi", probhi);
        }
    }

    std::unique_ptr<kynema_sgf::terraindrag::TerrainDrag>
    setup_terrain(const std::string& fname, const HeightFunc& height)
    {
        write_terrain_file(fname, height);
        {
            amrex::ParmParse pp("TerrainDrag");
            pp.add("terrain_file", fname);
        }
        populate_parameters();
        initialize_mesh();
        sim().pde_manager().register_icns();
        sim().init_physics();
        auto terrain =
            std::make_unique<kynema_sgf::terraindrag::TerrainDrag>(sim());
        for (int lev = 0; lev < sim().repo().num_active_levels(); ++lev) {
            terrain->initialize_fields(lev, sim().repo().mesh().Geom(lev));
        }
        return terrain;
    }

    //! Cell-centre x of column i (prob_lo = 0, dx = 1)
    static amrex::Real xc(const int i) { return i + 0.5_rt; }

    kynema_sgf::terraindrag::TerrainColumnMismatch
    mismatches(const kynema_sgf::terraindrag::TerrainDrag& terrain)
    {
        return kynema_sgf::terraindrag::count_terrain_column_mismatches(
            sim().repo(), terrain, 0);
    }

    const int m_nx{32};
    const int m_ny{8};
    const int m_nz{16};
};

TEST_F(TerrainColumnTest, column_height_flat)
{
    constexpr amrex::Real h0 = 5.3_rt;
    auto terrain = setup_terrain(
        "terrain_column_flat.amrwind",
        [](amrex::Real /*x*/, amrex::Real /*y*/) { return h0; });
    EXPECT_GT(sim().repo().mesh().boxArray(0).size(), 1);

    const auto& h = terrain->terrain_column_height_host(0);
    ASSERT_EQ(static_cast<int>(h.size()), m_nx);
    EXPECT_EQ(
        static_cast<int>(terrain->terrain_column_height(0).size()), m_nx);
    for (int i = 0; i < m_nx; ++i) {
        EXPECT_NEAR(h[i], h0, 1.0e-12_rt);
    }

    const auto mismatch = mismatches(*terrain);
    EXPECT_EQ(mismatch.height, 0);
    EXPECT_EQ(mismatch.blank, 0);
}

TEST_F(TerrainColumnTest, column_height_slope)
{
    constexpr amrex::Real h0 = 2.2_rt;
    constexpr amrex::Real sigma = 0.25_rt;
    auto terrain = setup_terrain(
        "terrain_column_slope.amrwind",
        [](amrex::Real x, amrex::Real /*y*/) { return h0 + (sigma * x); });

    const auto& h = terrain->terrain_column_height_host(0);
    ASSERT_EQ(static_cast<int>(h.size()), m_nx);
    for (int i = 0; i < m_nx; ++i) {
        EXPECT_NEAR(h[i], h0 + (sigma * xc(i)), 1.0e-12_rt);
    }

    EXPECT_EQ(mismatches(*terrain).total(), 0);
}

TEST_F(TerrainColumnTest, column_height_ridge)
{
    // cos^2 ridge of height 4 and half-width 8 centred at x = 16
    const auto ridge = [](amrex::Real x, amrex::Real /*y*/) {
        const amrex::Real s = (x - 16.0_rt) / 8.0_rt;
        if (std::abs(s) >= 1.0_rt) {
            return 2.0_rt;
        }
        const amrex::Real c =
            std::cos(0.5_rt * std::numbers::pi_v<amrex::Real> * s);
        return 2.0_rt + (4.0_rt * c * c);
    };
    auto terrain = setup_terrain("terrain_column_ridge.amrwind", ridge);

    // Linear interpolation of the 0.25-spaced file: error <= h'' dx^2 / 8
    constexpr amrex::Real interp_tol = 5.0e-3_rt;
    const auto& h = terrain->terrain_column_height_host(0);
    ASSERT_EQ(static_cast<int>(h.size()), m_nx);
    for (int i = 0; i < m_nx; ++i) {
        EXPECT_NEAR(h[i], ridge(xc(i), 0.0_rt), interp_tol);
    }

    EXPECT_EQ(mismatches(*terrain).total(), 0);
}

TEST_F(TerrainColumnTest, column_check_detects_y_variation)
{
    // h depends on y, violating S1: every cell outside the first y-row of the
    // domain has terrain_height != h_i
    auto terrain = setup_terrain(
        "terrain_column_yvar.amrwind", [](amrex::Real /*x*/, amrex::Real y) {
            return 5.0_rt + (0.5_rt * y);
        });

    const auto mismatch = mismatches(*terrain);
    const amrex::Long n_off_row =
        static_cast<amrex::Long>(m_nx) * (m_ny - 1) * m_nz;
    EXPECT_EQ(mismatch.height, n_off_row);
    EXPECT_GT(mismatch.blank, 0);
}

TEST_F(TerrainColumnTest, column_check_detects_blank_flip)
{
    constexpr amrex::Real h0 = 5.3_rt;
    auto terrain = setup_terrain(
        "terrain_column_flip.amrwind",
        [](amrex::Real /*x*/, amrex::Real /*y*/) { return h0; });

    flip_blank(sim().repo().get_int_field("terrain_blank"), 3, 2, 5);
    const auto mismatch = mismatches(*terrain);
    EXPECT_EQ(mismatch.height, 0);
    EXPECT_EQ(mismatch.blank, 1);
}

TEST(TerrainColumnHelpers, wrap_exists_solid)
{
    const amrex::Vector<amrex::Real> h{{0.5_rt, 1.5_rt, 2.0_rt, 0.0_rt}};
    kynema_sgf::terraindrag::TerrainColumn col;
    col.h = h.data();
    col.nx = 4;
    col.ilo = 0;
    col.nz = 4;
    col.klo = 0;
    col.zlo = 0.0_rt;
    col.dz = 1.0_rt;

    col.periodic_x = true;
    EXPECT_EQ(col.wrap_i(-1), 3);
    EXPECT_EQ(col.wrap_i(-5), 3);
    EXPECT_EQ(col.wrap_i(4), 0);
    EXPECT_EQ(col.wrap_i(2), 2);
    EXPECT_TRUE(col.exists_x(-1));
    EXPECT_TRUE(col.exists_x(4));
    EXPECT_EQ(col.height(-1), 0.0_rt);
    EXPECT_EQ(col.height(5), 1.5_rt);

    col.periodic_x = false;
    EXPECT_FALSE(col.exists_x(-1));
    EXPECT_FALSE(col.exists_x(4));
    EXPECT_TRUE(col.exists_x(0));
    EXPECT_TRUE(col.exists_x(3));

    EXPECT_FALSE(col.exists_k(-1));
    EXPECT_TRUE(col.exists_k(0));
    EXPECT_TRUE(col.exists_k(3));
    EXPECT_FALSE(col.exists_k(4));

    // Tie z_k = h_i is solid, as in terrain_blank
    EXPECT_TRUE(col.is_solid(0, 0));
    EXPECT_FALSE(col.is_solid(0, 1));
    EXPECT_TRUE(col.is_solid(1, 0));
    EXPECT_TRUE(col.is_solid(1, 1));
    EXPECT_FALSE(col.is_solid(1, 2));
    EXPECT_TRUE(col.is_solid(2, 1));
    EXPECT_FALSE(col.is_solid(2, 2));
    EXPECT_FALSE(col.is_solid(3, 0));
}

} // namespace kynema_sgf_tests
