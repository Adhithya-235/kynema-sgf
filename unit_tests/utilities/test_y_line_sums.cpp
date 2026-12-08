#include <cmath>

#include "ks_test_utils/MeshTest.H"
#include "src/utilities/YLineSums.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf_tests {

namespace {
constexpr int nx = 16;
constexpr int ny = 8;
constexpr int nz = 12;
constexpr int ncomp = 3;

AMREX_GPU_HOST_DEVICE amrex::Real f_ik(int n, int i, int k)
{
    return (n + 1) * (1.5_rt + (0.25_rt * i) - (0.1_rt * k) + (0.01_rt * i * k));
}

AMREX_GPU_HOST_DEVICE amrex::Real g_j(int n, int j)
{
    return (0.7_rt * j * j) - (n * j);
}
} // namespace

class YLineSumsTest : public MeshTest
{
protected:
    void populate_parameters() override
    {
        MeshTest::populate_parameters();
        amrex::ParmParse pp("amr");
        amrex::Vector<int> ncell{{nx, ny, nz}};
        pp.addarr("n_cell", ncell);
        // Several boxes in x, y and z, so every line is split across boxes
        pp.add("max_grid_size", 4);
        pp.add("blocking_factor", 4);
    }
};

// T16: sums of Q_n = f_n(i, k) + g_n(j) are exact and identical on all ranks
TEST_F(YLineSumsTest, exact_sums_identical_on_all_ranks)
{
    populate_parameters();
    initialize_mesh();
    const auto& geom = mesh().Geom(0);
    const auto& domain = geom.Domain();
    EXPECT_GT(mesh().boxArray(0).size(), 8);

    amrex::MultiFab q(mesh().boxArray(0), mesh().DistributionMap(0), ncomp, 0);
    const auto& arrs = q.arrays();
    amrex::ParallelFor(q, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
        for (int n = 0; n < ncomp; ++n) {
            arrs[nbx](i, j, k, n) = f_ik(n, i, k) + g_j(n, j);
        }
    });
    amrex::Gpu::streamSynchronize();

    constexpr int k_lo = 3;
    constexpr int k_hi = 8;
    constexpr int nk = k_hi - k_lo + 1;
    const auto sums = kynema_sgf::y_line_sums(q, domain, k_lo, k_hi);
    ASSERT_EQ(static_cast<int>(sums.size()), nx * nk * ncomp);

    for (int i = 0; i < nx; ++i) {
        for (int kk = 0; kk < nk; ++kk) {
            for (int n = 0; n < ncomp; ++n) {
                amrex::Real expected = ny * f_ik(n, i, k_lo + kk);
                for (int j = 0; j < ny; ++j) {
                    expected += g_j(n, j);
                }
                const amrex::Real actual = sums[(((i * nk) + kk) * ncomp) + n];
                EXPECT_NEAR(
                    actual, expected,
                    1.0e-12_rt * amrex::max<amrex::Real>(1.0_rt, std::abs(expected)));
            }
        }
    }

    // Every rank holds the same values
    auto smax = sums;
    auto smin = sums;
    amrex::ParallelDescriptor::ReduceRealMax(
        smax.data(), static_cast<int>(smax.size()));
    amrex::ParallelDescriptor::ReduceRealMin(
        smin.data(), static_cast<int>(smin.size()));
    for (int n = 0; n < static_cast<int>(sums.size()); ++n) {
        EXPECT_EQ(smax[n], smin[n]);
    }

    // An empty height range gives no sums
    EXPECT_TRUE(kynema_sgf::y_line_sums(q, domain, 5, 4).empty());
}

} // namespace kynema_sgf_tests
