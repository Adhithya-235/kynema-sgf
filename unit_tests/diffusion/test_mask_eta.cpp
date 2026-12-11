#include <cmath>

#include "ks_test_utils/MeshTest.H"
#include "ks_test_utils/pp_utils.H"
#include "src/diffusion/diffusion.H"
#include "src/equation_systems/PDEBase.H"
#include "src/turbulence/TurbulenceModel.H"
#include "AMReX_ParReduce.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf_tests {

namespace {

constexpr int ncells = 8;
constexpr amrex::Real eta_val = 2.0_rt;

// Height in cells; h == 0 columns put fluid directly on the bottom wall
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int terrain_h(int i, int j)
{
    const int ii = ((i % ncells) + ncells) % ncells;
    const int jj = ((j % ncells) + ncells) % ncells;
    return (ii + jj) % 3;
}

// Ghost cells below the domain (k < 0) are always solid since h >= 0
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int is_solid(int i, int j, int k)
{
    return static_cast<int>(k < terrain_h(i, j));
}

} // namespace

class MaskEtaTest : public MeshTest
{
protected:
    void populate_parameters() override
    {
        pp_utils::default_time_inputs();
        {
            amrex::ParmParse pp("amr");
            amrex::Vector<int> ncell{{ncells, ncells, ncells}};
            pp.add("verbose", 0);
            pp.add("max_level", 0);
            pp.add("max_grid_size", 4);
            pp.addarr("n_cell", ncell);
        }
        {
            amrex::ParmParse pp("geometry");
            amrex::Vector<amrex::Real> problo{{0.0_rt, 0.0_rt, 0.0_rt}};
            amrex::Vector<amrex::Real> probhi{{8.0_rt, 8.0_rt, 8.0_rt}};
            amrex::Vector<int> periodic{{1, 1, 0}};
            pp.addarr("prob_lo", problo);
            pp.addarr("prob_hi", probhi);
            pp.addarr("is_periodic", periodic);
        }
        m_need_params = false;
    }
};

TEST_F(MaskEtaTest, interface_faces_zeroed)
{
    initialize_mesh();
    auto& repo = sim().repo();
    auto& eta = repo.declare_field("eta", 1, 1);
    auto& blank = repo.declare_int_field("terrain_blank", 1, 1);
    const auto& geom = mesh().Geom(0);

    eta(0).setVal(eta_val);

    const auto& blank_arrs = blank(0).arrays();
    amrex::ParallelFor(
        blank(0), blank(0).nGrowVect(),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
            blank_arrs[nbx](i, j, k) = is_solid(i, j, k);
        });
    amrex::Gpu::streamSynchronize();

    auto b = diffusion::average_velocity_eta_to_faces(geom, eta(0));
    diffusion::mask_eta_on_faces(geom, b, blank(0), 0.0_rt);

    const int klo = geom.Domain().smallEnd(2);
    const int khi = geom.Domain().bigEnd(2) + 1;

    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        const auto& b_arrs = b[idim].const_arrays();
        const amrex::IntVect iv = amrex::IntVect::TheDimensionVector(idim);

        auto r = amrex::ParReduce(
            amrex::TypeList<
                amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
                amrex::ReduceOpSum>{},
            amrex::TypeList<int, int, int, int>{}, b[idim], amrex::IntVect(0),
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k)
                -> amrex::GpuTuple<int, int, int, int> {
                const amrex::Real val = b_arrs[nbx](i, j, k);
                const bool straddles =
                    is_solid(i - iv[0], j - iv[1], k - iv[2]) !=
                    is_solid(i, j, k);
                const bool on_wall = (idim == 2) && (k == klo || k == khi);
                const bool expect_zero = straddles && !on_wall;
                return {
                    static_cast<int>(expect_zero),
                    static_cast<int>(expect_zero && val != 0.0_rt),
                    static_cast<int>(!expect_zero && val != eta_val),
                    static_cast<int>(straddles && on_wall)};
            });

        int n_zeroed = amrex::get<0>(r);
        int n_bad_zero = amrex::get<1>(r);
        int n_bad_keep = amrex::get<2>(r);
        int n_wall_straddle = amrex::get<3>(r);
        amrex::ParallelDescriptor::ReduceIntSum(n_zeroed);
        amrex::ParallelDescriptor::ReduceIntSum(n_bad_zero);
        amrex::ParallelDescriptor::ReduceIntSum(n_bad_keep);
        amrex::ParallelDescriptor::ReduceIntSum(n_wall_straddle);

        EXPECT_GT(n_zeroed, 0) << "direction " << idim;
        EXPECT_EQ(n_bad_zero, 0) << "direction " << idim;
        EXPECT_EQ(n_bad_keep, 0) << "direction " << idim;
        if (idim == 2) {
            EXPECT_GT(n_wall_straddle, 0);
        }
    }
}

namespace {

constexpr amrex::Real masked_val = 0.25_rt;

void fill_blank(kynema_sgf::IntField& blank)
{
    const auto& arrs = blank(0).arrays();
    amrex::ParallelFor(
        blank(0), blank(0).nGrowVect(),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
            arrs[nbx](i, j, k) = is_solid(i, j, k);
        });
    amrex::Gpu::streamSynchronize();
}

//! 1 in terrain, 0 in fluid: only faces straddling terrain carry flux
void fill_indicator(kynema_sgf::Field& fld)
{
    const auto& arrs = fld(0).arrays();
    amrex::ParallelFor(
        fld(0), fld(0).nGrowVect(),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
            arrs[nbx](i, j, k) = static_cast<amrex::Real>(is_solid(i, j, k));
        });
    amrex::Gpu::streamSynchronize();
}

//! Sum of |diff_term| over cells not touching the bottom wall
amrex::Real interior_abs_sum(const amrex::MultiFab& mf)
{
    const auto& arrs = mf.const_arrays();
    amrex::Real sum = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum>{},
        amrex::TypeList<amrex::Real>{}, mf, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) -> amrex::Real {
            return (k > 0) ? std::abs(arrs[nbx](i, j, k)) : 0.0_rt;
        });
    amrex::ParallelDescriptor::ReduceRealSum(sum);
    return sum;
}

} // namespace

class ScalarTerrainMaskTest : public MaskEtaTest
{
protected:
    void populate_parameters() override
    {
        MaskEtaTest::populate_parameters();
        {
            amrex::ParmParse pp("incflo");
            pp.add("use_godunov", 1);
        }
        for (const std::string side : {"zlo", "zhi"}) {
            amrex::ParmParse pp(side);
            pp.add("type", std::string("slip_wall"));
        }
        // Identical requests for both scalars; only temperature may honour
        // them
        for (const std::string name :
             {"temperature_diffusion", "tke_diffusion"}) {
            amrex::ParmParse pp(name);
            pp.add("mask_terrain_faces", true);
            pp.add("masked_face_viscosity", masked_val);
            pp.add("output_face_viscosity", true);
        }
    }

    //! Register ICNS, temperature and TKE, then compute both diffusion terms
    //! with uniform mueff and the terrain indicator as the transported field
    void setup_and_diffuse()
    {
        initialize_mesh();
        auto& repo = sim().repo();
        auto& pde_mgr = sim().pde_manager();
        pde_mgr.register_icns();
        sim().create_turbulence_model();
        sim().turbulence_model().post_init_actions();
        auto& t_eqn = pde_mgr.register_transport_pde("Temperature");
        auto& k_eqn = pde_mgr.register_transport_pde("TKE");

        fill_blank(repo.declare_int_field("terrain_blank", 1, 1));

        auto& density = repo.get_field("density");
        density.setVal(1.0_rt);
        density.state(kynema_sgf::FieldState::Old).setVal(1.0_rt);
        density.state(kynema_sgf::FieldState::NPH).setVal(1.0_rt);

        for (auto* eqn : {&t_eqn, &k_eqn}) {
            eqn->initialize();
            // After initialize(): TKE's post-solve op overwrites terrain cells
            fill_indicator(eqn->fields().field);
            eqn->fields().mueff.setVal(eta_val);
            eqn->compute_diffusion_term(kynema_sgf::FieldState::Old);
        }
    }
};

TEST_F(ScalarTerrainMaskTest, temperature_faces_masked)
{
    setup_and_diffuse();
    auto& repo = sim().repo();
    const auto& geom = mesh().Geom(0);
    const int klo = geom.Domain().smallEnd(2);
    const int khi = geom.Domain().bigEnd(2) + 1;

    const amrex::Vector<std::string> names{
        "temperature_eta_xf", "temperature_eta_yf", "temperature_eta_zf"};
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        ASSERT_TRUE(repo.field_exists(names[idim]));
        const auto& b = repo.get_field(names[idim])(0);
        const auto& b_arrs = b.const_arrays();
        const amrex::IntVect iv = amrex::IntVect::TheDimensionVector(idim);

        auto r = amrex::ParReduce(
            amrex::TypeList<
                amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum>{},
            amrex::TypeList<int, int, int>{}, b, amrex::IntVect(0),
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k)
                -> amrex::GpuTuple<int, int, int> {
                const amrex::Real val = b_arrs[nbx](i, j, k);
                const bool straddles =
                    is_solid(i - iv[0], j - iv[1], k - iv[2]) !=
                    is_solid(i, j, k);
                const bool on_wall = (idim == 2) && (k == klo || k == khi);
                const bool expect_masked = straddles && !on_wall;
                return {
                    static_cast<int>(expect_masked),
                    static_cast<int>(expect_masked && val != masked_val),
                    static_cast<int>(!expect_masked && val != eta_val)};
            });

        int n_masked = amrex::get<0>(r);
        int n_bad_mask = amrex::get<1>(r);
        int n_bad_keep = amrex::get<2>(r);
        amrex::ParallelDescriptor::ReduceIntSum(n_masked);
        amrex::ParallelDescriptor::ReduceIntSum(n_bad_mask);
        amrex::ParallelDescriptor::ReduceIntSum(n_bad_keep);

        EXPECT_GT(n_masked, 0) << "direction " << idim;
        EXPECT_EQ(n_bad_mask, 0) << "direction " << idim;
        EXPECT_EQ(n_bad_keep, 0) << "direction " << idim;
    }

    // With masked_face_viscosity = 0 the indicator field would not diffuse
    // at all; with 0.25 its interior diffusion is 1/8 of the TKE value
    auto& pde_mgr = sim().pde_manager();
    const auto& t_diff = pde_mgr("Temperature-Godunov")
                             .fields()
                             .diff_term.state(kynema_sgf::FieldState::New)(0);
    const auto& k_diff = pde_mgr("TKE-Godunov")
                             .fields()
                             .diff_term.state(kynema_sgf::FieldState::New)(0);
    const amrex::Real t_sum = interior_abs_sum(t_diff);
    const amrex::Real k_sum = interior_abs_sum(k_diff);
    EXPECT_GT(k_sum, 0.0_rt);
    EXPECT_NEAR(t_sum, (masked_val / eta_val) * k_sum, 1.0e-10_rt * k_sum);
}

TEST_F(ScalarTerrainMaskTest, tke_not_masked)
{
    setup_and_diffuse();
    auto& repo = sim().repo();
    EXPECT_FALSE(repo.field_exists("tke_eta_xf"));
    EXPECT_FALSE(repo.field_exists("tke_eta_yf"));
    EXPECT_FALSE(repo.field_exists("tke_eta_zf"));
}

} // namespace kynema_sgf_tests
