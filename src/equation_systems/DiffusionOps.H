#ifndef DIFFUSIONOPS_H
#define DIFFUSIONOPS_H

#include "src/core/MLMGOptions.H"
#include "src/equation_systems/PDETraits.H"
#include "src/equation_systems/SchemeTraits.H"
#include "src/equation_systems/PDEOps.H"
#include "src/equation_systems/PDEHelpers.H"
#include "src/diffusion/diffusion.H"

#include "AMReX_MLABecLaplacian.H"
#include "AMReX_MLTensorOp.H"
#include "AMReX_MLMG.H"
#include "AMReX_AmrCore.H"
#include "AMReX_MultiFabUtil.H"
#include "AMReX_REAL.H"

#include <type_traits>

using namespace amrex::literals;

namespace kynema_sgf::pde {

/** Base class for all diffusion operators
 *  \ingroup pdeop
 *
 *  This class provides the common operations for an implicit solution of a
 *  convection-diffusion equation within Kynema-SGF.
 *
 *  \tparam LinOp The linear operator (see [AMREeX
 * docs](https://amrex-codes.github.io/amrex/docs_html/LinearSolvers.html))
 */
template <typename LinOp>
class DiffSolverIface
{
public:
    DiffSolverIface(
        PDEFields& fields,
        bool has_overset,
        bool mesh_mapping,
        const std::string& prefix = "diffusion",
        bool allow_terrain_mask = std::is_same_v<LinOp, amrex::MLTensorOp>);

    virtual ~DiffSolverIface() = default;

    /** Implicit solve and update of a linear system
     *
     *  \param dt timestep size
     */
    virtual void linsys_solve(amrex::Real dt);

    virtual void linsys_solve_impl();

    virtual void set_acoeffs(LinOp& linop, FieldState fstate);

    template <typename L>
    void set_bcoeffs(
        L& linop,
        std::enable_if_t<std::is_same_v<L, amrex::MLTensorOp>>* /*unused*/
        = nullptr)
    {
        const auto& repo = m_pdefields.repo;
        const int nlevels = repo.num_active_levels();
        const auto& viscosity = m_pdefields.mueff;
        const auto& geom = repo.mesh().Geom();
        const bool do_mask =
            m_mask_terrain_faces && repo.int_field_exists("terrain_blank");

        for (int lev = 0; lev < nlevels; ++lev) {
            auto b = diffusion::average_velocity_eta_to_faces(
                geom[lev], viscosity(lev));
            if (m_mesh_mapping) {
                diffusion::viscosity_to_uniform_space(b, repo, lev);
            }
            if (do_mask) {
                diffusion::mask_eta_on_faces(
                    geom[lev], b, repo.get_int_field("terrain_blank")(lev),
                    m_masked_face_eta);
            }
            // >>> VISC-MASK DIAGNOSTICS (begin): store the face viscosity
            // exactly as handed to the operator (after masking)
            if (!m_face_eta.empty()) {
                for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                    amrex::MultiFab::Copy(
                        (*m_face_eta[idim])(lev), b[idim], 0, 0, 1, 0);
                }
            }
            // <<< VISC-MASK DIAGNOSTICS (end)
            linop.setShearViscosity(lev, amrex::GetArrOfConstPtrs(b));
        }
    }

    template <typename L>
    void set_bcoeffs(
        L& linop,
        std::enable_if_t<std::is_same_v<L, amrex::MLABecLaplacian>>* /*unused*/
        = nullptr)
    {
        const auto& repo = m_pdefields.repo;
        const int nlevels = repo.num_active_levels();
        const auto& viscosity = m_pdefields.mueff;
        const auto& geom = repo.mesh().Geom();
        // m_mask_terrain_faces is only true for PDEs that allow masking
        const bool do_mask =
            m_mask_terrain_faces && repo.int_field_exists("terrain_blank");

        for (int lev = 0; lev < nlevels; ++lev) {
            auto b = diffusion::average_velocity_eta_to_faces(
                geom[lev], viscosity(lev));
            if (m_mesh_mapping) {
                diffusion::viscosity_to_uniform_space(b, repo, lev);
            }
            if (do_mask) {
                diffusion::mask_eta_on_faces(
                    geom[lev], b, repo.get_int_field("terrain_blank")(lev),
                    m_masked_face_eta);
            }
            // >>> VISC-MASK DIAGNOSTICS (begin)
            if (!m_face_eta.empty()) {
                for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                    amrex::MultiFab::Copy(
                        (*m_face_eta[idim])(lev), b[idim], 0, 0, 1, 0);
                }
            }
            // <<< VISC-MASK DIAGNOSTICS (end)
            linop.setBCoeffs(lev, amrex::GetArrOfConstPtrs(b));
        }
    }

protected:
    //! Sets up the linear operator (e.g., setup BCs, etc.)
    virtual void setup_operator(
        LinOp& linop, amrex::Real alpha, amrex::Real beta, FieldState fstate);

    virtual void setup_solver(amrex::MLMG& mlmg);

    PDEFields& m_pdefields;
    Field& m_density;

    MLMGOptions m_options;

    bool m_mesh_mapping{false};

    bool m_mask_terrain_faces{false};
    amrex::Real m_masked_face_eta{0.0_rt};

    // >>> VISC-MASK DIAGNOSTICS (begin)
    //! Face-centred viscosity passed to MLTensorOp (<field>_eta_{x,y,z}f)
    amrex::Vector<Field*> m_face_eta;
    //! Face-centred viscous stress from MLTensorOp (<field>_stress_{x,y,z}f)
    amrex::Vector<Field*> m_face_stress;
    // <<< VISC-MASK DIAGNOSTICS (end)

    std::unique_ptr<LinOp> m_solver;
    std::unique_ptr<LinOp> m_applier;
};

/** Diffusion operator for scalar transport equations
 *  \ingroup pdeop
 */
template <typename PDE, typename Scheme>
struct DiffusionOp<
    PDE,
    Scheme,
    std::enable_if_t<std::is_base_of_v<ScalarTransport, PDE>>>
    : public DiffSolverIface<typename PDE::MLDiffOp>
{
    static_assert(
        PDE::ndim == 1, "DiffusionOp invoked for non-scalar PDE type");
    static_assert(
        std::is_same_v<typename PDE::MLDiffOp, amrex::MLABecLaplacian>,
        "Invalid linear operator for scalar diffusion operator");

    DiffusionOp(
        PDEFields& fields, const bool has_overset, const bool mesh_mapping)
        : DiffSolverIface<typename PDE::MLDiffOp>(
              fields,
              has_overset,
              mesh_mapping,
              "diffusion",
              PDE::allow_terrain_face_mask)
    {
        this->m_solver->setDomainBC(
            diffusion::get_diffuse_scalar_bc(
                this->m_pdefields.field, amrex::Orientation::low),
            diffusion::get_diffuse_scalar_bc(
                this->m_pdefields.field, amrex::Orientation::high));
        this->m_applier->setDomainBC(
            diffusion::get_diffuse_scalar_bc(
                this->m_pdefields.field, amrex::Orientation::low),
            diffusion::get_diffuse_scalar_bc(
                this->m_pdefields.field, amrex::Orientation::high));
    }

    //! Computes the diffusion term that goes in the RHS
    void compute_diff_term(const FieldState fstate)
    {
        this->setup_operator(*this->m_applier, 0.0_rt, -1.0_rt, fstate);

        auto tau_state =
            std::is_same_v<Scheme, fvm::Godunov> ? FieldState::New : fstate;

        amrex::MLMG mlmg(*this->m_applier);
        mlmg.apply(
            this->m_pdefields.diff_term.state(tau_state).vec_ptrs(),
            this->m_pdefields.field.vec_ptrs());

        const auto& repo = this->m_pdefields.repo;
        const int nlevels = repo.num_active_levels();
        auto& divtau = this->m_pdefields.diff_term.state(tau_state);
        const auto& density =
            this->m_pdefields.repo.get_field("density").state(FieldState::NPH);
        if (!PDE::multiply_rho) {
            for (int lev = 0; lev < nlevels; ++lev) {
                const auto& divtau_arrs = divtau(lev).arrays();
                const auto& rho_arrs = density(lev).const_arrays();

                amrex::ParallelFor(
                    divtau(lev), divtau.num_grow(), divtau.num_comp(),
                    [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) {
                        const amrex::Real rhoinv =
                            1.0_rt / rho_arrs[nbx](i, j, k);
                        divtau_arrs[nbx](i, j, k, n) *= rhoinv;
                    });
            }
            amrex::Gpu::streamSynchronize();
        }
    }
};

} // namespace kynema_sgf::pde

#endif /* DIFFUSIONOPS_H */
