#include "src/utilities/YLineSums.H"
#include "src/utilities/DirectionSelector.H"
#include "AMReX_GpuAsyncArray.H"
#include "AMReX_ParallelDescriptor.H"

using namespace amrex::literals;
namespace kynema_sgf {

amrex::Vector<amrex::Real> y_line_sums(
    const amrex::MultiFab& q,
    const amrex::Box& domain,
    const int k_lo,
    const int k_hi)
{
    BL_PROFILE("kynema-sgf::y_line_sums");
    const int ncomp = q.nComp();
    const int ilo = domain.smallEnd(0);
    const int nx = domain.length(0);
    const int nk = k_hi - k_lo + 1;
    if (nk <= 0) {
        return {};
    }
    const auto nsum = static_cast<amrex::Long>(nx) * nk * ncomp;
    amrex::Vector<amrex::Real> result(nsum, 0.0_rt);

    amrex::AsyncArray<amrex::Real> buf(result.data(), result.size());
    amrex::Real* sums = buf.data();

    amrex::IntVect slab_lo = domain.smallEnd();
    amrex::IntVect slab_hi = domain.bigEnd();
    slab_lo[2] = k_lo;
    slab_hi[2] = k_hi;
    const amrex::Box slab(slab_lo, slab_hi);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(q, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.tilebox() & slab;
        if (bx.isEmpty()) {
            continue;
        }
        const auto& arr = q.const_array(mfi);
        const amrex::Box pbx = perpendicular_box<YDir>(bx, bx.smallEnd());

        amrex::ParallelFor(
            amrex::Gpu::KernelInfo().setReduction(true), pbx,
            [=] AMREX_GPU_DEVICE(
                int i, int /*j*/, int k,
                amrex::Gpu::Handler const& handler) noexcept {
                const amrex::Box lbx =
                    parallel_box<YDir>(bx, amrex::IntVect{i, 0, k});
                const amrex::Long base =
                    ((static_cast<amrex::Long>(i - ilo) * nk) + (k - k_lo)) *
                    ncomp;
                for (int n = 0; n < ncomp; ++n) {
                    amrex::Real s = 0.0_rt;
                    for (int j = lbx.smallEnd(1); j <= lbx.bigEnd(1); ++j) {
                        s += arr(i, j, k, n);
                    }
                    amrex::Gpu::deviceReduceSum(&sums[base + n], s, handler);
                }
            });
    }

    buf.copyToHost(result.data(), result.size());
    amrex::ParallelDescriptor::ReduceRealSum(
        result.data(), static_cast<int>(result.size()));
    return result;
}

} // namespace kynema_sgf
