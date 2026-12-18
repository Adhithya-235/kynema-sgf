#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <utility>
#include "src/physics/TerrainTSSGeometry.H"
#include "src/CFDSim.H"
#include "src/utilities/IOManager.H"
#include "AMReX_ParmParse.H"

namespace kynema_sgf::terraindrag {

amrex::Real read_tss_sampling_distance()
{
    amrex::ParmParse pp("TerrainTSSForcing");
    if (!pp.contains("sampling_distance")) {
        amrex::Abort(
            "TerrainTSSForcing (section 5): TerrainTSSForcing.sampling_distance "
            "(z~_1) is required");
    }
    amrex::Real z1 = 0.0_rt;
    pp.get("sampling_distance", z1);
    if (!(z1 > 0.0_rt)) {
        amrex::Abort(
            "TerrainTSSForcing (section 5): TerrainTSSForcing.sampling_distance "
            "= " +
            std::to_string(z1) + " must be > 0");
    }
    return z1;
}

int tss_halo_width(const amrex::Real z1, const amrex::Geometry& geom)
{
    const amrex::Real dmin =
        amrex::min<amrex::Real>(geom.CellSize(0), geom.CellSize(2));
    return static_cast<int>(std::ceil(z1 / dmin)) + 2;
}

TSSKRange tss_k_range(
    const TerrainDrag& terrain, const amrex::Geometry& geom, const int lev)
{
    const auto& h = terrain.terrain_column_height_host(lev);
    const auto [hmin_it, hmax_it] = std::minmax_element(h.begin(), h.end());
    const auto& domain = geom.Domain();
    const amrex::Real zlo = geom.ProbLo(2);
    const amrex::Real dz = geom.CellSize(2);
    TSSKRange r;
    r.lo = std::max(
        domain.smallEnd(2),
        static_cast<int>(std::floor((*hmin_it - zlo) / dz)) - 1);
    r.hi = std::min(
        domain.bigEnd(2), static_cast<int>(std::ceil((*hmax_it - zlo) / dz)) + 1);
    return r;
}

namespace {
//! True if every stencil cell B2 reads for terrain-fluid cell (i, j, k) lies
//! in the valid region ba (x wrapped if periodic). Cells that tss_sample
//! leaves out (missing or solid) are not read; with z1m = 0 only (i, j, k).
bool stencil_in_valid(
    const TSSGeometry& tg,
    const TSSCell& m,
    const amrex::BoxArray& ba,
    const amrex::Box& rows)
{
    if (m.z1m == 0.0_rt) {
        return true;
    }
    const auto& col = tg.col;
    for (int di = 0; di < 2; ++di) {
        for (int dk = 0; dk < 2; ++dk) {
            const int ii = m.i0 + di;
            const int kk = m.k0 + dk;
            if (!col.exists_x(ii) || !col.exists_k(kk) ||
                col.is_solid(ii, kk)) {
                continue;
            }
            const int iw = col.periodic_x ? col.wrap_i(ii) : ii;
            const amrex::Box cells(
                amrex::IntVect(iw, rows.smallEnd(1), kk),
                amrex::IntVect(iw, rows.bigEnd(1), kk));
            if (!ba.contains(cells)) {
                return false;
            }
        }
    }
    return true;
}
} // namespace

TSSGeometryStats tss_geometry_stats(
    const TerrainDrag& terrain,
    const amrex::Geometry& geom,
    const int lev,
    const amrex::Real z1,
    const amrex::BoxArray* ba)
{
    const TSSGeometry tg{make_terrain_column_host(terrain, geom, lev), z1};
    TSSGeometryStats st;
    st.halo_width = tss_halo_width(z1, geom);
    st.k_range = tss_k_range(terrain, geom, lev);

    const auto& domain = geom.Domain();
    for (int i = domain.smallEnd(0); i <= domain.bigEnd(0); ++i) {
        for (int k = domain.smallEnd(2); k <= domain.bigEnd(2); ++k) {
            const TSSCell m = tg.cell(i, k);
            if (!m.terrain_fluid()) {
                continue;
            }
            ++st.n_terrain_fluid;
            if (m.delta <= 0.0_rt) {
                ++st.n_bad_delta;
            }
            if ((k < st.k_range.lo) || (k > st.k_range.hi)) {
                ++st.n_outside_k;
            }
            st.max_reach = std::max(
                {st.max_reach, std::abs(m.i0 - i), std::abs(m.i0 + 1 - i),
                 std::abs(m.k0 - k), std::abs(m.k0 + 1 - k)});
        }
    }

    // M21: on a refined level, stencils near the edge of the valid region
    // read ghost cells that fillpatch interpolates from the coarser level
    if ((ba != nullptr) && (lev > 0)) {
        for (int b = 0; b < static_cast<int>(ba->size()); ++b) {
            const amrex::Box bx = (*ba)[b];
            const int klo = std::max(bx.smallEnd(2), st.k_range.lo);
            const int khi = std::min(bx.bigEnd(2), st.k_range.hi);
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                for (int k = klo; k <= khi; ++k) {
                    const TSSCell m = tg.cell(i, k);
                    if (!m.terrain_fluid()) {
                        continue;
                    }
                    // All j of the box at once; per j only if that fails
                    if (stencil_in_valid(tg, m, *ba, bx)) {
                        continue;
                    }
                    for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                        const amrex::Box row(
                            amrex::IntVect(i, j, k), amrex::IntVect(i, j, k));
                        if (!stencil_in_valid(tg, m, *ba, row)) {
                            ++st.n_coarse_fine;
                        }
                    }
                }
            }
        }
    }
    return st;
}

void check_tss_geometry(
    const TerrainDrag& terrain,
    const amrex::Geometry& geom,
    const int lev,
    const amrex::Real z1,
    const amrex::BoxArray& ba)
{
    const auto st = tss_geometry_stats(terrain, geom, lev, z1, &ba);
    const auto prefix = [lev](const std::string& step) {
        return "TerrainTSSForcing (step " + step + "): level " +
               std::to_string(lev) + ": ";
    };
    if (st.n_bad_delta > 0) {
        amrex::Abort(
            prefix("A4") + std::to_string(st.n_bad_delta) +
            " terrain-fluid cells with delta_M <= 0");
    }
    if (st.max_reach > st.halo_width) {
        amrex::Abort(
            prefix("A7") + "a stencil cell is " +
            std::to_string(st.max_reach) + " cells away, beyond n_g = " +
            std::to_string(st.halo_width));
    }
    if (st.n_outside_k > 0) {
        amrex::Abort(
            prefix("B5a") + std::to_string(st.n_outside_k) +
            " terrain-fluid cells outside k = " + std::to_string(st.k_range.lo) +
            ".." + std::to_string(st.k_range.hi));
    }
    amrex::Print() << "TerrainTSSForcing: level " << lev << ": z1 = " << z1
                   << ", n_g = " << st.halo_width
                   << ", max stencil reach = " << st.max_reach
                   << ", k = " << st.k_range.lo << ".." << st.k_range.hi << ", "
                   << st.n_terrain_fluid << " terrain-fluid cells per y-row, "
                   << st.n_coarse_fine
                   << " terrain-fluid cells with stencils reaching "
                      "coarse-interpolated ghost cells"
                   << '\n';
}

void declare_tss_fields(CFDSim& sim)
{
    auto& repo = sim.repo();
    auto& io = sim.io_manager();
    auto& faces = repo.declare_int_field(tss_fields::faces, 1, 0, 1);
    faces.setVal(0);
    io.register_output_int_var(tss_fields::faces);

    const std::pair<const char*, int> real_fields[] = {
        {tss_fields::slope, 1},     {tss_fields::delta, 1},
        {tss_fields::z1, 1},        {tss_fields::zeff, 1},
        {tss_fields::ref_point, 3}, {tss_fields::velocity, 3},
        {tss_fields::weight, 1},    {tss_fields::cd, 1},
        {tss_fields::ustar, 1},     {tss_fields::stress, 3},
        {tss_fields::source, 3}};
    for (const auto& [name, ncomp] : real_fields) {
        auto& fld = repo.declare_field(name, ncomp, 0, 1);
        fld.setVal(0.0_rt);
        io.register_output_var(name);
    }
}

void declare_tsf_fields(CFDSim& sim)
{
    auto& repo = sim.repo();
    auto& io = sim.io_manager();
    for (const char* name :
         {tsf_fields::theta, tsf_fields::flux, tsf_fields::source}) {
        auto& fld = repo.declare_field(name, 1, 0, 1);
        fld.setVal(0.0_rt);
        io.register_output_var(name);
    }
}

void zero_tsf_fields(const FieldRepo& repo, const int lev)
{
    for (const char* name :
         {tsf_fields::theta, tsf_fields::flux, tsf_fields::source}) {
        repo.get_field(name)(lev).setVal(0.0_rt);
    }
}

void fill_tss_geometry(
    const TerrainDrag& terrain,
    const amrex::Geometry& geom,
    const int lev,
    const amrex::Real z1,
    const FieldRepo& repo)
{
    const TSSGeometry tg{make_terrain_column(terrain, geom, lev), z1};
    auto& faces_mf = repo.get_int_field(tss_fields::faces)(lev);
    const auto& faces = faces_mf.arrays();
    const auto& slope = repo.get_field(tss_fields::slope)(lev).arrays();
    const auto& delta = repo.get_field(tss_fields::delta)(lev).arrays();
    const auto& z1m = repo.get_field(tss_fields::z1)(lev).arrays();
    const auto& zeff = repo.get_field(tss_fields::zeff)(lev).arrays();
    const auto& refp = repo.get_field(tss_fields::ref_point)(lev).arrays();
    const amrex::Real ylo = geom.ProbLo(1);
    const amrex::Real dy = geom.CellSize(1);

    amrex::ParallelFor(
        faces_mf, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
            amrex::Real xi = 0.0_rt;
            amrex::Real c = 1.0_rt;
            amrex::Real s = 0.0_rt;
            tg.slope(i, xi, c, s);
            slope[nbx](i, j, k) = std::atan(xi);

            const TSSCell m = tg.cell(i, k);
            faces[nbx](i, j, k) = m.n_h + (2 * m.n_w) + (4 * m.n_e);
            const bool tf = m.terrain_fluid();
            delta[nbx](i, j, k) = m.delta;
            z1m[nbx](i, j, k) = m.z1m;
            zeff[nbx](i, j, k) = m.zeff;
            refp[nbx](i, j, k, 0) = m.px;
            refp[nbx](i, j, k, 1) = tf ? (ylo + ((j + 0.5_rt) * dy)) : 0.0_rt;
            refp[nbx](i, j, k, 2) = m.pz;
        });
    amrex::Gpu::streamSynchronize();

    // Filled by TerrainTSSForcing in each evaluation; zero until the first
    for (const char* name :
         {tss_fields::velocity, tss_fields::weight, tss_fields::cd,
          tss_fields::ustar, tss_fields::stress, tss_fields::source}) {
        repo.get_field(name)(lev).setVal(0.0_rt);
    }
}

} // namespace kynema_sgf::terraindrag
