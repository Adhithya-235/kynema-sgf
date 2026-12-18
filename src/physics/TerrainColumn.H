#ifndef TERRAINCOLUMN_H
#define TERRAINCOLUMN_H

#include <string>

#include "src/physics/TerrainDrag.H"
#include "AMReX_Geometry.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf::terraindrag {

/** Device view of the terrain column array of one level (step A1)
 *
 *  Implements the existence and solid/fluid rules of the CBS-IBM terrain
 *  model: a cell index exists if it lies inside the level domain or across a
 *  periodic x boundary (z is never periodic), and an existing cell is solid if
 *  z_k <= h_i. Callers must check existence before calling is_solid.
 */
struct TerrainColumn
{
    const amrex::Real* h{nullptr};
    int nx{0};
    int ilo{0};
    int nz{0};
    int klo{0};
    amrex::Real zlo{0.0_rt};
    amrex::Real dz{0.0_rt};
    bool periodic_x{false};
    amrex::Real xlo{0.0_rt};
    amrex::Real dx{0.0_rt};

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int
    wrap_i(const int i) const
    {
        const int m = (i - ilo) % nx;
        return ilo + ((m < 0) ? (m + nx) : m);
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
    exists_x(const int i) const
    {
        return periodic_x || ((i >= ilo) && (i < ilo + nx));
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
    exists_k(const int k) const
    {
        return (k >= klo) && (k < klo + nz);
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
    height(const int i) const
    {
        return h[wrap_i(i) - ilo];
    }

    //! Same expression as the terrain_blank test in TerrainDrag
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
    is_solid(const int i, const int k) const
    {
        const amrex::Real z = zlo + ((k + 0.5_rt) * dz);
        return z <= height(i);
    }

    //! Step-A8 flag bits of a solid cell (0 for fluid cells)
    static constexpr int mirror_up = 1;
    static constexpr int mirror_west = 2;
    static constexpr int mirror_east = 4;

    /** Step-A8 mirror flags of cell (i, k): m_up + 2 m_W + 4 m_E
     *
     *  m_up: the cell above exists and is fluid; m_W/m_E: the x-neighbour
     *  exists and is fluid. Zero if (i, k) itself is fluid.
     */
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int
    mirror_flags(const int i, const int k) const
    {
        if (!is_solid(i, k)) {
            return 0;
        }
        int flags = 0;
        if (exists_k(k + 1) && !is_solid(i, k + 1)) {
            flags |= mirror_up;
        }
        if (exists_x(i - 1) && !is_solid(i - 1, k)) {
            flags |= mirror_west;
        }
        if (exists_x(i + 1) && !is_solid(i + 1, k)) {
            flags |= mirror_east;
        }
        return flags;
    }
};

//! Build the view for level lev (the column array must outlive the view)
TerrainColumn make_terrain_column(
    const TerrainDrag& terrain, const amrex::Geometry& geom, int lev);

//! Same view on the host copy of the column array, for host-side loops
TerrainColumn make_terrain_column_host(
    const TerrainDrag& terrain, const amrex::Geometry& geom, int lev);

//! Valid cells of one level failing the step-A1 consistency checks
struct TerrainColumnMismatch
{
    //! Cells with |terrain_height - h_i| > 1e-12 max(1, |h_i|) (S1)
    amrex::Long height{0};
    //! Cells with terrain_blank != (z_k <= h_i)
    amrex::Long blank{0};

    [[nodiscard]] amrex::Long total() const { return height + blank; }
};

//! Count the step-A1 mismatches on level lev, summed over all ranks
TerrainColumnMismatch count_terrain_column_mismatches(
    const FieldRepo& repo, const TerrainDrag& terrain, int lev);

//! Abort, naming the caller and step A1, if level lev fails the A1 checks
void check_terrain_column(
    const FieldRepo& repo,
    const TerrainDrag& terrain,
    int lev,
    const std::string& caller);

//! Same as above, with TerrainDrag taken from the physics manager
void check_terrain_column(
    const CFDSim& sim, int lev, const std::string& caller);

//! Fill the int field flags (1 component) on level lev with mirror_flags
void fill_mirror_flags(
    const TerrainDrag& terrain,
    const amrex::Geometry& geom,
    int lev,
    IntField& flags);

//! True if name is listed in ICNS.source_terms
bool icns_source_term_requested(const std::string& name);

//! S7 source-term configuration rules (TerrainMirrorForcing may be listed
//! alone, Q29)
enum class TerrainIBMConfig {
    ok,
    //! DragForcing listed with TerrainMirrorForcing or TerrainTSSForcing
    drag_with_terrain_ibm,
    //! TerrainTSSForcing listed without TerrainMirrorForcing
    tss_without_mirror
};

//! First S7 rule violated by the source-term list (drag rule checked first)
TerrainIBMConfig
terrain_ibm_configuration(const amrex::Vector<std::string>& source_terms);

//! Abort, naming the caller and S7, if ICNS.source_terms violates S7
void check_terrain_ibm_configuration(const std::string& caller);

//! True if name is listed in Temperature.source_terms
bool temperature_source_term_requested(const std::string& name);

//! S8 temperature source-term configuration rules (Phase 9, D7)
enum class TerrainTSFConfig {
    ok,
    //! TerrainTSFForcing listed without TerrainSolidTempForcing
    tsf_without_solid,
    //! TerrainSolidTempForcing listed without TerrainTSFForcing
    solid_without_tsf,
    //! DragTempForcing listed with TerrainTSFForcing/TerrainSolidTempForcing
    drag_temp_with_tsf,
    //! TerrainTSFForcing listed without TerrainTSSForcing in ICNS
    tsf_without_tss,
    //! TerrainTSFForcing listed without TerrainMirrorForcing in ICNS
    tsf_without_mirror,
    //! temperature_diffusion.mask_terrain_faces is not true (Q38)
    tsf_without_temp_mask,
    //! ABL.surface_temp_timetable selects the surface condition (Q36)
    tsf_with_timetable
};

/** First S8 rule violated (checked in the order of TerrainTSFConfig)
 *
 *  temp_mask: temperature_diffusion.mask_terrain_faces; timetable: the
 *  surface condition is ABL.surface_temp_timetable (no surface_temp_flux).
 *  Ok if neither temperature class is listed.
 */
TerrainTSFConfig terrain_tsf_configuration(
    const amrex::Vector<std::string>& icns_source_terms,
    const amrex::Vector<std::string>& temperature_source_terms,
    bool temp_mask,
    bool timetable);

//! Abort, naming the caller and S8, if the inputs violate S8
void check_terrain_tsf_configuration(const std::string& caller);

} // namespace kynema_sgf::terraindrag

#endif /* TERRAINCOLUMN_H */
