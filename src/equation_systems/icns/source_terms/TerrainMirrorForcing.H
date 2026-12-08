#ifndef TERRAINMIRRORFORCING_H
#define TERRAINMIRRORFORCING_H

#include "src/equation_systems/icns/MomentumSource.H"
#include "src/core/SimTime.H"
#include "src/CFDSim.H"
#include "src/physics/TerrainDrag.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf::pde::icns {

/** Solid-cell forcing toward mirrored velocity targets (CBS-IBM steps C1-C3)
 *
 *  \ingroup icns_src
 *
 *  In every solid cell (terrain_blank = 1) adds
 *  -(u_n - target_n) / (c_tau dt). The target is zero except in solid cells
 *  next to fluid (step-A8 flags): w is mirrored from the fluid cell above,
 *  and u from the fluid x-neighbour when exactly one x-neighbour is fluid.
 *  With use_mirror_targets = false the term is identical to the solid-cell
 *  term of DragForcing. Nothing is applied in fluid cells.
 *
 *  The step-A1 column check runs in TerrainDrag after every column build.
 *  With output_mirror_targets = true the targets of the last evaluation are
 *  stored in terrain_mirror_target (zero in fluid cells).
 */
class TerrainMirrorForcing
    : public MomentumSource::Register<TerrainMirrorForcing>
{
public:
    static std::string identifier() { return "TerrainMirrorForcing"; }

    explicit TerrainMirrorForcing(const CFDSim& sim);

    ~TerrainMirrorForcing() override;

    void operator()(
        int lev, FieldState fstate, amrex::MultiFab& src_term) const override;

private:
    const SimTime& m_time;
    const amrex::AmrCore& m_mesh;
    const Field& m_velocity;
    const terraindrag::TerrainDrag& m_terrain;
    const IntField& m_terrain_blank;
    //! Optional output of the applied targets (terrain_mirror_target)
    Field* m_target{nullptr};

    //! c_tau: forcing time scale in units of dt
    amrex::Real m_forcing_time_factor{1.0_rt};
    bool m_use_mirror_targets{true};
};

} // namespace kynema_sgf::pde::icns

#endif /* TERRAINMIRRORFORCING_H */
