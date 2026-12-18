#ifndef TERRAINSOLIDTEMPFORCING_H
#define TERRAINSOLIDTEMPFORCING_H

#include <string>

#include "src/equation_systems/temperature/TemperatureSource.H"
#include "src/core/SimTime.H"
#include "src/CFDSim.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf::pde::temperature {

/** Holds every solid (terrain) cell at the soil temperature (CBS-IBM D6)
 *
 *  \ingroup temp_src
 *
 *  src -= (theta - T_s) / (c_theta dt) * terrain_blank. T_s =
 *  TerrainSolidTempForcing.soil_temperature (default: the transport
 *  reference temperature; required if a reference_temperature field exists,
 *  Q40), c_theta = TerrainSolidTempForcing.forcing_time_factor (>= 1,
 *  default 1). Must be listed with TerrainTSFForcing (S8).
 */
class TerrainSolidTempForcing
    : public TemperatureSource::Register<TerrainSolidTempForcing>
{
public:
    static std::string identifier() { return "TerrainSolidTempForcing"; }

    explicit TerrainSolidTempForcing(const CFDSim& sim);

    ~TerrainSolidTempForcing() override;

    void operator()(
        int lev, FieldState fstate, amrex::MultiFab& src_term) const override;

    [[nodiscard]] amrex::Real soil_temperature() const { return m_soil_temp; }

    [[nodiscard]] amrex::Real forcing_time_factor() const
    {
        return m_time_factor;
    }

private:
    const SimTime& m_time;
    const FieldRepo& m_repo;
    const Field& m_temperature;

    //! T_s
    amrex::Real m_soil_temp{300.0_rt};
    //! c_theta
    amrex::Real m_time_factor{1.0_rt};
};

} // namespace kynema_sgf::pde::temperature

#endif /* TERRAINSOLIDTEMPFORCING_H */
