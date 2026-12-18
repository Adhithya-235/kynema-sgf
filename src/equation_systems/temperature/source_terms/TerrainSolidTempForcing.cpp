#include "src/equation_systems/temperature/source_terms/TerrainSolidTempForcing.H"
#include "src/core/FieldUtils.H"
#include "src/physics/TerrainColumn.H"
#include "src/transport_models/TransportModel.H"
#include "AMReX_Gpu.H"
#include "AMReX_ParmParse.H"

namespace kynema_sgf::pde::temperature {

TerrainSolidTempForcing::TerrainSolidTempForcing(const CFDSim& sim)
    : m_time(sim.time())
    , m_repo(sim.repo())
    , m_temperature(sim.repo().get_field("temperature"))
{
    const std::string where =
        "TerrainSolidTempForcing::TerrainSolidTempForcing: ";
    terraindrag::check_terrain_tsf_configuration(identifier());
    if (!m_repo.int_field_exists("terrain_blank")) {
        amrex::Abort(
            where + "(D6): terrain_blank missing; TerrainDrag must be listed "
                    "in incflo.physics");
    }

    amrex::ParmParse pp(identifier());
    if (pp.contains("soil_temperature")) {
        pp.get("soil_temperature", m_soil_temp);
    } else {
        if (m_repo.field_exists("reference_temperature")) {
            amrex::Abort(
                where + "(D6): the buoyancy reference temperature is a "
                        "non-uniform field; set "
                        "TerrainSolidTempForcing.soil_temperature");
        }
        m_soil_temp = sim.transport_model().reference_temperature();
    }
    pp.query("forcing_time_factor", m_time_factor);
    if (!(m_time_factor >= 1.0_rt)) {
        amrex::Abort(
            where + "(D6): TerrainSolidTempForcing.forcing_time_factor = " +
            std::to_string(m_time_factor) + " must be >= 1");
    }
}

TerrainSolidTempForcing::~TerrainSolidTempForcing() = default;

void TerrainSolidTempForcing::operator()(
    const int lev, const FieldState fstate, amrex::MultiFab& src_term) const
{
    const auto& theta_arrs =
        m_temperature.state(field_impl::dof_state(fstate))(lev).const_arrays();
    const auto& blank_arrs =
        m_repo.get_int_field("terrain_blank")(lev).const_arrays();
    const auto& src_arrs = src_term.arrays();
    const amrex::Real rate = 1.0_rt / (m_time_factor * m_time.delta_t());
    const amrex::Real soil = m_soil_temp;

    amrex::ParallelFor(
        src_term, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
            src_arrs[nbx](i, j, k, 0) -=
                rate * (theta_arrs[nbx](i, j, k) - soil) *
                blank_arrs[nbx](i, j, k);
        });
    amrex::Gpu::streamSynchronize();
}

} // namespace kynema_sgf::pde::temperature
