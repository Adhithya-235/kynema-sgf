#include <algorithm>
#include <cmath>
#include <string>

#include "src/physics/TerrainColumn.H"
#include "src/CFDSim.H"
#include "AMReX_ParmParse.H"
#include "AMReX_ParReduce.H"
#include "AMReX_ParallelDescriptor.H"

namespace kynema_sgf::terraindrag {

TerrainColumn make_terrain_column(
    const TerrainDrag& terrain, const amrex::Geometry& geom, const int lev)
{
    const auto& domain = geom.Domain();
    TerrainColumn col;
    col.h = terrain.terrain_column_height(lev).data();
    col.nx = domain.length(0);
    col.ilo = domain.smallEnd(0);
    col.nz = domain.length(2);
    col.klo = domain.smallEnd(2);
    col.zlo = geom.ProbLo(2);
    col.dz = geom.CellSize(2);
    col.periodic_x = geom.isPeriodic(0);
    col.xlo = geom.ProbLo(0);
    col.dx = geom.CellSize(0);
    return col;
}

TerrainColumn make_terrain_column_host(
    const TerrainDrag& terrain, const amrex::Geometry& geom, const int lev)
{
    auto col = make_terrain_column(terrain, geom, lev);
    col.h = terrain.terrain_column_height_host(lev).data();
    return col;
}

TerrainColumnMismatch count_terrain_column_mismatches(
    const FieldRepo& repo, const TerrainDrag& terrain, const int lev)
{
    const auto& geom = repo.mesh().Geom(lev);
    const auto col = make_terrain_column(terrain, geom, lev);

    const auto& height_mf = repo.get_field("terrain_height")(lev);
    const auto& height_arrs = height_mf.const_arrays();
    const auto& blank_arrs =
        repo.get_int_field("terrain_blank")(lev).const_arrays();

    const amrex::GpuTuple<amrex::Long, amrex::Long> counts = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
        amrex::TypeList<amrex::Long, amrex::Long>{}, height_mf,
        amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k)
            -> amrex::GpuTuple<amrex::Long, amrex::Long> {
            const amrex::Real hi = col.height(i);
            const amrex::Real tol =
                1.0e-12_rt * amrex::max<amrex::Real>(1.0_rt, std::abs(hi));
            const bool height_fail =
                std::abs(height_arrs[nbx](i, j, k) - hi) > tol;
            const int solid = col.is_solid(i, k) ? 1 : 0;
            const bool blank_fail = blank_arrs[nbx](i, j, k) != solid;
            return {
                static_cast<amrex::Long>(height_fail),
                static_cast<amrex::Long>(blank_fail)};
        });

    TerrainColumnMismatch result;
    result.height = amrex::get<0>(counts);
    result.blank = amrex::get<1>(counts);
    amrex::ParallelDescriptor::ReduceLongSum(result.height);
    amrex::ParallelDescriptor::ReduceLongSum(result.blank);
    return result;
}

void check_terrain_column(
    const CFDSim& sim, const int lev, const std::string& caller)
{
    if (!sim.physics_manager().contains(TerrainDrag::identifier())) {
        amrex::Abort(
            caller + " (step A1): TerrainDrag physics is required for the "
                     "terrain column array");
    }
    check_terrain_column(
        sim.repo(), sim.physics_manager().get<TerrainDrag>(), lev, caller);
}

void fill_mirror_flags(
    const TerrainDrag& terrain,
    const amrex::Geometry& geom,
    const int lev,
    IntField& flags)
{
    const auto col = make_terrain_column(terrain, geom, lev);
    const auto& arrs = flags(lev).arrays();
    amrex::ParallelFor(
        flags(lev), [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
            arrs[nbx](i, j, k) = col.mirror_flags(i, k);
        });
    amrex::Gpu::streamSynchronize();
}

bool icns_source_term_requested(const std::string& name)
{
    amrex::ParmParse pp("ICNS");
    amrex::Vector<std::string> names;
    pp.queryarr("source_terms", names);
    return std::find(names.begin(), names.end(), name) != names.end();
}

TerrainIBMConfig
terrain_ibm_configuration(const amrex::Vector<std::string>& source_terms)
{
    const auto listed = [&source_terms](const std::string& name) {
        return std::find(source_terms.begin(), source_terms.end(), name) !=
               source_terms.end();
    };
    const bool mirror = listed("TerrainMirrorForcing");
    const bool tss = listed("TerrainTSSForcing");
    if (listed("DragForcing") && (mirror || tss)) {
        return TerrainIBMConfig::drag_with_terrain_ibm;
    }
    if (tss && !mirror) {
        return TerrainIBMConfig::tss_without_mirror;
    }
    return TerrainIBMConfig::ok;
}

void check_terrain_ibm_configuration(const std::string& caller)
{
    amrex::ParmParse pp("ICNS");
    amrex::Vector<std::string> names;
    pp.queryarr("source_terms", names);
    switch (terrain_ibm_configuration(names)) {
    case TerrainIBMConfig::drag_with_terrain_ibm:
        amrex::Abort(
            caller +
            " (S7): DragForcing must not be listed in ICNS.source_terms "
            "together with TerrainMirrorForcing or TerrainTSSForcing "
            "(TerrainMirrorForcing replaces it)");
        break;
    case TerrainIBMConfig::tss_without_mirror:
        amrex::Abort(
            caller +
            " (S7): TerrainTSSForcing requires TerrainMirrorForcing in "
            "ICNS.source_terms");
        break;
    case TerrainIBMConfig::ok:
        break;
    }
}

bool temperature_source_term_requested(const std::string& name)
{
    amrex::ParmParse pp("Temperature");
    amrex::Vector<std::string> names;
    pp.queryarr("source_terms", names);
    return std::find(names.begin(), names.end(), name) != names.end();
}

TerrainTSFConfig terrain_tsf_configuration(
    const amrex::Vector<std::string>& icns_source_terms,
    const amrex::Vector<std::string>& temperature_source_terms,
    const bool temp_mask,
    const bool timetable)
{
    const auto listed = [](const amrex::Vector<std::string>& names,
                           const std::string& name) {
        return std::find(names.begin(), names.end(), name) != names.end();
    };
    const bool tsf = listed(temperature_source_terms, "TerrainTSFForcing");
    const bool solid =
        listed(temperature_source_terms, "TerrainSolidTempForcing");
    if (!tsf && !solid) {
        return TerrainTSFConfig::ok;
    }
    if (!solid) {
        return TerrainTSFConfig::tsf_without_solid;
    }
    if (!tsf) {
        return TerrainTSFConfig::solid_without_tsf;
    }
    if (listed(temperature_source_terms, "DragTempForcing")) {
        return TerrainTSFConfig::drag_temp_with_tsf;
    }
    if (!listed(icns_source_terms, "TerrainTSSForcing")) {
        return TerrainTSFConfig::tsf_without_tss;
    }
    if (!listed(icns_source_terms, "TerrainMirrorForcing")) {
        return TerrainTSFConfig::tsf_without_mirror;
    }
    if (!temp_mask) {
        return TerrainTSFConfig::tsf_without_temp_mask;
    }
    if (timetable) {
        return TerrainTSFConfig::tsf_with_timetable;
    }
    return TerrainTSFConfig::ok;
}

void check_terrain_tsf_configuration(const std::string& caller)
{
    amrex::Vector<std::string> icns_names;
    amrex::Vector<std::string> temp_names;
    {
        amrex::ParmParse pp("ICNS");
        pp.queryarr("source_terms", icns_names);
    }
    {
        amrex::ParmParse pp("Temperature");
        pp.queryarr("source_terms", temp_names);
    }
    bool temp_mask = false;
    {
        amrex::ParmParse pp("temperature_diffusion");
        pp.query("mask_terrain_faces", temp_mask);
    }
    bool timetable = false;
    {
        amrex::ParmParse pp("ABL");
        timetable = !pp.contains("surface_temp_flux") &&
                    pp.contains("surface_temp_timetable");
    }
    const std::string where = caller + " (S8): ";
    switch (
        terrain_tsf_configuration(icns_names, temp_names, temp_mask, timetable)) {
    case TerrainTSFConfig::tsf_without_solid:
        amrex::Abort(
            where +
            "TerrainTSFForcing requires TerrainSolidTempForcing in "
            "Temperature.source_terms");
        break;
    case TerrainTSFConfig::solid_without_tsf:
        amrex::Abort(
            where +
            "TerrainSolidTempForcing requires TerrainTSFForcing in "
            "Temperature.source_terms");
        break;
    case TerrainTSFConfig::drag_temp_with_tsf:
        amrex::Abort(
            where +
            "DragTempForcing must not be listed in Temperature.source_terms "
            "together with TerrainTSFForcing and TerrainSolidTempForcing");
        break;
    case TerrainTSFConfig::tsf_without_tss:
        amrex::Abort(
            where + "TerrainTSFForcing requires TerrainTSSForcing in "
                    "ICNS.source_terms");
        break;
    case TerrainTSFConfig::tsf_without_mirror:
        amrex::Abort(
            where + "TerrainTSFForcing requires TerrainMirrorForcing in "
                    "ICNS.source_terms");
        break;
    case TerrainTSFConfig::tsf_without_temp_mask:
        amrex::Abort(
            where + "terrain-face diffusivity masking is required; set "
                    "temperature_diffusion.mask_terrain_faces = true");
        break;
    case TerrainTSFConfig::tsf_with_timetable:
        amrex::Abort(
            where + "ABL.surface_temp_timetable is not supported by "
                    "TerrainTSFForcing; use ABL.surface_temp_flux or "
                    "ABL.surface_temp_rate");
        break;
    case TerrainTSFConfig::ok:
        break;
    }
}

void check_terrain_column(
    const FieldRepo& repo,
    const TerrainDrag& terrain,
    const int lev,
    const std::string& caller)
{
    const auto mismatch = count_terrain_column_mismatches(repo, terrain, lev);
    if (mismatch.total() > 0) {
        amrex::Abort(
            caller + " (step A1): level " + std::to_string(lev) + ": " +
            std::to_string(mismatch.height) +
            " cells with terrain_height != h_i (terrain must vary with x "
            "only, S1) and " +
            std::to_string(mismatch.blank) +
            " cells with terrain_blank != (z_k <= h_i)");
    }
}

} // namespace kynema_sgf::terraindrag
