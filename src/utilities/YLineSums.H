#ifndef YLINESUMS_H
#define YLINESUMS_H

#include "AMReX_Box.H"
#include "AMReX_MultiFab.H"
#include "AMReX_REAL.H"
#include "AMReX_Vector.H"

namespace kynema_sgf {

/** Sums over j of every component of q, for each (i, k) with
 *  k_lo <= k <= k_hi, on one level (§7 B5c)
 *
 *  Result index ((i - domain.smallEnd(0)) * nk + (k - k_lo)) * ncomp + n,
 *  with nk = k_hi - k_lo + 1; identical on every rank. Only valid cells
 *  inside domain are summed. No masking of covered cells, no volume weights,
 *  no interpolation (unlike FPlaneAveraging).
 */
amrex::Vector<amrex::Real> y_line_sums(
    const amrex::MultiFab& q, const amrex::Box& domain, int k_lo, int k_hi);

} // namespace kynema_sgf

#endif /* YLINESUMS_H */
