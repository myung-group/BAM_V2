/* -*- c++ -*- ----------------------------------------------------------
   fix ID group race/sync

   Lets pair_style race / racev2/torch return from compute() while the GPU still evaluates the model (only on steps without
   energy / virial tally), so that the post_force fixes defined BEFORE this fix (allowed: langevin without gjf, addforce
   without energy, nve-type integrators have no post_force) run on the CPU at the same time; at post_force of this fix the
   forces are waited for and added to atom->f, before final_integrate.  Must be the last fix with post_force; otherwise (or
   with any other post_force fix before it) the pair style stays synchronous, with a warning.  Group is ignored.
------------------------------------------------------------------------- */
#ifdef FIX_CLASS
// clang-format off
FixStyle(race/sync,FixRaceSync);
// clang-format on
#else

#ifndef LMP_FIX_RACE_SYNC_H
#define LMP_FIX_RACE_SYNC_H

#include "fix.h"

namespace LAMMPS_NS {

class FixRaceSync : public Fix {
 public:
  FixRaceSync(class LAMMPS *, int, char **);
  int setmask() override;
  void init() override;
  void setup(int) override;
  void post_force(int) override;

 private:
  class RaceAsync *target = nullptr;
};

}    // namespace LAMMPS_NS

#endif
#endif
