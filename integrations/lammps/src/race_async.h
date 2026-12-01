/* ----------------------------------------------------------------------
   Interface between the RACE v2 pair styles (race, racev2/torch) and fix race/sync (fix_race_sync.h).
   A pair style that started its force evaluation asynchronously (compute() returned before the forces were on the host)
   adds them to atom->f in race_finish(); fix race/sync calls it at post_force, after the fixes defined before it.
------------------------------------------------------------------------- */
#ifndef LMP_RACE_ASYNC_H
#define LMP_RACE_ASYNC_H

namespace LAMMPS_NS {
class RaceAsync {
 public:
  virtual ~RaceAsync() noexcept(false) {}   // as LAMMPS Pair::~Pair
  virtual void race_finish() = 0;          // waits for a pending evaluation (no-op if none) and adds its forces to atom->f
  bool race_sync_fix = false;              // set by fix race/sync::init when the async mode is allowed for this run
};
}    // namespace LAMMPS_NS
#endif
