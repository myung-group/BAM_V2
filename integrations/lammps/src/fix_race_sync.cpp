/* ----------------------------------------------------------------------
   fix race/sync (see fix_race_sync.h)
------------------------------------------------------------------------- */
#include "fix_race_sync.h"

#include "comm.h"
#include "error.h"
#include "fix_langevin.h"
#include "force.h"
#include "modify.h"
#include "pair.h"
#include "race_async.h"

#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;

namespace {
// read-only access to FixLangevin::gjfflag (protected) through a pointer to member: gjf rescales f in post_force
struct LangevinPeek : FixLangevin {
  static int gjf(FixLangevin *f) { return f->*(&LangevinPeek::gjfflag); }
};
}    // namespace

FixRaceSync::FixRaceSync(LAMMPS *lmp, int narg, char **arg) : Fix(lmp, narg, arg)
{
  if (narg != 3) error->all(FLERR, "Illegal fix race/sync command: fix ID group race/sync");
}

int FixRaceSync::setmask()
{
  return POST_FORCE;
}

void FixRaceSync::init()
{
  target = force->pair ? dynamic_cast<RaceAsync *>(force->pair) : nullptr;
  if (!target) error->all(FLERR, "fix race/sync needs pair_style race or racev2/torch");
  // allowed only when this is the last post_force fix and the ones before it only ADD to f
  std::string why;
  bool seen = false;
  for (int i = 0; i < modify->nfix; ++i) {
    Fix *f = modify->fix[i];
    if (f == this) { seen = true; continue; }
    if (!(modify->fmask[i] & POST_FORCE)) continue;
    if (seen) { why = fmt::format("fix {} ({}) has post_force after fix race/sync", f->id, f->style); break; }
    if (strcmp(f->style, "langevin") == 0) {
      if (LangevinPeek::gjf(dynamic_cast<FixLangevin *>(f))) { why = "fix langevin gjf uses the forces"; break; }
    } else if (strcmp(f->style, "addforce") != 0) {
      why = fmt::format("fix {} ({}) has post_force and may use the forces", f->id, f->style);
      break;
    }
  }
  target->race_sync_fix = why.empty();
  if (!why.empty() && comm->me == 0)
    error->warning(FLERR, "fix race/sync: pair style stays synchronous: {}", why);
}

void FixRaceSync::setup(int)
{
  target->race_finish();
}

void FixRaceSync::post_force(int)
{
  target->race_finish();
}
