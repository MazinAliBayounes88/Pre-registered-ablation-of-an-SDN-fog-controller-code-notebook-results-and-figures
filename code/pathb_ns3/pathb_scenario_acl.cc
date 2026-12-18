/*
 * pathb_scenario_acl.cc  (v9)
 * Same scenario as pathb_scenario.cc, built WITH the OpenFlow ACL (drop rules for flagged flows).
 * The program entry point, main(), is defined in pathb_scenario.cc, which is included below.
 * This comment deliberately contains "main(": ns-3's scratch/CMakeLists.txt only creates a target
 * for a .cc file whose own text contains it, and it does not follow #include.
 */
#define PATHB_ENABLE_ACL 1
#include "pathb_scenario.cc"
