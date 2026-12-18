# Path B: building ns-3.40 with OFSwitch13 5.2.3

These are the steps the notebook performs (cells 112 to 137), written out so that Path B can be rebuilt without Colab. **Not re-run when this repository was assembled**: nothing was built or downloaded here.

| Step | Command (as in the notebook) | Notebook cell |
|---|---|---|
| 1. Build tools | `apt-get install g++ python3-dev pkg-config sqlite3 cmake ninja-build git python3-setuptools qtbase5-dev libboost-dev` | 114 |
| 2. ns-3 source | `wget https://www.nsnam.org/releases/ns-allinone-3.40.tar.bz2` then `tar xjf` | 116 |
| 3. OFSwitch13 module | `git clone https://github.com/ljerezchaves/ofswitch13.git` into `ns-3.40/contrib/`, then `git checkout 5.2.3` | 116 |
| 4. Patches | from `ns-3.40/`: `patch -p1 < contrib/ofswitch13/utils/ofswitch13-3_40.patch` and `patch -p1 < contrib/ofswitch13/utils/csma-full-duplex-3_40.patch` | 116 |
| 5. Configure | `./ns3 configure` (the notebook ran it with `--enable-python-bindings` once; Path B does not need the Python bindings) | 120, 137 |
| 6. Build | `./ns3 build` (45 to 60 min). The first build can fail on a `strlcpy` redeclaration in BOFUSS with glibc 2.38 or newer: remove that declaration from `build/include/bofuss/util.h`, then build again | 123, 122 |
| 7. Scenario files | copy `code/pathb_ns3/pathb_scenario.cc` and `code/pathb_ns3/pathb_scenario_acl.cc` into `ns-3.40/scratch/` (cell 134 holds an older v8 wrapper that cell 137 supersedes; the repository ships the v9 one) | 133, 137 |
| 8. Re-configure and build the two programs | `./ns3 configure` then `./ns3 build scratch/pathb_scenario` and `./ns3 build scratch/pathb_scenario_acl` | 137 |
| 9. Run | `code/run_pathb_v8.py` launches the compiled programs (n switches, link rate, ACL on or off, replication) and collects the results | 135, 139 |

Why two programs: `pathb_scenario` is the plain scenario; `pathb_scenario_acl` is the same code compiled with `PATHB_ENABLE_ACL`, which installs the OpenFlow drop rules (via `dpctl`) for the flows flagged by the Path A detector.
Details of the scenario (16 devices, 5 access switches, benign clients and attackers, link rates 100 and 10 Mbit/s, drop rule at 1.5 s plus an assumed 2.0 s control delay) are in paper Section VII and in the header comment of `pathb_scenario.cc`.

Versions used: ns-3.40, OFSwitch13 5.2.3, internal OpenFlow 1.3 controller. The notebook pins `cppyy==2.4.2` (cell 118) for the Python-bindings route that was later abandoned (see `IMPLEMENTATION_DIAGNOSTICS.md`, item A.2-4).
