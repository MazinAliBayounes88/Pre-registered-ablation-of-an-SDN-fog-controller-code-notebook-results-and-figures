
/*
================================================================================
LAYER 5 — PATH B: NS3 SCENARIO (C++, officially supported OFSwitch13 usage)
================================================================================
File: pathb_scenario.cc
Location: place this file at
    /content/ns-allinone-3.40/ns-3.40/scratch/pathb_scenario.cc

WHY C++ INSTEAD OF PYTHON: the Python (cppyy) bindings path was found to
segfault deterministically and repeatedly inside
ns3::OFSwitch13InternalHelper::CreateOpenFlowChannels() (confirmed via
Colab's runtime crash logs, same exact crash location across multiple
independent runs). OFSwitch13's own official documentation and example
code are C++-only — there is no officially supported or tested Python
usage of this module. This script uses the same topology design as the
(crashing) Python version, but through NS3's native, officially
supported C++ API, which avoids the Python/C++ binding boundary
entirely for the actual simulation run.

Python's role is now limited to: (1) generating the PPO decision
(reading the trained model — this never touches NS3, so it is not at
risk of this crash), and (2) launching this compiled binary via
`./ns3 run` with the decision passed as command-line arguments, then
capturing its output. See run_pathb_cpp.py for that wrapper.

v7 CHANGES (this file)
----------------------
  * EQUAL OFFERED LOAD. In v6 the number of traffic applications depended on how
    many switches were active (22 apps with 5 switches vs 26 with 3 in the DDoS
    scenario; attackers were also the benign clients), so System 1 and System 5
    were not offered the same traffic and their delay / throughput differences
    were confounded with the load. Now the workload is fixed by command-line
    arguments and is IDENTICAL for any --activeSwitches:
        --benignFlows  benign client flows        (default 6)
        --benignIntervalMs  gap between benign packets (default 50 ms = 20 pps)
        --attackFlows  attack flows               (default 0; 5 in the DDoS scenario)
        --attackIntervalMs  gap between attack packets (default 5 ms = 200 pps)
    Clients are picked from the non-server devices (benign from the front of the
    list, attackers from the back) so benign and attack flows are on different
    devices whenever benignFlows + attackFlows <= number of non-server devices
    (11 in the worst case of 5 active switches).
  * BENIGN / ATTACK SEPARATION. Benign traffic uses UDP port 9, attack traffic
    port 10, so FlowMonitor statistics are reported separately per class
    (benign_* and attack_* keys in STATS_JSON) in addition to the totals.
  * REPLICATIONS. --RngRun=<k> (an ns-3 global) selects the random run; client start
    times get a random jitter so replications actually differ.
  * --anim=0|1 (default 0): the NetAnim trace is only written when asked for.
  * The number of active switches is an INPUT (decided in Python by the trained PPO
    agent, see run_pathb_v7.py); there is no PPO / XGBoost / LSTM inside ns-3.

v8 CHANGES (this file)
----------------------
  * IDENTICAL OFFERED LOAD FOR EVERY NUMBER OF ACTIVE SWITCHES. v7 still showed a ~1 %
    difference in offered packets between System 1 (5 switches) and System 5 (3 switches),
    because the start-time jitter drew from an automatically assigned random stream whose
    index depends on how many other random variables the topology created (more switches ->
    different stream -> different start times). The jitter now uses a FIXED stream (7001) and
    all jitter values are drawn up front for the requested number of flows, so for a given
    --RngRun the start time of benign flow k / attack flow k is the same for 1..5 switches.
  * LOAD AND LOSS ARE COUNTED ON THE REQUEST DIRECTION ONLY (client -> server, UDP port 9 =
    benign, 10 = attack). v7 added the echo REPLIES to "tx_packets", and the replies depend on
    how many requests arrived, so the total was not an offered load. Replies are reported
    separately (benign_reply_*). Loss = (tx - rx) / tx per class, computed from the packet
    counters, NOT from FlowMonitor's lostPackets. In the v7 FULL run lostPackets-based loss was exactly 0 in all 30
    main runs; the likely cause (from reading ns-3, not tested) is that CheckForLostPackets() only counts a packet as
    lost after a 10 s timeout, which is as long as the simulation.
  * --linkRateMbps (default 100): access-link rate. v7 used a fixed 100 Mbps, where even the
    DDoS workload (5 x 8.2 Mbps) never congests anything, so loss was exactly 0 and the
    comparison could only show tiny forwarding-delay differences. A 10 Mbps setting makes the
    DDoS workload congest the server's access link, i.e. the number of active switches and
    the mitigation start to matter.
  * OPTIONAL SOURCE ACL (only in the *_acl build, see below). --acl=1 installs, at time
    1.5 s + --aclDelayS, an OpenFlow 1.3 drop rule (flow-mod, priority 1000, match
    eth_type=0x0800,ip_src=<client>) on the access switch of every client flow listed in
    --flaggedBenign / --flaggedAttack (flow indices, comma separated). The lists are produced
    in Python by the trained flow detector (run_pathb_v8.py), identically for every system and
    every number of switches. This is a flow-level selective mitigation enforced in the data
    plane; it replaces the "no mitigation at all" of v7 Path B.
    The ACL code is compiled only when PATHB_ENABLE_ACL is defined; the file
    pathb_scenario_acl.cc defines it and includes this file, so a build problem in the
    OFSwitch13 dpctl call can never break the plain scenario.

USAGE (invoked by run_pathb_v8.py, not normally run by hand):
    ./ns3 run "scratch/pathb_scenario \
        --activeSwitches=0,1,2 --scenario=ddos \
        --benignFlows=6 --benignIntervalMs=50 \
        --attackFlows=5 --attackIntervalMs=5 --RngRun=1 --duration=10"
================================================================================
*/

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/csma-module.h"
#include "ns3/internet-module.h"
#include "ns3/applications-module.h"
#include "ns3/mobility-module.h"
#include "ns3/netanim-module.h"
#include "ns3/ofswitch13-module.h"
#include "ns3/flow-monitor-module.h"

#include <sstream>
#include <memory>
#include <algorithm>
#include <vector>
#include <map>
#include <string>
#include <set>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("PathBScenario");

// --------------------------------------------------------------------------
// Fixed topology parameters (must match ns3_topology.py's Python version,
// so Path B's results remain comparable across the (now-abandoned) Python
// attempt and this C++ version).
// --------------------------------------------------------------------------
static const uint32_t N_IOT_DEVICES = 16;
static const uint32_t N_FOG_NODES = 5;

/// Parse a comma-separated string like "0,2,4" into a sorted vector<uint32_t>.
std::vector<uint32_t>
ParseSwitchList(const std::string& csv)
{
    std::vector<uint32_t> result;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ','))
    {
        if (!item.empty())
        {
            result.push_back(static_cast<uint32_t>(std::stoi(item)));
        }
    }
    return result;
}

int
main(int argc, char* argv[])
{
    // ------------------------------------------------------------------
    // Command-line arguments (all supplied by run_pathb_cpp.py, derived
    // from the PPO decision or the System-1 baseline).
    // ------------------------------------------------------------------
    std::string activeSwitchesCsv = "0,1,2,3,4"; // default: System 1 baseline
    std::string scenario = "normal";
    uint32_t benignFlows = 6;
    double benignIntervalMs = 50.0;
    uint32_t attackFlows = 0;
    double attackIntervalMs = 5.0;
    uint32_t attackPacketSize = 1024;
    uint32_t anim = 0;
    std::string traceFile = "/content/pathb_scenario_trace.xml";
    double duration = 10.0;
    double linkRateMbps = 100.0;
    uint32_t acl = 0;
    double aclDelayS = 2.0;
    std::string flaggedBenignCsv = "";
    std::string flaggedAttackCsv = "";

    CommandLine cmd;
    cmd.AddValue("activeSwitches", "Comma-separated list of active switch indices (0-4)", activeSwitchesCsv);
    cmd.AddValue("scenario", "Scenario name (normal/critical_health/ddos)", scenario);
    cmd.AddValue("benignFlows", "Number of benign client flows (fixed, independent of activeSwitches)", benignFlows);
    cmd.AddValue("benignIntervalMs", "Interval between benign packets of one flow (ms)", benignIntervalMs);
    cmd.AddValue("attackFlows", "Number of attack flows (fixed, independent of activeSwitches)", attackFlows);
    cmd.AddValue("attackIntervalMs", "Interval between attack packets of one flow (ms)", attackIntervalMs);
    cmd.AddValue("attackPacketSize", "Attack packet size (bytes)", attackPacketSize);
    cmd.AddValue("anim", "1 = write the NetAnim trace file", anim);
    cmd.AddValue("traceFile", "Output NetAnim XML trace file path", traceFile);
    cmd.AddValue("duration", "Simulation duration in seconds", duration);
    cmd.AddValue("linkRateMbps", "Access-link data rate in Mbps (IoT device <-> switch)", linkRateMbps);
    cmd.AddValue("acl", "1 = install OpenFlow drop rules for flagged flows (needs the *_acl build)", acl);
    cmd.AddValue("aclDelayS", "ACL install time = 1.5 s + this delay (detection latency)", aclDelayS);
    cmd.AddValue("flaggedBenign", "Comma-separated indices of benign flows flagged by the detector", flaggedBenignCsv);
    cmd.AddValue("flaggedAttack", "Comma-separated indices of attack flows flagged by the detector", flaggedAttackCsv);
    cmd.Parse(argc, argv);

#ifndef PATHB_ENABLE_ACL
    if (acl != 0)
    {
        std::cout << "[PathB C++] ERROR: --acl=1 needs the build that defines PATHB_ENABLE_ACL "
                     "(scratch/pathb_scenario_acl)." << std::endl;
        return 2;
    }
#endif

    std::vector<uint32_t> activeSwitches = ParseSwitchList(activeSwitchesCsv);
    uint32_t nActive = activeSwitches.size();
    std::vector<uint32_t> flaggedBenignIdx = ParseSwitchList(flaggedBenignCsv);
    std::vector<uint32_t> flaggedAttackIdx = ParseSwitchList(flaggedAttackCsv);
    auto isIn = [](const std::vector<uint32_t>& v, uint32_t x) {
        return std::find(v.begin(), v.end(), x) != v.end();
    };

    std::cout << "[PathB C++] Scenario: " << scenario
              << " | Active switches: " << activeSwitchesCsv
              << " | Benign flows: " << benignFlows << " @ " << benignIntervalMs << " ms"
              << " | Attack flows: " << attackFlows << " @ " << attackIntervalMs << " ms" << std::endl;

    GlobalValue::Bind("ChecksumEnabled", BooleanValue(true));

    // ------------------------------------------------------------------
    // Create nodes: IoT devices, ONLY the active fog switches, and a
    // dedicated controller node.
    // ------------------------------------------------------------------
    NodeContainer iotDevices;
    iotDevices.Create(N_IOT_DEVICES);

    NodeContainer fogSwitches;
    fogSwitches.Create(nActive);

    NodeContainer controllerNode;
    controllerNode.Create(1);

    std::cout << "[PathB C++] Created " << N_IOT_DEVICES << " IoT devices, "
              << nActive << " active fog switches." << std::endl;

    // ------------------------------------------------------------------
    // Connect IoT devices to active switches via CSMA, distributing
    // devices evenly across active switches (same logic as the Python
    // version). Track which device indices belong to which switch, for
    // IP addressing and traffic setup below.
    // ------------------------------------------------------------------
    CsmaHelper csma;
    {
        std::ostringstream rate;
        rate << linkRateMbps << "Mbps";
        csma.SetChannelAttribute("DataRate", StringValue(rate.str()));
    }
    csma.SetChannelAttribute("Delay", TimeValue(NanoSeconds(6560)));

    NetDeviceContainer iotNetDevices;
    std::map<uint32_t, NetDeviceContainer> fogSwitchPorts;   // switchIdx -> ports
    std::map<uint32_t, std::vector<uint32_t>> deviceGroups;  // switchIdx -> device indices
    std::map<uint32_t, uint32_t> deviceSwitchPos;            // deviceIdx -> position of its switch (0..nActive-1)

    uint32_t devicesPerSwitch = N_IOT_DEVICES / nActive;
    uint32_t deviceIndex = 0;

    for (uint32_t pos = 0; pos < nActive; ++pos)
    {
        uint32_t switchIdx = activeSwitches[pos];
        uint32_t nDevicesHere = devicesPerSwitch;
        if (pos == nActive - 1)
        {
            nDevicesHere = N_IOT_DEVICES - deviceIndex; // last active switch absorbs remainder
        }

        for (uint32_t k = 0; k < nDevicesHere; ++k)
        {
            NodeContainer pair;
            pair.Add(iotDevices.Get(deviceIndex));
            pair.Add(fogSwitches.Get(pos));
            NetDeviceContainer link = csma.Install(pair);

            iotNetDevices.Add(link.Get(0));
            fogSwitchPorts[switchIdx].Add(link.Get(1));
            deviceGroups[switchIdx].push_back(deviceIndex);
            deviceSwitchPos[deviceIndex] = pos;

            deviceIndex++;
        }
    }

    std::cout << "[PathB C++] Connected " << deviceIndex << " IoT devices via CSMA." << std::endl;

    // ------------------------------------------------------------------
    // Internet stack + IPv4 addressing: one /24 subnet per active
    // switch (OFSwitch13 bridges all of a switch's ports into one L2
    // domain, so devices on the same switch legitimately share a subnet).
    // ------------------------------------------------------------------
    InternetStackHelper internet;
    internet.Install(iotDevices);

    std::map<uint32_t, Ipv4Address> deviceIpAddresses; // deviceIndex -> assigned IP

    uint32_t subnetCounter = 1;
    for (uint32_t pos = 0; pos < nActive; ++pos)
    {
        uint32_t switchIdx = activeSwitches[pos];
        Ipv4AddressHelper addressHelper;
        std::ostringstream base;
        base << "10." << subnetCounter << ".0.0";
        addressHelper.SetBase(Ipv4Address(base.str().c_str()), Ipv4Mask("255.255.255.0"));

        for (uint32_t devIdx : deviceGroups[switchIdx])
        {
            NetDeviceContainer singleDev;
            singleDev.Add(iotNetDevices.Get(devIdx));
            Ipv4InterfaceContainer iface = addressHelper.Assign(singleDev);
            deviceIpAddresses[devIdx] = iface.GetAddress(0);
        }
        subnetCounter++;
    }

    std::cout << "[PathB C++] Assigned IPv4 addresses across " << nActive << " subnets." << std::endl;

    // ------------------------------------------------------------------
    // Install OFSwitch13 (internal helper: built-in, in-simulation
    // OFSwitch13LearningController — a real OpenFlow 1.3 control plane).
    // ------------------------------------------------------------------
    Ptr<OFSwitch13InternalHelper> of13Helper = CreateObject<OFSwitch13InternalHelper>();

    for (uint32_t pos = 0; pos < nActive; ++pos)
    {
        uint32_t switchIdx = activeSwitches[pos];
        of13Helper->InstallSwitch(fogSwitches.Get(pos), fogSwitchPorts[switchIdx]);
        std::cout << "[PathB C++] Switch " << switchIdx << " installed." << std::endl;
    }

        Ptr<OFSwitch13Controller> of13Controller = of13Helper->InstallController(controllerNode.Get(0));
    of13Helper->CreateOpenFlowChannels();

    std::cout << "[PathB C++] OFSwitch13 configured (controller + OpenFlow channels)." << std::endl;

    // ------------------------------------------------------------------
    // Traffic (v7: FIXED workload, independent of the number of active
    // switches). Within each switch group the FIRST device is the server
    // (benign echo server on port 9, attack sink on port 10). All other devices
    // are "non-server" candidates; benign clients are taken from the front of
    // that list, attackers from the back.
    // ------------------------------------------------------------------
    const uint16_t benignPort = 9;
    const uint16_t attackPort = 10;
    ApplicationContainer allApps;
    uint32_t nTrafficApps = 0;

    struct ClientSlot { uint32_t dev; Ipv4Address serverIp; };
    std::vector<ClientSlot> nonServers;

    for (auto& groupPair : deviceGroups)
    {
        const std::vector<uint32_t>& group = groupPair.second;
        if (group.size() < 2)
        {
            continue; // need at least a server + one client
        }
        uint32_t serverDevIdx = group[0];
        Ipv4Address serverIp = deviceIpAddresses[serverDevIdx];

        UdpEchoServerHelper benignServer(benignPort);
        ApplicationContainer s1 = benignServer.Install(iotDevices.Get(serverDevIdx));
        s1.Start(Seconds(0.5));
        s1.Stop(Seconds(duration - 0.5));
        allApps.Add(s1);

        UdpEchoServerHelper attackServer(attackPort);
        ApplicationContainer s2 = attackServer.Install(iotDevices.Get(serverDevIdx));
        s2.Start(Seconds(0.5));
        s2.Stop(Seconds(duration - 0.5));
        allApps.Add(s2);

        for (size_t i = 1; i < group.size(); ++i)
        {
            nonServers.push_back({group[i], serverIp});
        }
    }
    std::sort(nonServers.begin(), nonServers.end(),
              [](const ClientSlot& a, const ClientSlot& b) { return a.dev < b.dev; });

    // v8: FIXED random stream for the start-time jitter, and all values drawn up front for the
    // REQUESTED flow counts, so the start time of flow k does not depend on the topology.
    Ptr<UniformRandomVariable> jitter = CreateObject<UniformRandomVariable>();
    jitter->SetStream(7001);
    std::vector<double> benignStart(benignFlows), attackStart(attackFlows);
    for (uint32_t k = 0; k < benignFlows; ++k) { benignStart[k] = 1.0 + jitter->GetValue(0.0, 0.5); }
    for (uint32_t k = 0; k < attackFlows; ++k) { attackStart[k] = 1.0 + jitter->GetValue(0.0, 0.5); }

    struct FlowInfo { uint32_t k; bool attack; uint32_t dev; Ipv4Address ip; uint32_t pos; bool flagged; };
    std::vector<FlowInfo> flowInfos;
    std::set<std::string> flaggedBenignIps;

    uint32_t nBenign = std::min<uint32_t>(benignFlows, nonServers.size());
    for (uint32_t k = 0; k < nBenign; ++k)
    {
        const ClientSlot& c = nonServers[k];
        UdpEchoClientHelper client(c.serverIp, benignPort);
        client.SetAttribute("MaxPackets", UintegerValue(1000000));
        client.SetAttribute("Interval", TimeValue(Seconds(benignIntervalMs / 1000.0)));
        client.SetAttribute("PacketSize", UintegerValue(512));
        ApplicationContainer app = client.Install(iotDevices.Get(c.dev));
        app.Start(Seconds(benignStart[k]));
        app.Stop(Seconds(duration - 1.0));
        allApps.Add(app);
        nTrafficApps++;
        bool fl = isIn(flaggedBenignIdx, k);
        flowInfos.push_back({k, false, c.dev, deviceIpAddresses[c.dev], deviceSwitchPos[c.dev], fl});
        if (fl)
        {
            std::ostringstream os; os << deviceIpAddresses[c.dev];
            flaggedBenignIps.insert(os.str());
        }
    }

    uint32_t nAttack = (scenario == "ddos") ? std::min<uint32_t>(attackFlows, nonServers.size()) : 0;
    for (uint32_t k = 0; k < nAttack; ++k)
    {
        const ClientSlot& c = nonServers[nonServers.size() - 1 - k];
        UdpEchoClientHelper client(c.serverIp, attackPort);
        client.SetAttribute("MaxPackets", UintegerValue(1000000));
        client.SetAttribute("Interval", TimeValue(Seconds(attackIntervalMs / 1000.0)));
        client.SetAttribute("PacketSize", UintegerValue(attackPacketSize));
        ApplicationContainer app = client.Install(iotDevices.Get(c.dev));
        app.Start(Seconds(attackStart[k]));
        app.Stop(Seconds(duration - 1.0));
        allApps.Add(app);
        nTrafficApps++;
        flowInfos.push_back({k, true, c.dev, deviceIpAddresses[c.dev], deviceSwitchPos[c.dev],
                             isIn(flaggedAttackIdx, k)});
    }
    if (nBenign + nAttack > nonServers.size())
    {
        std::cout << "[PathB C++] WARNING: benign and attack flows overlap on devices." << std::endl;
    }

    // ------------------------------------------------------------------
    // v8: optional selective ACL (OpenFlow drop rule on the access switch of each flagged flow's
    // client). Compiled only into the *_acl build. Datapath ids are assigned by OFSwitch13 in
    // installation order starting at 1, i.e. dpid = position + 1.
    // ------------------------------------------------------------------
    uint32_t aclRules = 0;
#ifdef PATHB_ENABLE_ACL
    if (acl != 0)
    {
        double aclTime = 1.5 + aclDelayS;
        for (const FlowInfo& f : flowInfos)
        {
            if (!f.flagged) { continue; }
            std::ostringstream cmdText;
            cmdText << "flow-mod cmd=add,table=0,prio=1000 eth_type=0x0800,ip_src=" << f.ip;
            std::string cmdStr = cmdText.str();
            uint64_t dpid = static_cast<uint64_t>(f.pos) + 1;
            Simulator::Schedule(Seconds(aclTime), [of13Controller, dpid, cmdStr]() {
                int rcDpctl = of13Controller->DpctlExecute(dpid, cmdStr);
                if (rcDpctl != 0)
                {
                    std::cout << "[PathB C++] ACL dpctl FAILED rc=" << rcDpctl << " dpid=" << dpid
                              << " cmd=" << cmdStr << std::endl;
                }
            });
            aclRules++;
        }
        std::cout << "[PathB C++] ACL: " << aclRules << " drop rule(s) scheduled at t=" << aclTime << " s" << std::endl;
    }
#endif
    std::cout << "[PathB C++] Workload: " << nBenign << " benign + " << nAttack
              << " attack flows over " << nonServers.size() << " non-server devices." << std::endl;

    std::cout << "[PathB C++] Installed " << nTrafficApps << " traffic application(s)." << std::endl;

    // ------------------------------------------------------------------
    // NetAnim: static layout (active switches in a row, IoT devices
    // below their switch) so the trace file renders a readable topology.
    // ------------------------------------------------------------------
    MobilityHelper mobility;
    Ptr<ListPositionAllocator> positionAlloc = CreateObject<ListPositionAllocator>();

    double fogY = 200.0;
    for (uint32_t pos = 0; pos < nActive; ++pos)
    {
        positionAlloc->Add(Vector(150.0 + pos * 150.0, fogY, 0.0));
    }

    uint32_t devicesPerSwitchLayout = N_IOT_DEVICES / nActive;
    for (uint32_t i = 0; i < N_IOT_DEVICES; ++i)
    {
        uint32_t switchPos = std::min(i / devicesPerSwitchLayout, nActive - 1);
        uint32_t offset = i % devicesPerSwitchLayout;
        double x = 150.0 + switchPos * 150.0 + (static_cast<double>(offset) - devicesPerSwitchLayout / 2.0) * 15.0;
        positionAlloc->Add(Vector(x, fogY + 150.0, 0.0));
    }

    mobility.SetPositionAllocator(positionAlloc);
    mobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    mobility.Install(fogSwitches);
    mobility.Install(iotDevices);

    std::unique_ptr<AnimationInterface> animPtr;
    if (anim != 0)
    {
        animPtr.reset(new AnimationInterface(traceFile));
        animPtr->SetStopTime(Seconds(duration));
        std::cout << "[PathB C++] NetAnim trace will be written to: " << traceFile << std::endl;
    }

    // ------------------------------------------------------------------
    // FlowMonitor: captures REAL, comparable statistics (packets sent,
    // received, lost, delay) for every traffic flow — this is what
    // makes the 6 experiments genuinely comparable, not just
    // pass/fail status checks.
    // ------------------------------------------------------------------
    FlowMonitorHelper flowmonHelper;
    Ptr<FlowMonitor> flowMonitor = flowmonHelper.InstallAll();

    // ------------------------------------------------------------------
    // Run
    // ------------------------------------------------------------------
    Simulator::Stop(Seconds(duration));
    Simulator::Run();

    // Collect and print FlowMonitor statistics BEFORE Destroy() (the
    // monitor's data becomes invalid after the simulator is destroyed).
    flowMonitor->CheckForLostPackets();
    Ptr<Ipv4FlowClassifier> classifier =
        DynamicCast<Ipv4FlowClassifier>(flowmonHelper.GetClassifier());
    std::map<FlowId, FlowMonitor::FlowStats> stats = flowMonitor->GetFlowStats();

    // v8: classify by DIRECTION. Request flows (destination port 9 / 10) define offered load and
    // loss; echo replies (source port 9 / 10) are reported separately.
    struct ClassStats { uint64_t tx = 0, rx = 0, fmLost = 0, rxBytes = 0; double delaySum = 0.0; };
    ClassStats reqBenign, reqAttack, repBenign, repAttack, benignFlaggedReq, benignUnflaggedReq;

    auto add = [](ClassStats& c, const FlowMonitor::FlowStats& fs) {
        c.tx += fs.txPackets;
        c.rx += fs.rxPackets;
        c.fmLost += fs.lostPackets;
        c.rxBytes += fs.rxBytes;
        c.delaySum += fs.delaySum.GetSeconds();
    };

    for (auto& pair : stats)
    {
        Ipv4FlowClassifier::FiveTuple t = classifier->FindFlow(pair.first);
        if (t.destinationPort == benignPort)
        {
            add(reqBenign, pair.second);
            std::ostringstream os; os << t.sourceAddress;
            if (flaggedBenignIps.count(os.str()) > 0) { add(benignFlaggedReq, pair.second); }
            else { add(benignUnflaggedReq, pair.second); }
        }
        else if (t.destinationPort == attackPort) { add(reqAttack, pair.second); }
        else if (t.sourcePort == benignPort) { add(repBenign, pair.second); }
        else if (t.sourcePort == attackPort) { add(repAttack, pair.second); }
    }

    auto meanDelay = [](const ClassStats& c) { return (c.rx > 0) ? c.delaySum / c.rx : 0.0; };
    auto lossRatio = [](const ClassStats& c) {
        return (c.tx > 0) ? static_cast<double>(c.tx - std::min(c.tx, c.rx)) / c.tx : 0.0;
    };
    auto thrKbps = [duration](const ClassStats& c) { return (c.rxBytes * 8.0 / 1000.0) / duration; };

    ClassStats reqAll = reqBenign;
    reqAll.tx += reqAttack.tx; reqAll.rx += reqAttack.rx; reqAll.rxBytes += reqAttack.rxBytes;
    reqAll.delaySum += reqAttack.delaySum;
    reqAll.fmLost += reqAttack.fmLost;

    // Machine-parseable summary line — run_pathb_v8.py extracts these values from stdout.
    // tx_packets / benign_tx / attack_tx are REQUEST-direction counts (v8).
    std::cout << "[PathB C++] STATS_JSON {"
              << "\"tx_packets\":" << reqAll.tx << ","
              << "\"rx_packets\":" << reqAll.rx << ","
              << "\"packet_loss_ratio\":" << lossRatio(reqAll) << ","
              << "\"mean_delay_sec\":" << meanDelay(reqAll) << ","
              << "\"throughput_kbps\":" << thrKbps(reqAll) << ","
              << "\"benign_tx\":" << reqBenign.tx << ","
              << "\"benign_rx\":" << reqBenign.rx << ","
              << "\"benign_loss_ratio\":" << lossRatio(reqBenign) << ","
              << "\"benign_mean_delay_sec\":" << meanDelay(reqBenign) << ","
              << "\"benign_throughput_kbps\":" << thrKbps(reqBenign) << ","
              << "\"benign_flagged_tx\":" << benignFlaggedReq.tx << ","
              << "\"benign_flagged_loss_ratio\":" << lossRatio(benignFlaggedReq) << ","
              << "\"benign_unflagged_tx\":" << benignUnflaggedReq.tx << ","
              << "\"benign_unflagged_loss_ratio\":" << lossRatio(benignUnflaggedReq) << ","
              << "\"benign_unflagged_mean_delay_sec\":" << meanDelay(benignUnflaggedReq) << ","
              << "\"benign_reply_rx\":" << repBenign.rx << ","
              << "\"benign_reply_mean_delay_sec\":" << meanDelay(repBenign) << ","
              << "\"attack_tx\":" << reqAttack.tx << ","
              << "\"attack_rx\":" << reqAttack.rx << ","
              << "\"attack_loss_ratio\":" << lossRatio(reqAttack) << ","
              << "\"attack_mean_delay_sec\":" << meanDelay(reqAttack) << ","
              << "\"fm_lost_packets\":" << (reqAll.fmLost) << ","
              << "\"acl_rules\":" << aclRules << ","
              << "\"link_rate_mbps\":" << linkRateMbps << ","
              << "\"n_active_switches\":" << nActive
              << "}" << std::endl;

    Simulator::Destroy();

    std::cout << "[PathB C++] Simulation completed successfully (" << duration << "s)." << std::endl;
    std::cout << "[PathB C++] RESULT_OK" << std::endl; // marker line for the Python wrapper

    return 0;
}
