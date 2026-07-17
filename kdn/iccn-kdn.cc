/*
 * iccn-kdn.cc
 *
 * KDN (Knowledge-Defined Networking) data-plane variant of iccn-topology.cc.
 *
 * This is the same ICCN topology (see iccn-topology.cc for the full
 * background on the paper it's based on), extended so an external
 * "knowledge plane" (the Python RL agent in kdn/) can control, per
 * control interval:
 *
 *   - the MODE of every CF-AP: idle / cellular / cell-free
 *       idle      -> tx power dropped far below usable range: the AP is
 *                    effectively off (a real ns-3 emulation of "sleep").
 *       cellular  -> baseline tx power (this file's --cfApTxPowerDbm).
 *       cell-free -> baseline + a power boost (--cellFreeBoostDb), a
 *                    stand-in for the macro-diversity/cooperative gain the
 *                    paper's real cell-free joint precoding would provide
 *                    (our simplified 802.11 PHY doesn't do joint MMSE
 *                    precoding across APs, so this is a deliberate,
 *                    documented approximation, not the real mechanism).
 *   - which UEs are actively generating traffic this interval (a stand-in
 *     for the paper's "traffic is dynamic" framing -- see Level 3 in the
 *     paper).
 *
 * UE-to-AP ASSOCIATION IS NOT FORCED: it is still the real, physically
 * simulated outcome of 802.11 active scanning (as in iccn-topology.cc).
 * Turning a CF-AP idle simply removes it as a candidate; UEs that were
 * relying on it fall back to whichever AP is now their best remaining
 * signal (or go unassociated, a real and meaningful failure mode). This
 * is what makes "control both mode and association" tractable: the
 * knowledge plane's actions are mode decisions; association is the
 * physically-real, unforced consequence that the reward function judges.
 *
 * Every run writes a compact JSON summary (--jsonOut) with per-UE
 * throughput/association and total network energy, meant to be consumed
 * by a Python RL loop that invokes this binary once per control interval.
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/mobility-module.h"
#include "ns3/wifi-module.h"
#include "ns3/csma-module.h"
#include "ns3/bridge-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/internet-module.h"
#include "ns3/applications-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/netanim-module.h"

#include <fstream>
#include <sstream>
#include <map>
#include <cmath>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE ("IccnKdn");

// ---------------------------------------------------------------------
// Small helper: split a comma-separated string of integers into a vector.
// ---------------------------------------------------------------------
static std::vector<int>
ParseIntList (const std::string &s, uint32_t expectedLen, int defaultVal)
{
  std::vector<int> out;
  if (s.empty ())
    {
      return std::vector<int> (expectedLen, defaultVal);
    }
  std::stringstream ss (s);
  std::string tok;
  while (std::getline (ss, tok, ','))
    {
      out.push_back (std::stoi (tok));
    }
  NS_ABORT_MSG_IF (out.size () != expectedLen,
                    "Expected " << expectedLen << " comma-separated values, got " << out.size ());
  return out;
}

// ---------------------------------------------------------------------
// Globals used by trace callbacks (kept simple: this is a single, short
// simulation script, not a library).
// ---------------------------------------------------------------------
static std::map<Mac48Address, std::string> g_apAddrToName;   // AP mac -> "MBS" / "CF-AP-<i>"
static std::map<uint32_t, std::string> g_ueAssoc;             // ue node id -> associated AP name
static bool g_quiet = false;                                   // suppress console spam in RL loop mode

void
AssocTrace (std::string context, Mac48Address bssid)
{
  // context looks like "/NodeList/<n>/DeviceList/<d>/$ns3::WifiNetDevice/Mac/$ns3::StaWifiMac/Assoc"
  uint32_t nodeId = std::stoul (context.substr (context.find ("/NodeList/") + 10));
  std::string apName = "unknown";
  auto it = g_apAddrToName.find (bssid);
  if (it != g_apAddrToName.end ())
    {
      apName = it->second;
    }
  g_ueAssoc[nodeId] = apName;
  if (!g_quiet)
    {
      std::cout << "[t=" << Simulator::Now ().GetSeconds () << "s] UE (node " << nodeId
                << ") associated with " << apName << " (BSSID " << bssid << ")" << std::endl;
    }
}

int
main (int argc, char *argv[])
{
  // -------------------------------------------------------------------
  // Parameters -- defaults follow the paper's Fig. 2 / Fig. 3 setup
  // -------------------------------------------------------------------
  // NOTE on scale: we use an 802.11 PHY as a stand-in radio for both the
  // MBS and the CF-APs (ns-3's LTE/NR modules model very different
  // link-budget/scheduling internals and would obscure the topology
  // behaviour we actually want to show). A real WiFi PHY only reaches
  // on the order of 100-200 m even with high tx power/gain, so the
  // macro-cell radius below is picked to keep every AP/UE link closeable,
  // not to match the paper's literal 500 m-class cellular figures.
  double macroRadius = 150.0;     // R  (m)
  double rRatio = 0.45;           // r/R : CF-APs are deployed at distance >= r from MBS
  uint32_t numCfAps = 8;          // L  : number of CF-APs
  uint32_t numUes = 24;           // K  : number of UEs
  uint32_t mbsAntennas = 4;       // M  : MBS antennas (diversity, illustrative)
  uint32_t cfApAntennas = 2;      // N  : antennas per CF-AP (diversity, illustrative)
  double mbsTxPowerDbm = 30.0;    // MBS: strong transmit power
  double cfApTxPowerDbm = 18.0;   // CF-AP: weaker transmit power
  double ueTxPowerDbm = 15.0;
  double antennaGainDb = 5.0;     // extra Tx/Rx gain applied to AP radios (link-budget margin)
  double simTime = 10.0;          // seconds
  uint32_t rngRun = 1;
  bool enablePcap = false;
  bool enableNetAnim = true;

  // ---- KDN / RL control-plane inputs (new in this variant) ----
  std::string apModesStr = "";     // comma-separated per-CF-AP mode: 0=idle 1=cellular 2=cell-free
  std::string activeUesStr = "";   // comma-separated per-UE 0/1: does this UE send traffic this interval?
  double cellFreeBoostDb = 6.0;    // extra tx power for "cell-free" mode over "cellular" mode
  double idleTxPowerDbm = -40.0;   // effectively-off tx power for "idle" mode
  double pIdleWatts = 2.0;         // illustrative power draw per CF-AP mode (not calibrated to
  double pCellularWatts = 10.0;    // real hardware -- these exist so the RL reward has an energy
  double pCellFreeWatts = 18.0;    // signal to trade off against QoS, matching the paper's E(D)
  double pMbsWatts = 40.0;         // in Eq. (1); the MBS is always on.
  std::string jsonOut = "iccn-kdn-result.json"; // machine-readable summary for the RL loop
  bool quiet = false; // if true: skip console spam + CSV/flowmon/netanim writes (fast RL loop mode)

  CommandLine cmd (__FILE__);
  cmd.AddValue ("macroRadius", "Macro cell radius R (m)", macroRadius);
  cmd.AddValue ("rRatio", "Minimum CF-AP distance from MBS as a fraction of R (r/R)", rRatio);
  cmd.AddValue ("numCfAps", "Number of CF-APs (L)", numCfAps);
  cmd.AddValue ("numUes", "Number of UEs (K)", numUes);
  cmd.AddValue ("mbsAntennas", "MBS antenna count (M)", mbsAntennas);
  cmd.AddValue ("cfApAntennas", "CF-AP antenna count (N)", cfApAntennas);
  cmd.AddValue ("mbsTxPowerDbm", "MBS transmit power (dBm)", mbsTxPowerDbm);
  cmd.AddValue ("cfApTxPowerDbm", "CF-AP transmit power (dBm) in cellular mode", cfApTxPowerDbm);
  cmd.AddValue ("antennaGainDb", "Extra Tx/Rx antenna gain on AP radios (dB)", antennaGainDb);
  cmd.AddValue ("simTime", "Simulation duration (s)", simTime);
  cmd.AddValue ("rngRun", "RNG run number (change to get a different random deployment)", rngRun);
  cmd.AddValue ("enablePcap", "Enable pcap tracing on the wifi devices", enablePcap);
  cmd.AddValue ("enableNetAnim", "Enable NetAnim XML output", enableNetAnim);
  cmd.AddValue ("apModes", "Comma-separated per-CF-AP mode (0=idle,1=cellular,2=cell-free), length numCfAps",
                apModesStr);
  cmd.AddValue ("activeUes", "Comma-separated per-UE active flag (0/1), length numUes", activeUesStr);
  cmd.AddValue ("cellFreeBoostDb", "Extra tx power for cell-free mode over cellular mode (dB)",
                cellFreeBoostDb);
  cmd.AddValue ("idleTxPowerDbm", "Effective tx power for idle mode (dBm)", idleTxPowerDbm);
  cmd.AddValue ("pIdleWatts", "Illustrative CF-AP power draw while idle (W)", pIdleWatts);
  cmd.AddValue ("pCellularWatts", "Illustrative CF-AP power draw in cellular mode (W)", pCellularWatts);
  cmd.AddValue ("pCellFreeWatts", "Illustrative CF-AP power draw in cell-free mode (W)", pCellFreeWatts);
  cmd.AddValue ("pMbsWatts", "Illustrative MBS power draw, always on (W)", pMbsWatts);
  cmd.AddValue ("jsonOut", "Path to write the machine-readable JSON summary", jsonOut);
  cmd.AddValue ("quiet", "Suppress console output and skip CSV/flowmon/netanim writes (fast RL loop mode)",
                quiet);
  cmd.Parse (argc, argv);
  g_quiet = quiet;
  if (quiet) { enableNetAnim = false; }

  std::vector<int> apModes = ParseIntList (apModesStr, numCfAps, 1);   // default: all cellular
  std::vector<int> activeUes = ParseIntList (activeUesStr, numUes, 1); // default: all active

  RngSeedManager::SetSeed (1);
  RngSeedManager::SetRun (rngRun);

  double rInner = rRatio * macroRadius;

  // -------------------------------------------------------------------
  // Nodes
  // -------------------------------------------------------------------
  NodeContainer mbsNode; mbsNode.Create (1);
  NodeContainer cfApNodes; cfApNodes.Create (numCfAps);
  NodeContainer ueNodes; ueNodes.Create (numUes);
  NodeContainer cloudNode; cloudNode.Create (1);

  NodeContainer apNodes; // MBS + CF-APs, used for the shared wifi/backbone setup
  apNodes.Add (mbsNode);
  apNodes.Add (cfApNodes);

  // -------------------------------------------------------------------
  // Positions: MBS at the origin, CF-APs uniformly in the annulus
  // [rInner, macroRadius], UEs uniformly inside the disc of radius
  // macroRadius (uniform in AREA, i.e. radius ~ sqrt(U)).
  // -------------------------------------------------------------------
  Ptr<ListPositionAllocator> apPos = CreateObject<ListPositionAllocator> ();
  apPos->Add (Vector (0.0, 0.0, 20.0)); // MBS: taller mast

  Ptr<UniformRandomVariable> angleRv = CreateObject<UniformRandomVariable> ();
  angleRv->SetAttribute ("Min", DoubleValue (0.0));
  angleRv->SetAttribute ("Max", DoubleValue (2 * M_PI));
  Ptr<UniformRandomVariable> radiusRv = CreateObject<UniformRandomVariable> ();

  std::vector<Vector> cfApPositions;
  for (uint32_t i = 0; i < numCfAps; ++i)
    {
      double theta = angleRv->GetValue ();
      // uniform-in-area sampling within the annulus [rInner, R]
      double u = radiusRv->GetValue (0.0, 1.0);
      double rad = std::sqrt (u * (macroRadius * macroRadius - rInner * rInner) + rInner * rInner);
      double x = rad * std::cos (theta);
      double y = rad * std::sin (theta);
      cfApPositions.push_back (Vector (x, y, 10.0)); // CF-APs: shorter mast
      apPos->Add (Vector (x, y, 10.0));
    }

  MobilityHelper apMobility;
  apMobility.SetPositionAllocator (apPos);
  apMobility.SetMobilityModel ("ns3::ConstantPositionMobilityModel");
  apMobility.Install (apNodes);

  Ptr<ListPositionAllocator> uePos = CreateObject<ListPositionAllocator> ();
  std::vector<Vector> uePositions;
  for (uint32_t i = 0; i < numUes; ++i)
    {
      double theta = angleRv->GetValue ();
      double u = radiusRv->GetValue (0.0, 1.0);
      double rad = macroRadius * std::sqrt (u); // uniform over the disc area
      double x = rad * std::cos (theta);
      double y = rad * std::sin (theta);
      uePositions.push_back (Vector (x, y, 1.5));
      uePos->Add (Vector (x, y, 1.5));
    }
  MobilityHelper ueMobility;
  ueMobility.SetPositionAllocator (uePos);
  ueMobility.SetMobilityModel ("ns3::ConstantPositionMobilityModel");
  ueMobility.Install (ueNodes);

  Ptr<ListPositionAllocator> cloudPos = CreateObject<ListPositionAllocator> ();
  cloudPos->Add (Vector (macroRadius + 200.0, 0.0, 0.0));
  MobilityHelper cloudMobility;
  cloudMobility.SetPositionAllocator (cloudPos);
  cloudMobility.SetMobilityModel ("ns3::ConstantPositionMobilityModel");
  cloudMobility.Install (cloudNode);

  // -------------------------------------------------------------------
  // Shared wifi channel: MBS and all CF-APs beacon the SAME SSID on the
  // same channel, so that each UE's real 802.11 active-scan procedure
  // associates it with whichever AP gives it the best signal -- this is
  // the physical-layer realization of the paper's "assign UE to the
  // best-SNR master AP" rule.  MBS and CF-APs differ in tx power and
  // (illustratively) antenna count, matching "MBS: strong tx power /
  // CF-AP: weaker tx power" from the paper.
  // -------------------------------------------------------------------
  YansWifiChannelHelper channel; // NOT Default() -- Default() already installs its own
                                  // loss model, and chaining AddPropagationLoss() on top
                                  // of it silently *adds* a second loss term, roughly
                                  // doubling total path loss and starving every link.
  channel.SetPropagationDelay ("ns3::ConstantSpeedPropagationDelayModel");
  channel.AddPropagationLoss ("ns3::LogDistancePropagationLossModel",
                               "Exponent", DoubleValue (3.0),
                               "ReferenceDistance", DoubleValue (1.0),
                               "ReferenceLoss", DoubleValue (40.0));
  Ptr<YansWifiChannel> wifiChannel = channel.Create ();

  WifiHelper wifi;
  wifi.SetStandard (WIFI_STANDARD_80211n);
  wifi.SetRemoteStationManager ("ns3::MinstrelHtWifiManager");

  WifiMacHelper mac;
  Ssid ssid = Ssid ("iccn-net");

  NetDeviceContainer mbsWifiDev, cfApWifiDevs, ueWifiDevs;

  // ---- MBS wifi AP ----
  {
    YansWifiPhyHelper phy;
    phy.SetChannel (wifiChannel);
    phy.Set ("TxPowerStart", DoubleValue (mbsTxPowerDbm));
    phy.Set ("TxPowerEnd", DoubleValue (mbsTxPowerDbm));
    phy.Set ("TxGain", DoubleValue (antennaGainDb));
    phy.Set ("RxGain", DoubleValue (antennaGainDb));
    phy.Set ("Antennas", UintegerValue (mbsAntennas));
    phy.Set ("MaxSupportedTxSpatialStreams", UintegerValue (1));
    phy.Set ("MaxSupportedRxSpatialStreams", UintegerValue (1));
    if (enablePcap) phy.SetPcapDataLinkType (WifiPhyHelper::DLT_IEEE802_11_RADIO);
    mac.SetType ("ns3::ApWifiMac", "Ssid", SsidValue (ssid));
    mbsWifiDev = wifi.Install (phy, mac, mbsNode);
    if (enablePcap) phy.EnablePcap ("iccn-mbs", mbsWifiDev);
  }

  // ---- CF-AP wifi APs (tx power depends on this interval's KDN-assigned mode) ----
  for (uint32_t i = 0; i < numCfAps; ++i)
    {
      double txPowerDbm;
      switch (apModes[i])
        {
        case 0: txPowerDbm = idleTxPowerDbm; break;                        // idle
        case 2: txPowerDbm = cfApTxPowerDbm + cellFreeBoostDb; break;      // cell-free
        default: txPowerDbm = cfApTxPowerDbm; break;                       // cellular
        }
      YansWifiPhyHelper phy;
      phy.SetChannel (wifiChannel);
      phy.Set ("TxPowerStart", DoubleValue (txPowerDbm));
      phy.Set ("TxPowerEnd", DoubleValue (txPowerDbm));
      phy.Set ("TxGain", DoubleValue (antennaGainDb));
      phy.Set ("RxGain", DoubleValue (antennaGainDb));
      phy.Set ("Antennas", UintegerValue (cfApAntennas));
      phy.Set ("MaxSupportedTxSpatialStreams", UintegerValue (1));
      phy.Set ("MaxSupportedRxSpatialStreams", UintegerValue (1));
      mac.SetType ("ns3::ApWifiMac", "Ssid", SsidValue (ssid));
      NetDeviceContainer dev = wifi.Install (phy, mac, cfApNodes.Get (i));
      cfApWifiDevs.Add (dev);
    }

  // ---- UE wifi STAs (active scanning => real best-AP association) ----
  {
    YansWifiPhyHelper phy;
    phy.SetChannel (wifiChannel);
    phy.Set ("TxPowerStart", DoubleValue (ueTxPowerDbm));
    phy.Set ("TxPowerEnd", DoubleValue (ueTxPowerDbm));
    mac.SetType ("ns3::StaWifiMac",
                 "Ssid", SsidValue (ssid),
                 "ActiveProbing", BooleanValue (true));
    ueWifiDevs = wifi.Install (phy, mac, ueNodes);
  }

  // Build the MAC-address -> human-readable-name map for association logging
  g_apAddrToName[Mac48Address::ConvertFrom (mbsWifiDev.Get (0)->GetAddress ())] = "MBS";
  for (uint32_t i = 0; i < numCfAps; ++i)
    {
      g_apAddrToName[Mac48Address::ConvertFrom (cfApWifiDevs.Get (i)->GetAddress ())] =
          "CF-AP-" + std::to_string (i);
    }
  Config::Connect ("/NodeList/*/DeviceList/*/$ns3::WifiNetDevice/Mac/$ns3::StaWifiMac/Assoc",
                    MakeCallback (&AssocTrace));

  // -------------------------------------------------------------------
  // Fronthaul: a CSMA backbone links MBS and all CF-APs. At each AP node
  // the wifi-AP device and the csma (fronthaul) device are bridged at
  // L2 -- CF-APs act as transparent forwarding points to/through the
  // MBS, matching the paper's "hierarchical management" design where
  // CF-APs need only a short fronthaul link to a nearby MBS.
  // -------------------------------------------------------------------
  CsmaHelper csma;
  csma.SetChannelAttribute ("DataRate", StringValue ("1Gbps"));
  csma.SetChannelAttribute ("Delay", TimeValue (MicroSeconds (10)));
  NetDeviceContainer backboneDevs = csma.Install (apNodes); // [0]=MBS, [1..L]=CF-APs

  BridgeHelper bridge;
  NetDeviceContainer mbsBridgeDev =
      bridge.Install (mbsNode.Get (0),
                       NetDeviceContainer (mbsWifiDev.Get (0), backboneDevs.Get (0)));
  for (uint32_t i = 0; i < numCfAps; ++i)
    {
      bridge.Install (cfApNodes.Get (i),
                       NetDeviceContainer (cfApWifiDevs.Get (i), backboneDevs.Get (i + 1)));
      // CF-APs are pure L2 forwarders: no IP address needed on them.
    }

  // -------------------------------------------------------------------
  // Backhaul: point-to-point link from MBS to the Cloud.
  // -------------------------------------------------------------------
  PointToPointHelper p2p;
  p2p.SetDeviceAttribute ("DataRate", StringValue ("1Gbps"));
  p2p.SetChannelAttribute ("Delay", TimeValue (MilliSeconds (2)));
  NetDeviceContainer backhaulDevs = p2p.Install (mbsNode.Get (0), cloudNode.Get (0));

  // -------------------------------------------------------------------
  // Internet stack + addressing.
  //   Subnet A (10.1.1.0/24): the flat fronthaul/radio LAN -- MBS bridge
  //                           interface + all UE wifi STA interfaces.
  //   Subnet B (10.1.2.0/24): MBS <-> Cloud backhaul link.
  // CF-APs get no internet stack: they are transparent L2 bridges.
  // -------------------------------------------------------------------
  InternetStackHelper internet;
  internet.Install (mbsNode);
  internet.Install (ueNodes);
  internet.Install (cloudNode);

  Ipv4AddressHelper ipv4;
  ipv4.SetBase ("10.1.1.0", "255.255.255.0");
  Ipv4InterfaceContainer ueIfaces = ipv4.Assign (ueWifiDevs);
  Ipv4InterfaceContainer mbsBridgeIface = ipv4.Assign (mbsBridgeDev);

  ipv4.SetBase ("10.1.2.0", "255.255.255.0");
  Ipv4InterfaceContainer backhaulIfaces = ipv4.Assign (backhaulDevs);

  // NOTE: we deliberately do NOT use Ipv4GlobalRoutingHelper here.
  // Its automatic route computation walks the L2 topology and (correctly)
  // flags a redundant path: MBS and every CF-AP are connected both by the
  // CSMA fronthaul bus *and* indirectly by sharing one wifi channel object
  // (needed so UEs can really scan/associate with the best AP). Real
  // Ethernet switches would run STP to tame that redundancy; ns-3's
  // BridgeNetDevice does not. Since our topology only ever needs two hops
  // (UE -> MBS-bridge -> Cloud), plain static default routes are simpler,
  // avoid the false-positive loop abort, and are exactly what a real flat
  // access LAN behind a single gateway would use.
  Ipv4StaticRoutingHelper staticRouting;
  for (uint32_t i = 0; i < numUes; ++i)
    {
      Ptr<Ipv4> ueIpv4 = ueNodes.Get (i)->GetObject<Ipv4> ();
      Ptr<Ipv4StaticRouting> ueRouting = staticRouting.GetStaticRouting (ueIpv4);
      ueRouting->SetDefaultRoute (mbsBridgeIface.GetAddress (0), 1);
    }
  {
    Ptr<Ipv4> cloudIpv4 = cloudNode.Get (0)->GetObject<Ipv4> ();
    Ptr<Ipv4StaticRouting> cloudRouting = staticRouting.GetStaticRouting (cloudIpv4);
    cloudRouting->SetDefaultRoute (backhaulIfaces.GetAddress (0), 1);
  }
  // MBS needs no extra routes: both 10.1.1.0/24 (bridge) and 10.1.2.0/24
  // (backhaul) are directly-connected interfaces, so the automatically
  // installed local routes already cover forwarding both ways.

  // -------------------------------------------------------------------
  // Traffic: every UE uplinks CBR/UDP traffic to the Cloud node.
  // -------------------------------------------------------------------
  uint16_t port = 5000;
  PacketSinkHelper sinkHelper ("ns3::UdpSocketFactory",
                                InetSocketAddress (Ipv4Address::GetAny (), port));
  ApplicationContainer sinkApp = sinkHelper.Install (cloudNode.Get (0));
  sinkApp.Start (Seconds (0.0));
  sinkApp.Stop (Seconds (simTime));

  Ipv4Address cloudAddr = backhaulIfaces.GetAddress (1);
  Ptr<UniformRandomVariable> startJitter = CreateObject<UniformRandomVariable> ();
  ApplicationContainer ueApps;
  for (uint32_t i = 0; i < numUes; ++i)
    {
      if (!activeUes[i])
        {
          continue; // this UE generates no traffic this control interval
        }
      OnOffHelper onoff ("ns3::UdpSocketFactory", InetSocketAddress (cloudAddr, port));
      onoff.SetAttribute ("DataRate", StringValue ("2Mbps"));
      onoff.SetAttribute ("PacketSize", UintegerValue (1024));
      onoff.SetAttribute ("OnTime", StringValue ("ns3::ConstantRandomVariable[Constant=1]"));
      onoff.SetAttribute ("OffTime", StringValue ("ns3::ConstantRandomVariable[Constant=0]"));
      ApplicationContainer a = onoff.Install (ueNodes.Get (i));
      double jitter = startJitter->GetValue (0.0, 0.2);
      a.Start (Seconds (1.0 + jitter));
      a.Stop (Seconds (simTime));
      ueApps.Add (a);
    }

  // -------------------------------------------------------------------
  // FlowMonitor
  // -------------------------------------------------------------------
  FlowMonitorHelper flowmonHelper;
  Ptr<FlowMonitor> monitor = flowmonHelper.InstallAll ();

  // -------------------------------------------------------------------
  // NetAnim
  // -------------------------------------------------------------------
  AnimationInterface *anim = nullptr;
  if (enableNetAnim)
    {
      anim = new AnimationInterface ("iccn-netanim.xml");
      anim->UpdateNodeDescription (mbsNode.Get (0), "MBS");
      anim->UpdateNodeColor (mbsNode.Get (0), 220, 30, 30);
      anim->UpdateNodeSize (mbsNode.Get (0)->GetId (), 25, 25);
      for (uint32_t i = 0; i < numCfAps; ++i)
        {
          anim->UpdateNodeDescription (cfApNodes.Get (i), "CF-AP-" + std::to_string (i));
          anim->UpdateNodeColor (cfApNodes.Get (i), 30, 90, 220);
          anim->UpdateNodeSize (cfApNodes.Get (i)->GetId (), 15, 15);
        }
      for (uint32_t i = 0; i < numUes; ++i)
        {
          anim->UpdateNodeDescription (ueNodes.Get (i), "UE-" + std::to_string (i));
          anim->UpdateNodeColor (ueNodes.Get (i), 40, 180, 90);
          anim->UpdateNodeSize (ueNodes.Get (i)->GetId (), 8, 8);
        }
      anim->UpdateNodeDescription (cloudNode.Get (0), "Cloud");
      anim->UpdateNodeColor (cloudNode.Get (0), 120, 120, 120);
      anim->EnablePacketMetadata (false);
    }

  Simulator::Stop (Seconds (simTime + 0.5));
  Simulator::Run ();

  // -------------------------------------------------------------------
  // Results
  // -------------------------------------------------------------------
  monitor->CheckForLostPackets ();
  Ptr<Ipv4FlowClassifier> classifier =
      DynamicCast<Ipv4FlowClassifier> (flowmonHelper.GetClassifier ());
  FlowMonitor::FlowStatsContainer stats = monitor->GetFlowStats ();

  double totalRxBytes = 0.0;
  double totalThroughputKbps = 0.0;
  std::map<std::string, uint32_t> apServedCount;
  std::vector<std::string> ueAssocName (numUes, "NONE");
  for (uint32_t i = 0; i < numUes; ++i)
    {
      std::string apName = g_ueAssoc.count (ueNodes.Get (i)->GetId ())
                                ? g_ueAssoc[ueNodes.Get (i)->GetId ()]
                                : "NOT ASSOCIATED";
      ueAssocName[i] = apName;
      apServedCount[apName]++;
    }

  // Map each UE's wifi IP address back to its UE index, so per-flow
  // FlowMonitor stats (keyed by 5-tuple) can be attributed to a UE id --
  // needed so the RL loop can check each UE's throughput against its own
  // QoS requirement.
  std::map<std::string, uint32_t> ipToUeIndex;
  for (uint32_t i = 0; i < numUes; ++i)
    {
      std::ostringstream oss;
      ueIfaces.GetAddress (i).Print (oss);
      ipToUeIndex[oss.str ()] = i;
    }
  std::vector<double> ueThroughputKbps (numUes, 0.0);

  for (auto const &flow : stats)
    {
      Ipv4FlowClassifier::FiveTuple t = classifier->FindFlow (flow.first);
      double duration = (flow.second.timeLastRxPacket - flow.second.timeFirstTxPacket).GetSeconds ();
      double thrKbps = duration > 0 ? (flow.second.rxBytes * 8.0 / duration / 1000.0) : 0.0;
      totalRxBytes += flow.second.rxBytes;
      totalThroughputKbps += thrKbps;
      std::ostringstream srcOss;
      t.sourceAddress.Print (srcOss);
      auto it = ipToUeIndex.find (srcOss.str ());
      if (it != ipToUeIndex.end ())
        {
          ueThroughputKbps[it->second] += thrKbps;
        }
    }

  // -------------------------------------------------------------------
  // Energy accounting (illustrative, not calibrated to real hardware --
  // exists purely to give the RL reward an energy signal to trade off
  // against QoS, matching the spirit of the paper's E(D) in Eq. (1)).
  // -------------------------------------------------------------------
  double totalEnergyWatts = pMbsWatts;
  for (uint32_t i = 0; i < numCfAps; ++i)
    {
      switch (apModes[i])
        {
        case 0: totalEnergyWatts += pIdleWatts; break;
        case 2: totalEnergyWatts += pCellFreeWatts; break;
        default: totalEnergyWatts += pCellularWatts; break;
        }
    }

  if (!quiet)
    {
      std::cout << "\n================ ICCN Topology Simulation Summary ================\n";
      std::cout << "Macro cell radius R      : " << macroRadius << " m\n";
      std::cout << "CF-AP annulus [r,R]      : [" << rInner << ", " << macroRadius << "] m (r/R="
                << rRatio << ")\n";
      std::cout << "MBS antennas (M)         : " << mbsAntennas << ", tx power " << mbsTxPowerDbm
                << " dBm\n";
      std::cout << "CF-APs (L)               : " << numCfAps << ", each N=" << cfApAntennas
                << " antennas, tx power " << cfApTxPowerDbm << " dBm\n";
      std::cout << "UEs (K)                  : " << numUes << "\n";
      std::cout << "--------------------------------------------------------------------\n";
      for (auto const &kv : apServedCount)
        {
          std::cout << "  " << kv.first << " serves " << kv.second << " UE(s)\n";
        }
      std::cout << "--------------------------------------------------------------------\n";
      for (auto const &flow : stats)
        {
          Ipv4FlowClassifier::FiveTuple t = classifier->FindFlow (flow.first);
          double duration =
              (flow.second.timeLastRxPacket - flow.second.timeFirstTxPacket).GetSeconds ();
          double thrKbps = duration > 0 ? (flow.second.rxBytes * 8.0 / duration / 1000.0) : 0.0;
          std::cout << "Flow " << t.sourceAddress << " -> " << t.destinationAddress
                    << " | Tx=" << flow.second.txPackets << " Rx=" << flow.second.rxPackets
                    << " Lost=" << flow.second.lostPackets << " | Throughput=" << thrKbps << " kbps"
                    << " | MeanDelay="
                    << (flow.second.rxPackets > 0
                            ? flow.second.delaySum.GetSeconds () / flow.second.rxPackets * 1000
                            : 0.0)
                    << " ms\n";
        }
      std::cout << "--------------------------------------------------------------------\n";
      std::cout << "TOTAL aggregate throughput to cloud: " << totalThroughputKbps << " kbps ("
                << totalThroughputKbps / 1000.0 << " Mbps)\n";
      std::cout << "TOTAL network power draw (illustrative): " << totalEnergyWatts << " W\n";
      std::cout << "======================================================================\n";

      monitor->SerializeToXmlFile ("iccn-topology.flowmon", true, true);
    }

  // -------------------------------------------------------------------
  // Machine-readable JSON summary for the KDN/RL loop (kdn/iccn_env.py).
  // Hand-rolled writer (fixed, simple structure -- no JSON library dep).
  // -------------------------------------------------------------------
  std::ofstream json (jsonOut);
  json << "{\n";
  json << "  \"numCfAps\": " << numCfAps << ",\n";
  json << "  \"numUes\": " << numUes << ",\n";
  json << "  \"totalEnergyWatts\": " << totalEnergyWatts << ",\n";
  json << "  \"aggregateThroughputKbps\": " << totalThroughputKbps << ",\n";
  json << "  \"apModes\": [";
  for (uint32_t i = 0; i < numCfAps; ++i) { json << apModes[i] << (i + 1 < numCfAps ? "," : ""); }
  json << "],\n";
  json << "  \"ues\": [\n";
  for (uint32_t i = 0; i < numUes; ++i)
    {
      json << "    {\"id\": " << i
           << ", \"active\": " << (activeUes[i] ? "true" : "false")
           << ", \"assoc\": \"" << ueAssocName[i] << "\""
           << ", \"throughputKbps\": " << ueThroughputKbps[i]
           << ", \"x\": " << uePositions[i].x
           << ", \"y\": " << uePositions[i].y
           << "}" << (i + 1 < numUes ? "," : "") << "\n";
    }
  json << "  ],\n";
  json << "  \"cfAps\": [\n";
  for (uint32_t i = 0; i < numCfAps; ++i)
    {
      json << "    {\"id\": " << i
           << ", \"mode\": " << apModes[i]
           << ", \"x\": " << cfApPositions[i].x
           << ", \"y\": " << cfApPositions[i].y
           << "}" << (i + 1 < numCfAps ? "," : "") << "\n";
    }
  json << "  ]\n";
  json << "}\n";
  json.close ();

  // -------------------------------------------------------------------
  // Dump positions + association + per-UE throughput to CSV for the
  // companion Python plotting script (plot_topology.py). Skipped in
  // quiet/RL-loop mode to avoid needless disk I/O on every control step.
  // -------------------------------------------------------------------
  if (!quiet)
    {
  std::ofstream csv ("iccn-topology-positions.csv");
  csv << "type,id,x,y,assoc\n";
  csv << "MBS,0,0,0,\n";
  for (uint32_t i = 0; i < numCfAps; ++i)
    {
      csv << "CF-AP," << i << "," << cfApPositions[i].x << "," << cfApPositions[i].y << ",\n";
    }
  for (uint32_t i = 0; i < numUes; ++i)
    {
      std::string apName = g_ueAssoc.count (ueNodes.Get (i)->GetId ())
                                ? g_ueAssoc[ueNodes.Get (i)->GetId ()]
                                : "NONE";
      csv << "UE," << i << "," << uePositions[i].x << "," << uePositions[i].y << "," << apName
          << "\n";
    }
  csv << "META,0," << macroRadius << "," << rInner << ",\n";
  csv.close ();
    }

  if (anim) delete anim;
  Simulator::Destroy ();
  return 0;
}
