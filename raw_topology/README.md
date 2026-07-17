# ICCN Topology Simulation (ns-3)

This is a working ns-3 simulation of the topology proposed in:

> Y. Zhang, Q. Hu, M. Peng, Y. Liu, G. Zhang, T. Jiang, "Interdependent
> Cell-Free and Cellular Networks: Thinking the Role of Cell-Free
> Architecture for 6G," *IEEE Network*, Sep/Oct 2024.

It reproduces the **Level‑1 "AP Deployment"** scenario from the paper
(Fig. 2 / Fig. 3): a macro cell of radius `R` with an `M`-antenna MBS at
its center, `L` CF-APs (each with `N` antennas) scattered at random in the
annulus `[r, R]`, and `K` UEs scattered uniformly over the whole cell.
Every UE associates with whichever AP gives it the strongest signal —
here that's not a hand-computed SNR table, it's **real ns-3 802.11 active
scanning**, so the association pattern you see is a genuine simulation
result, not an assumption baked into the script.

## Files

| File | What it is |
|---|---|
| `iccn-topology.cc` | The ns-3 C++ simulation (single file, heavily commented) |
| `iccn-topology` | Compiled binary (built against ns-3.41, Ubuntu package) |
| `plot_topology.py` | Draws a Fig.2-style picture from the simulation's CSV output |
| `iccn-topology.png` | Example output of the plot for the default parameters |
| `iccn-topology-positions.csv` | Positions + real AP association from the last run |
| `iccn-topology.flowmon` | Per-flow throughput/delay/loss (ns-3 FlowMonitor XML) |
| `iccn-netanim.xml` | Animation file, open with the NetAnim GUI if you have it |

## What the script actually models

- **MBS** at the origin — strong tx power (30 dBm default), more
  antennas (illustrative diversity gain), tall mast (z = 20 m).
- **CF-APs** — `L` of them, placed uniformly *by area* in the annulus
  `[r, R]` around the MBS (`r = rRatio * R`), weaker tx power (18 dBm
  default), fewer antennas, shorter mast (z = 10 m).
- **UEs** — `K` of them, placed uniformly *by area* over the whole disc
  of radius `R`.
- **Association** — MBS and every CF-AP beacon the *same* SSID on the
  *same* wifi channel. Each UE does a real active scan and associates
  with the AP that wins on signal strength — a direct physical-layer
  stand-in for the paper's "assign the UE to the best-SNR master AP"
  rule (Fig. 2's association description).
- **Fronthaul** — a wired CSMA backbone bridges every CF-AP's wifi-AP
  radio straight through to the MBS at layer 2 (CF-APs are transparent
  forwarding points — no IP address, no routing decision of their own —
  matching the paper's "hierarchical management" design where only a
  short fronthaul hop is needed per CF-AP).
- **Backhaul** — a point-to-point link from the MBS to a `Cloud` node.
- **Traffic** — every UE uplinks CBR/UDP to the cloud; ns-3's
  FlowMonitor measures per-UE throughput, delay and loss.

### A note on scale (WiFi PHY vs. the paper's cellular numbers)

The paper's own numbers (1950/3750 MHz carriers, R on the order of
hundreds of meters) describe an actual cellular/massive-MIMO PHY, which
is a very different physical layer from what's simulated here. Rather
than reach for ns-3's LTE module (which would bury the AP-deployment
topology under scheduler/CQI machinery that isn't the point of this
script), this uses an 802.11n PHY as a stand-in radio for both the MBS
and the CF-APs, which is realistic to maybe 100–200 m of range even
with extra tx power/gain. `macroRadius` therefore defaults to 150 m —
picked so every link in the topology is actually closeable — not to
match the paper's literal cellular-scale figures. Everything else
(antenna counts, tx-power asymmetry, deployment geometry, association
rule, fronthaul/backhaul hierarchy) follows the paper directly, and
every parameter is exposed on the command line if you want to push the
scale further (you'll need to raise tx power/gain or shrink the
propagation-loss exponent to keep links closing).

## Building

### Option A — this environment (ns-3 installed via apt as shared libraries)

```bash
g++ -std=c++17 -O2 \
  $(pkg-config --cflags ns3-core ns3-network ns3-mobility ns3-wifi ns3-csma \
                ns3-bridge ns3-point-to-point ns3-internet ns3-applications \
                ns3-flow-monitor ns3-netanim) \
  iccn-topology.cc -o iccn-topology \
  $(pkg-config --libs ns3-core ns3-network ns3-mobility ns3-wifi ns3-csma \
                ns3-bridge ns3-point-to-point ns3-internet ns3-applications \
                ns3-flow-monitor ns3-netanim)
```

(Requires `apt-get install ns3 libns3-dev libxml2-dev libsqlite3-dev libgsl-dev`.)

### Option B — your own ns-3 source tree (the workflow in the ns-3 tutorial you shared)

Drop the file into `scratch/` in a normal ns-3.38+/3.41 source checkout
and build/run it the standard tutorial way:

```bash
cp iccn-topology.cc <ns-3-dir>/scratch/
cd <ns-3-dir>
./ns3 build
./ns3 run "scratch/iccn-topology --numCfAps=8 --numUes=24"
```

## Running

```bash
./iccn-topology --numCfAps=8 --numUes=24 --simTime=10
```

Useful parameters (all optional, see `--PrintHelp` for the full list):

| Parameter | Meaning | Default |
|---|---|---|
| `macroRadius` | Macro cell radius `R` (m) | 150 |
| `rRatio` | CF-AP inner deployment radius as `r/R` | 0.45 |
| `numCfAps` | Number of CF-APs (`L`) | 8 |
| `numUes` | Number of UEs (`K`) | 24 |
| `mbsAntennas` | MBS antenna count (`M`, illustrative) | 4 |
| `cfApAntennas` | CF-AP antenna count (`N`, illustrative) | 2 |
| `mbsTxPowerDbm` | MBS tx power (dBm) | 30 |
| `cfApTxPowerDbm` | CF-AP tx power (dBm) | 18 |
| `antennaGainDb` | Extra tx/rx gain on AP radios (dB) | 5 |
| `simTime` | Simulation duration (s) | 10 |
| `rngRun` | RNG run number — change for a different random deployment | 1 |
| `enablePcap` | Dump pcap traces for the MBS's wifi device | false |
| `enableNetAnim` | Write `iccn-netanim.xml` | true |

Every run overwrites `iccn-topology-positions.csv`, `iccn-topology.flowmon`
and `iccn-netanim.xml`.

## Visualizing the topology

```bash
python3 plot_topology.py                      # reads iccn-topology-positions.csv
python3 plot_topology.py my.csv my_plot.png   # custom paths
```

This draws the macro cell boundary, the CF-AP deployment annulus, the
MBS, every CF-AP, and every UE colored by the AP it *actually*
associated with in the simulation — the direct visual analogue of the
paper's Fig. 2.

## Extending toward Level 2 / Level 3 of the paper

This script only implements **Level 1 (AP deployment / commensalism)**.
If you want to push further:

- **Level 2 (mutualism / downlink beamforming)**: put the MBS and
  CF-APs on the *same* frequency band and add real cooperative
  precoding — this needs ns-3's `spectrum` module (for an
  interference-aware PHY) rather than Yans/802.11, since 802.11 doesn't
  model joint precoding across APs.
- **Level 3 (holism / AP mode control)**: add a periodic control loop
  (a scheduled `Simulator::Schedule` callback) that toggles each CF-AP
  between "cellular", "cell-free", and "idle" roles based on the
  traffic/association state gathered every few seconds, and log energy
  vs. throughput trade-offs the way the paper's Fig. 5 does.

Both are substantially bigger undertakings than this topology script —
happy to help scope either one if useful.
