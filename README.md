# Decentralized Swarm Reconnaissance in Disaster Zones (Rust + Zenoh + Gazebo)

An autonomous, self-organizing multi-UAV reconnaissance system written in **Rust**, using **Eclipse Zenoh** for decentralized peer-to-peer swarm communication and **Gazebo Harmonic (`gz sim`)** for 3D physics & sensor simulation in collapsed structures and obstacle-rich disaster zones.

---

## Architecture Overview

Drones operate with **zero central controller**:
1. **Divide & Conquer (Voronoi Partitioning with Kinematic Momentum):** Each drone dynamically partitions unexplored cells based on proximity and aligns target centroids with its current velocity heading to avoid energy-wasting oscillations.
2. **Invisible Shields (Artificial Potential Fields + Wall Sliding):** Uses exact 2D Euclidean Distance Transform (`OccupancyGrid`) gradients to push drones away from walls/rubble and apply tangential sliding vectors along obstacles.
3. **Peer-to-Peer Swarm Mesh (Eclipse Zenoh):** Each UAV runs an independent `ZenohDronePeer` session (`swarm/drones/{id}/{state,coverage,fault,map}`) to share kinematics, exchange sensor coverage & compact explored-map bitsets, and detect peer failures via fault notices or heartbeat timeouts.
4. **3D Physics & Sensor Environment (Gazebo Harmonic):** Exports a 1:1 `100m × 100m` SDF world (`gazebo/worlds/disaster_zone.sdf`) and quadrotor UAV model (`gazebo/models/recon_drone/`) with `VelocityControl`, `PosePublisher`, and 360° `gpu_lidar`.

---

## Project Layout

```text
minor-project/
├── Cargo.toml                  # Rust crate manifest (zenoh 1.10.1, serde, serde_json)
├── src/
│   ├── lib.rs                  # Library root
│   ├── main.rs                 # Unified CLI (sim, zenoh-swarm, node, benchmark, export-sdf, gazebo)
│   ├── drone.rs                # Vec2 kinematics, drag, acceleration/velocity clamping, failure
│   ├── environment.rs          # OccupancyGrid, exact 2D EDT & gradients, disaster zone layout
│   ├── planner.rs              # VoronoiGlobalPlanner, SafetyEngineAPF, SwarmController
│   ├── simulation.rs           # Unified simulation loop & fault injection
│   ├── visualizer.rs           # Pure-Rust GIF89a rasterizer & LZW encoder
│   ├── benchmark.rs            # Swarm vs Lawnmower comparison + pure-Rust SVG chart generator
│   ├── zenoh_net.rs            # Decentralized Zenoh peer sessions, map gossip & fault detection
│   └── gazebo.rs               # Gazebo Harmonic SDF generator & gz-topic runtime bridge
├── tests/
│   └── swarm_tests.rs          # Integration tests (EDT, fault tolerance, SDF, Zenoh peer merge)
├── gazebo/
│   ├── launch_gazebo.sh        # Launches Gazebo Harmonic + Rust/Zenoh swarm controller
│   ├── worlds/disaster_zone.sdf
│   └── models/recon_drone/
│       ├── model.config
│       └── model.sdf
├── swarm_reconnaissance.gif    # Animated mission replay rendered by Rust
└── benchmark_comparison.svg    # Quantitative comparison chart rendered by Rust
```

---

## Quickstart

### 1. Build & Test
```bash
cargo test --offline
cargo build --offline --release
```

### 2. Render Animated Simulation GIF (Pure Rust)
```bash
./target/release/swarm_recon sim --drones 4 --steps 120 --fail-step 45 --output swarm_reconnaissance.gif
```

### 3. Run Decentralized Zenoh Multi-Peer Swarm
Each drone opens its own `zenoh::Session`, shares states/coverage over `swarm/drones/*`, and dynamically re-partitions when Drone #2 fails at step 45:
```bash
./target/release/swarm_recon zenoh-swarm --drones 4 --steps 200 --target 0.85 --fail-step 45 --fail-id 2
```

Or launch individual drone peer processes across separate terminals:
```bash
# Terminal 1 (listener peer)
./target/release/swarm_recon node --id 1 --listen tcp/127.0.0.1:7447
# Terminal 2..4 (connecting peers)
./target/release/swarm_recon node --id 2 --connect tcp/127.0.0.1:7447
./target/release/swarm_recon node --id 3 --connect tcp/127.0.0.1:7447
./target/release/swarm_recon node --id 4 --connect tcp/127.0.0.1:7447
```

### 4. Run Swarm vs. Lawnmower Benchmark
```bash
./target/release/swarm_recon benchmark --steps 200 --target 0.85 --output benchmark_comparison.svg
```

| Performance Metric | Decentralized Swarm (Rust) | Traditional Lawnmower Sweep |
| :--- | :--- | :--- |
| **85% Target Reach Speed** | **197 steps** (Target Reached) | **FAILED** (Blocked by Debris) |
| **Final Area Explored (200 steps)** | **85.3%** | 63.9% |
| **Wall Collisions / Stalls** | **7 events** | 22 events |
| **Obstacle Traversal** | APF Sliding & Repulsive Shield | Rigid Trajectory Reversal |

### 5. Gazebo Harmonic Simulation
Export/refresh the synchronized SDF world & quadrotor models:
```bash
./target/release/swarm_recon export-sdf --drones 4
```

Preview the Zenoh + Gazebo `/model/drone_k/cmd_vel` bridge offline (even without Gazebo installed):
```bash
./target/release/swarm_recon gazebo --dry-run --drones 4 --steps 150 --fail-step 50
```

Launch full 3D Gazebo Harmonic simulation (requires `gz-harmonic` installed, e.g. `sudo apt install gz-harmonic` on Ubuntu 24.04 / Linux Mint 22+):
```bash
./gazebo/launch_gazebo.sh
```
