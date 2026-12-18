//! Decentralized peer-to-peer drone communication over Eclipse Zenoh.
//!
//! Key expressions:
//! - `swarm/drones/{id}/state`    -> `DroneStateMsg` (position, velocity, status, step)
//! - `swarm/drones/{id}/coverage` -> `CoveragePatchMsg` (sensor pose & newly explored cells)
//! - `swarm/drones/{id}/fault`    -> `FaultMsg` (explicit crash/shutdown notice)

use std::collections::HashMap;
use std::io;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use zenoh::Wait;

use crate::drone::{Drone, Vec2};
use crate::environment::{CellType, OccupancyGrid};
use crate::planner::{SafetyEngineAPF, VoronoiGlobalPlanner};
use crate::simulation::{default_spawn_positions, DRONE_PALETTE};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DroneStateMsg {
    pub id: usize,
    pub step: usize,
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
    pub sensor_radius: f64,
    pub is_active: bool,
    pub timestamp_ms: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoveragePatchMsg {
    pub drone_id: usize,
    pub step: usize,
    pub x: f64,
    pub y: f64,
    pub sensor_radius: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaultMsg {
    pub drone_id: usize,
    pub step: usize,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapSyncMsg {
    pub drone_id: usize,
    pub step: usize,
    pub explored_bitset: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct PeerRecord {
    pub drone: Drone,
    pub last_seen_step: usize,
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

/// Creates a Zenoh Config in peer mode, optionally connecting to explicit endpoints
/// (e.g. `tcp/127.0.0.1:7447`) or listening on a specific endpoint.
pub fn build_zenoh_config(
    connect_endpoints: &[String],
    listen_endpoints: &[String],
) -> io::Result<zenoh::Config> {
    let mut config = zenoh::Config::default();
    if !connect_endpoints.is_empty() {
        let json_list = serde_json::to_string(connect_endpoints)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        config
            .insert_json5("connect/endpoints", &json_list)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
    }
    if !listen_endpoints.is_empty() {
        let json_list = serde_json::to_string(listen_endpoints)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        config
            .insert_json5("listen/endpoints", &json_list)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
    }
    Ok(config)
}

/// Autonomous single-drone peer node communicating with the rest of the swarm over Zenoh.
pub struct ZenohDronePeer {
    pub drone: Drone,
    pub local_grid: OccupancyGrid,
    pub peers: HashMap<usize, PeerRecord>,
    pub step_count: usize,
    pub peer_timeout_steps: usize,
    pub voronoi: VoronoiGlobalPlanner,
    pub safety: SafetyEngineAPF,
    pub attraction_gain: f64,
    session: zenoh::Session,
    pub_state: zenoh::pubsub::Publisher<'static>,
    pub_coverage: zenoh::pubsub::Publisher<'static>,
    pub_fault: zenoh::pubsub::Publisher<'static>,
    pub_map: zenoh::pubsub::Publisher<'static>,
    sub_state: zenoh::pubsub::Subscriber<zenoh::handlers::FifoChannelHandler<zenoh::sample::Sample>>,
    sub_coverage:
        zenoh::pubsub::Subscriber<zenoh::handlers::FifoChannelHandler<zenoh::sample::Sample>>,
    sub_fault: zenoh::pubsub::Subscriber<zenoh::handlers::FifoChannelHandler<zenoh::sample::Sample>>,
    sub_map: zenoh::pubsub::Subscriber<zenoh::handlers::FifoChannelHandler<zenoh::sample::Sample>>,
}

impl ZenohDronePeer {
    pub fn open(
        drone_id: usize,
        initial_pos: Vec2,
        sensor_radius: f64,
        connect_endpoints: &[String],
        listen_endpoints: &[String],
    ) -> io::Result<Self> {
        let config = build_zenoh_config(connect_endpoints, listen_endpoints)?;
        let session = zenoh::open(config)
            .wait()
            .map_err(|e| io::Error::other(format!("Zenoh open failed: {e}")))?;

        let state_key = format!("swarm/drones/{drone_id}/state");
        let cov_key = format!("swarm/drones/{drone_id}/coverage");
        let fault_key = format!("swarm/drones/{drone_id}/fault");
        let map_key = format!("swarm/drones/{drone_id}/map");

        let pub_state = session
            .declare_publisher(state_key)
            .wait()
            .map_err(|e| io::Error::other(format!("Zenoh publisher error: {e}")))?;
        let pub_coverage = session
            .declare_publisher(cov_key)
            .wait()
            .map_err(|e| io::Error::other(format!("Zenoh publisher error: {e}")))?;
        let pub_fault = session
            .declare_publisher(fault_key)
            .wait()
            .map_err(|e| io::Error::other(format!("Zenoh publisher error: {e}")))?;
        let pub_map = session
            .declare_publisher(map_key)
            .wait()
            .map_err(|e| io::Error::other(format!("Zenoh publisher error: {e}")))?;

        let sub_state = session
            .declare_subscriber("swarm/drones/*/state")
            .wait()
            .map_err(|e| io::Error::other(format!("Zenoh subscriber error: {e}")))?;
        let sub_coverage = session
            .declare_subscriber("swarm/drones/*/coverage")
            .wait()
            .map_err(|e| io::Error::other(format!("Zenoh subscriber error: {e}")))?;
        let sub_fault = session
            .declare_subscriber("swarm/drones/*/fault")
            .wait()
            .map_err(|e| io::Error::other(format!("Zenoh subscriber error: {e}")))?;
        let sub_map = session
            .declare_subscriber("swarm/drones/*/map")
            .wait()
            .map_err(|e| io::Error::other(format!("Zenoh subscriber error: {e}")))?;

        let mut local_grid = OccupancyGrid::new(100, 100, 1.0);
        local_grid.add_disaster_zone_layout();
        local_grid.update_sensor_coverage(initial_pos, sensor_radius);

        let color = DRONE_PALETTE[(drone_id.saturating_sub(1)) % DRONE_PALETTE.len()];
        let drone = Drone::new(drone_id, initial_pos, sensor_radius, color);

        Ok(Self {
            drone,
            local_grid,
            peers: HashMap::new(),
            step_count: 0,
            peer_timeout_steps: 6,
            voronoi: VoronoiGlobalPlanner::default(),
            safety: SafetyEngineAPF::default(),
            attraction_gain: 2.0,
            session,
            pub_state,
            pub_coverage,
            pub_fault,
            pub_map,
            sub_state,
            sub_coverage,
            sub_fault,
            sub_map,
        })
    }

    /// Broadcasts this drone's current kinematic state and sensor coverage patch over Zenoh.
    pub fn broadcast_state(&self) -> io::Result<()> {
        let state_msg = DroneStateMsg {
            id: self.drone.id,
            step: self.step_count,
            x: self.drone.position.x,
            y: self.drone.position.y,
            vx: self.drone.velocity.x,
            vy: self.drone.velocity.y,
            sensor_radius: self.drone.sensor_radius,
            is_active: self.drone.is_active,
            timestamp_ms: now_ms(),
        };
        let state_bytes = serde_json::to_vec(&state_msg)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        self.pub_state
            .put(state_bytes)
            .wait()
            .map_err(|e| io::Error::other(format!("Zenoh put state failed: {e}")))?;

        if self.drone.is_active {
            let patch = CoveragePatchMsg {
                drone_id: self.drone.id,
                step: self.step_count,
                x: self.drone.position.x,
                y: self.drone.position.y,
                sensor_radius: self.drone.sensor_radius,
            };
            let patch_bytes = serde_json::to_vec(&patch)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            self.pub_coverage
                .put(patch_bytes)
                .wait()
                .map_err(|e| io::Error::other(format!("Zenoh put coverage failed: {e}")))?;

            // Periodic compact explored-bitset gossip sync (1.25 KB for 100x100 grid)
            if self.step_count % 5 == 0 {
                let sync_msg = MapSyncMsg {
                    drone_id: self.drone.id,
                    step: self.step_count,
                    explored_bitset: self.encode_explored_bitset(),
                };
                let sync_bytes = serde_json::to_vec(&sync_msg)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                self.pub_map
                    .put(sync_bytes)
                    .wait()
                    .map_err(|e| io::Error::other(format!("Zenoh put map sync failed: {e}")))?;
            }
        }

        Ok(())
    }

    fn encode_explored_bitset(&self) -> Vec<u8> {
        let mut bits = vec![0u8; (self.local_grid.grid.len() + 7) / 8];
        for (i, &cell) in self.local_grid.grid.iter().enumerate() {
            if cell == CellType::Explored {
                bits[i >> 3] |= 1 << (i & 7);
            }
        }
        bits
    }

    fn merge_explored_bitset(&mut self, bits: &[u8]) {
        for (i, cell) in self.local_grid.grid.iter_mut().enumerate() {
            if *cell == CellType::Unexplored && (i >> 3) < bits.len() && (bits[i >> 3] >> (i & 7)) & 1 == 1 {
                *cell = CellType::Explored;
            }
        }
    }

    /// Broadcasts a catastrophic failure message and deactivates this peer.
    pub fn fail_and_broadcast(&mut self, reason: &str) -> io::Result<()> {
        self.drone.fail();
        let fault = FaultMsg {
            drone_id: self.drone.id,
            step: self.step_count,
            reason: reason.to_string(),
        };
        let bytes = serde_json::to_vec(&fault)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        self.pub_fault
            .put(bytes)
            .wait()
            .map_err(|e| io::Error::other(format!("Zenoh put fault failed: {e}")))?;
        self.broadcast_state()?;
        Ok(())
    }

    /// Drains all incoming Zenoh messages from peers and merges their state & explored cells.
    pub fn ingest_zenoh_messages(&mut self) {
        while let Ok(Some(sample)) = self.sub_state.try_recv() {
            let bytes = sample.payload().to_bytes();
            if let Ok(msg) = serde_json::from_slice::<DroneStateMsg>(&bytes) {
                if msg.id == self.drone.id {
                    continue;
                }
                let color = DRONE_PALETTE[(msg.id.saturating_sub(1)) % DRONE_PALETTE.len()];
                let entry = self.peers.entry(msg.id).or_insert_with(|| PeerRecord {
                    drone: Drone::new(msg.id, Vec2::new(msg.x, msg.y), msg.sensor_radius, color),
                    last_seen_step: self.step_count,
                });
                entry.drone.position = Vec2::new(msg.x, msg.y);
                entry.drone.velocity = Vec2::new(msg.vx, msg.vy);
                entry.drone.sensor_radius = msg.sensor_radius;
                entry.drone.is_active = msg.is_active;
                entry.last_seen_step = self.step_count;
            }
        }

        while let Ok(Some(sample)) = self.sub_coverage.try_recv() {
            let bytes = sample.payload().to_bytes();
            if let Ok(patch) = serde_json::from_slice::<CoveragePatchMsg>(&bytes) {
                if patch.drone_id == self.drone.id {
                    continue;
                }
                self.local_grid
                    .update_sensor_coverage(Vec2::new(patch.x, patch.y), patch.sensor_radius);
            }
        }

        while let Ok(Some(sample)) = self.sub_fault.try_recv() {
            let bytes = sample.payload().to_bytes();
            if let Ok(fault) = serde_json::from_slice::<FaultMsg>(&bytes) {
                if let Some(peer) = self.peers.get_mut(&fault.drone_id) {
                    peer.drone.fail();
                }
            }
        }

        while let Ok(Some(sample)) = self.sub_map.try_recv() {
            let bytes = sample.payload().to_bytes();
            if let Ok(sync) = serde_json::from_slice::<MapSyncMsg>(&bytes) {
                if sync.drone_id != self.drone.id {
                    self.merge_explored_bitset(&sync.explored_bitset);
                }
            }
        }

        // Decentralized heartbeat timeout detection
        for peer in self.peers.values_mut() {
            if peer.drone.is_active
                && self.step_count.saturating_sub(peer.last_seen_step) > self.peer_timeout_steps
            {
                peer.drone.fail();
            }
        }
    }

    /// Executes one decentralized control step using only local state + Zenoh peer knowledge.
    pub fn step(&mut self, dt: f64) -> io::Result<f64> {
        self.step_count += 1;
        self.ingest_zenoh_messages();

        if self.drone.is_active {
            // Assemble local view of the swarm (self + known Zenoh peers)
            let mut swarm_view: Vec<Drone> = Vec::with_capacity(1 + self.peers.len());
            swarm_view.push(self.drone.clone());
            for peer in self.peers.values() {
                swarm_view.push(peer.drone.clone());
            }

            let targets = self.voronoi.compute_targets(&mut swarm_view, &self.local_grid);
            self.drone.current_centroid = swarm_view[0].current_centroid;
            self.drone.claimed_cell_count = swarm_view[0].claimed_cell_count;

            let mut f_att = Vec2::ZERO;
            if let Some(Some(target)) = targets.get(&self.drone.id) {
                let to_target = *target - self.drone.position;
                let dist = to_target.norm();
                if dist > 0.1 {
                    f_att = (to_target / dist) * (dist * self.attraction_gain).min(6.5);
                }
            }

            let f_rep_drone = self.safety.compute_inter_drone_repulsion(0, &swarm_view);
            let f_rep_wall = self
                .safety
                .compute_wall_repulsion(&mut self.drone, &self.local_grid);

            self.drone.apply_physics(
                f_att + f_rep_wall + f_rep_drone,
                dt,
                (self.local_grid.width, self.local_grid.height),
            );
            self.local_grid
                .update_sensor_coverage(self.drone.position, self.drone.sensor_radius);
        }

        self.broadcast_state()?;
        Ok(self.local_grid.get_coverage_ratio())
    }

    pub fn close(self) {
        let _ = self.session.close().wait();
    }
}

/// Runs a multi-peer decentralized swarm locally where each drone opens its own Zenoh session,
/// discovers peers, exchanges state/coverage patches over Zenoh pub/sub, and handles fault injection.
pub fn run_zenoh_swarm_demo(
    num_drones: usize,
    max_steps: usize,
    target_coverage: f64,
    failure_step: Option<usize>,
    failed_drone_id: usize,
) -> io::Result<()> {
    let mut ref_grid = OccupancyGrid::new(100, 100, 1.0);
    ref_grid.add_disaster_zone_layout();
    let spawns = default_spawn_positions(num_drones, 100, 100, &ref_grid);

    println!(
        "Opening {} independent Zenoh peer sessions (swarm/drones/*/state, coverage, fault)...",
        num_drones
    );
    let hub_ep = vec!["tcp/127.0.0.1:17447".to_string()];
    let mut peers: Vec<ZenohDronePeer> = Vec::with_capacity(num_drones);
    for (i, pos) in spawns.into_iter().enumerate() {
        let peer = if i == 0 {
            ZenohDronePeer::open(i + 1, pos, 6.0, &[], &hub_ep)?
        } else {
            ZenohDronePeer::open(i + 1, pos, 6.0, &hub_ep, &[])?
        };
        peers.push(peer);
    }

    // Initial discovery & state broadcast
    for peer in &peers {
        peer.broadcast_state()?;
    }
    thread::sleep(Duration::from_millis(120));
    for peer in &mut peers {
        peer.ingest_zenoh_messages();
    }

    let mut final_cov = 0.0;
    let mut executed_steps = 0;

    for step in 1..=max_steps {
        executed_steps = step;
        if let Some(f_step) = failure_step {
            if step == f_step {
                if let Some(target_peer) = peers.iter_mut().find(|p| p.drone.id == failed_drone_id) {
                    target_peer.fail_and_broadcast("Simulated motor/battery fault")?;
                    println!(
                        "[ZENOH FAULT] Drone #{} published fault notice at step {}!",
                        failed_drone_id, step
                    );
                }
            }
        }

        for peer in &mut peers {
            final_cov = peer.step(0.5)?;
        }
        // Allow local Zenoh loopback delivery between peers before next tick
        thread::sleep(Duration::from_millis(5));

        if final_cov >= target_coverage {
            println!(
                "Zenoh swarm consensus reached {:.1}% coverage at step {}!",
                final_cov * 100.0,
                step
            );
            break;
        }
    }

    let active_left = peers.iter().filter(|p| p.drone.is_active).count();
    let peer_map_covs: Vec<String> = peers
        .iter()
        .map(|p| format!("#{}: {:.1}%", p.drone.id, p.local_grid.get_coverage_ratio() * 100.0))
        .collect();

    println!("\n{}", "=".repeat(65));
    println!("               ZENOH DECENTRALIZED SWARM DEBRIEF              ");
    println!("{}", "=".repeat(65));
    println!("Total Steps Executed:   {executed_steps}");
    println!("Active Peers Remaining: {active_left} / {num_drones}");
    println!("Per-Drone Local Maps:   {}", peer_map_covs.join(" | "));
    println!("{}", "=".repeat(65));

    for peer in peers {
        peer.close();
    }
    Ok(())
}

/// Runs a single standalone drone node on the Zenoh network (for multi-process or multi-host deployments).
pub fn run_standalone_node(
    drone_id: usize,
    spawn: Option<Vec2>,
    max_steps: usize,
    target_coverage: f64,
    connect: &[String],
    listen: &[String],
) -> io::Result<()> {
    let mut ref_grid = OccupancyGrid::new(100, 100, 1.0);
    ref_grid.add_disaster_zone_layout();
    let default_pos = default_spawn_positions(drone_id.max(4), 100, 100, &ref_grid)
        .get(drone_id.saturating_sub(1))
        .copied()
        .unwrap_or(Vec2::new(10.0, 10.0));
    let pos = spawn.unwrap_or(default_pos);

    let mut node = ZenohDronePeer::open(drone_id, pos, 6.0, connect, listen)?;
    println!(
        "[Zenoh Node #{}] Online at ({:.1}, {:.1}) | topics: swarm/drones/{}/{{state,coverage,fault}}",
        drone_id, pos.x, pos.y, drone_id
    );

    node.broadcast_state()?;
    thread::sleep(Duration::from_millis(150));

    for step in 1..=max_steps {
        let cov = node.step(0.5)?;
        if step == 1 || step % 20 == 0 || cov >= target_coverage {
            let active_peers = node.peers.values().filter(|p| p.drone.is_active).count();
            println!(
                "[Node #{} | step {:>3}] pos=({:>5.1}, {:>5.1}) peers_active={} local_cov={:.1}%",
                drone_id,
                step,
                node.drone.position.x,
                node.drone.position.y,
                active_peers,
                cov * 100.0
            );
        }
        if cov >= target_coverage {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }

    node.close();
    Ok(())
}
