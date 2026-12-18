//! Gazebo Harmonic (gz-sim) SDF generator and Zenoh-backed runtime bridge.
//! Generates a 1:1 3D disaster zone world matching `OccupancyGrid` obstacles and
//! runs decentralized `ZenohDronePeer` controllers driving `/model/drone_k/cmd_vel`.

use std::fmt::Write as FmtWrite;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::process::Command;
use std::thread;
use std::time::Duration;

use crate::drone::Vec2;
use crate::environment::OccupancyGrid;
use crate::simulation::{default_spawn_positions, SwarmSimulation};
use crate::zenoh_net::ZenohDronePeer;

const CRUISE_ALTITUDE_M: f64 = 2.0;

pub fn hex_to_rgba(hex: &str) -> &'static str {
    match hex {
        "#00ffff" => "0.0 1.0 1.0 1.0",
        "#ff007f" => "1.0 0.0 0.5 1.0",
        "#39ff14" => "0.22 1.0 0.08 1.0",
        "#ffbf00" => "1.0 0.75 0.0 1.0",
        "#9d00ff" => "0.62 0.0 1.0 1.0",
        "#ff5722" => "1.0 0.34 0.13 1.0",
        _ => "0.0 1.0 1.0 1.0",
    }
}

/// Exports `gazebo/worlds/disaster_zone.sdf`, `gazebo/models/recon_drone/model.sdf`,
/// and `gazebo/models/recon_drone/model.config` directly from the Rust simulation state.
pub fn export_gazebo_assets(base_dir: &Path, num_drones: usize) -> io::Result<()> {
    let worlds_dir = base_dir.join("worlds");
    let model_dir = base_dir.join("models").join("recon_drone");
    fs::create_dir_all(&worlds_dir)?;
    fs::create_dir_all(&model_dir)?;

    let sim = SwarmSimulation::new(100, 100, num_drones, 6.0, 0.5, None);
    let world_sdf = generate_world_sdf(&sim);
    let model_sdf = generate_drone_model_sdf(
        "recon_drone",
        "0.0 1.0 1.0 1.0",
        "/model/recon_drone/cmd_vel",
    );
    let model_config = generate_drone_model_config();

    File::create(worlds_dir.join("disaster_zone.sdf"))?.write_all(world_sdf.as_bytes())?;
    File::create(model_dir.join("model.sdf"))?.write_all(model_sdf.as_bytes())?;
    File::create(model_dir.join("model.config"))?.write_all(model_config.as_bytes())?;

    Ok(())
}

/// Generates a Gazebo Harmonic SDF world (`100m x 100m`) synchronized with `OccupancyGrid`.
pub fn generate_world_sdf(sim: &SwarmSimulation) -> String {
    let grid: &OccupancyGrid = &sim.grid;
    let w = grid.width as f64;
    let h = grid.height as f64;
    let cx = w * 0.5;
    let cy = h * 0.5;

    let mut sdf = String::with_capacity(16384);
    let _ = writeln!(
        sdf,
        r#"<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="disaster_zone">
    <physics name="1ms" type="ignored">
      <max_step_size>0.01</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <scene>
      <ambient>0.35 0.38 0.42 1.0</ambient>
      <background>0.06 0.08 0.11 1.0</background>
      <shadows>true</shadows>
    </scene>

    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>50 50 60 0 0 0</pose>
      <diffuse>0.9 0.9 0.85 1</diffuse>
      <specular>0.3 0.3 0.3 1</specular>
      <attenuation>
        <range>1000</range>
        <constant>0.9</constant>
        <linear>0.01</linear>
        <quadratic>0.001</quadratic>
      </attenuation>
      <direction>-0.3 0.2 -0.9</direction>
    </light>

    <!-- 100m x 100m Concrete Disaster Zone Ground Plane -->
    <model name="disaster_ground">
      <static>true</static>
      <pose>{cx} {cy} -0.1 0 0 0</pose>
      <link name="ground_link">
        <collision name="ground_collision">
          <geometry><box><size>{w} {h} 0.2</size></box></geometry>
        </collision>
        <visual name="ground_visual">
          <geometry><box><size>{w} {h} 0.2</size></box></geometry>
          <material>
            <ambient>0.11 0.14 0.18 1</ambient>
            <diffuse>0.14 0.17 0.22 1</diffuse>
            <specular>0.05 0.05 0.05 1</specular>
          </material>
        </visual>
      </link>
    </model>

    <!-- Perimeter Concrete Boundary Walls (thickness = 2m, height = 4m) -->
    <model name="boundary_walls">
      <static>true</static>
      <link name="walls_link">"#
    );

    let boundary_boxes = [
        ("south", cx, 1.0, w, 2.0),
        ("north", cx, h - 1.0, w, 2.0),
        ("west", 1.0, cy, 2.0, h - 4.0),
        ("east", w - 1.0, cy, 2.0, h - 4.0),
    ];
    for (name, bx, by, bw, bh) in boundary_boxes {
        let _ = writeln!(
            sdf,
            r#"        <collision name="{name}_col">
          <pose>{bx} {by} 2.0 0 0 0</pose>
          <geometry><box><size>{bw} {bh} 4.0</size></box></geometry>
        </collision>
        <visual name="{name}_vis">
          <pose>{bx} {by} 2.0 0 0 0</pose>
          <geometry><box><size>{bw} {bh} 4.0</size></box></geometry>
          <material>
            <ambient>0.55 0.22 0.20 1</ambient>
            <diffuse>0.75 0.30 0.28 1</diffuse>
          </material>
        </visual>"#
        );
    }
    let _ = writeln!(sdf, "      </link>\n    </model>\n");

    let _ = writeln!(
        sdf,
        "    <!-- Collapsed Structures & Rubble Clusters (1:1 with OccupancyGrid) -->"
    );
    for (idx, obs) in grid.obstacles.iter().enumerate() {
        let is_rubble = obs.w >= 5 && obs.h >= 5;
        let obs_h = if is_rubble { 2.4 } else { 3.8 };
        let ox = obs.x as f64 + (obs.w as f64) * 0.5;
        let oy = obs.y as f64 + (obs.h as f64) * 0.5;
        let oz = obs_h * 0.5;
        let yaw = if is_rubble {
            ((idx % 3) as f64 - 1.0) * 0.08
        } else {
            0.0
        };
        let (amb, diff) = if is_rubble {
            ("0.38 0.34 0.30 1", "0.52 0.46 0.40 1")
        } else {
            ("0.60 0.24 0.22 1", "0.82 0.32 0.30 1")
        };
        let label = if is_rubble { "rubble" } else { "wall" };

        let _ = writeln!(
            sdf,
            r#"    <model name="{label}_{idx}">
      <static>true</static>
      <pose>{ox:.2} {oy:.2} {oz:.2} 0 0 {yaw:.3}</pose>
      <link name="link">
        <collision name="col">
          <geometry><box><size>{} {} {obs_h:.2}</size></box></geometry>
        </collision>
        <visual name="vis">
          <geometry><box><size>{} {} {obs_h:.2}</size></box></geometry>
          <material>
            <ambient>{amb}</ambient>
            <diffuse>{diff}</diffuse>
          </material>
        </visual>
      </link>
    </model>"#,
            obs.w, obs.h, obs.w, obs.h
        );
    }

    let _ = writeln!(sdf, "\n    <!-- Autonomous Reconnaissance Swarm UAVs -->");
    for drone in &sim.drones {
        let model_name = format!("drone_{}", drone.id);
        let topic = format!("/model/{model_name}/cmd_vel");
        let rgba = hex_to_rgba(drone.color);
        let _ = writeln!(
            sdf,
            "{}",
            generate_inline_drone_sdf(
                &model_name,
                drone.position.x,
                drone.position.y,
                CRUISE_ALTITUDE_M,
                rgba,
                &topic
            )
        );
    }

    let _ = writeln!(sdf, "  </world>\n</sdf>");
    sdf
}

fn generate_inline_drone_sdf(
    name: &str,
    x: f64,
    y: f64,
    z: f64,
    beacon_rgba: &str,
    cmd_topic: &str,
) -> String {
    format!(
        r#"    <model name="{name}">
      <pose>{x:.2} {y:.2} {z:.2} 0 0 0</pose>
      <link name="base_link">
        <gravity>false</gravity>
        <inertial>
          <mass>1.2</mass>
          <inertia>
            <ixx>0.03</ixx><iyy>0.03</iyy><izz>0.05</izz>
          </inertia>
        </inertial>
        <collision name="body_col">
          <geometry><cylinder><radius>0.45</radius><length>0.22</length></cylinder></geometry>
        </collision>
        <visual name="chassis_vis">
          <geometry><box><size>0.42 0.42 0.14</size></box></geometry>
          <material>
            <ambient>0.12 0.14 0.18 1</ambient>
            <diffuse>0.20 0.24 0.30 1</diffuse>
          </material>
        </visual>
        <visual name="beacon_vis">
          <pose>0 0 0.11 0 0 0</pose>
          <geometry><sphere><radius>0.11</radius></sphere></geometry>
          <material>
            <ambient>{beacon_rgba}</ambient>
            <diffuse>{beacon_rgba}</diffuse>
            <emissive>{beacon_rgba}</emissive>
          </material>
        </visual>
        <visual name="arm_fl"><pose>0.22 0.22 0 0 0 0.785</pose><geometry><box><size>0.45 0.05 0.04</size></box></geometry><material><diffuse>0.3 0.3 0.35 1</diffuse></material></visual>
        <visual name="arm_fr"><pose>0.22 -0.22 0 0 0 -0.785</pose><geometry><box><size>0.45 0.05 0.04</size></box></geometry><material><diffuse>0.3 0.3 0.35 1</diffuse></material></visual>
        <visual name="rotor_1"><pose>0.36 0.36 0.04 0 0 0</pose><geometry><cylinder><radius>0.18</radius><length>0.02</length></cylinder></geometry><material><diffuse>{beacon_rgba}</diffuse></material></visual>
        <visual name="rotor_2"><pose>-0.36 0.36 0.04 0 0 0</pose><geometry><cylinder><radius>0.18</radius><length>0.02</length></cylinder></geometry><material><diffuse>{beacon_rgba}</diffuse></material></visual>
        <visual name="rotor_3"><pose>0.36 -0.36 0.04 0 0 0</pose><geometry><cylinder><radius>0.18</radius><length>0.02</length></cylinder></geometry><material><diffuse>{beacon_rgba}</diffuse></material></visual>
        <visual name="rotor_4"><pose>-0.36 -0.36 0.04 0 0 0</pose><geometry><cylinder><radius>0.18</radius><length>0.02</length></cylinder></geometry><material><diffuse>{beacon_rgba}</diffuse></material></visual>
        <sensor name="lidar_2d" type="gpu_lidar">
          <pose>0 0 0.08 0 0 0</pose>
          <topic>/model/{name}/scan</topic>
          <update_rate>10</update_rate>
          <lidar>
            <scan><horizontal><samples>120</samples><resolution>1</resolution><min_angle>-3.14159</min_angle><max_angle>3.14159</max_angle></horizontal></scan>
            <range><min>0.4</min><max>8.0</max><resolution>0.05</resolution></range>
          </lidar>
          <always_on>true</always_on>
          <visualize>false</visualize>
        </sensor>
      </link>
      <plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl">
        <topic>{cmd_topic}</topic>
        <initial_linear>0 0 0</initial_linear>
        <initial_angular>0 0 0</initial_angular>
      </plugin>
      <plugin filename="gz-sim-pose-publisher-system" name="gz::sim::systems::PosePublisher">
        <publish_link_pose>false</publish_link_pose>
        <publish_model_pose>true</publish_model_pose>
        <use_pose_vector_msg>true</use_pose_vector_msg>
        <update_frequency>20</update_frequency>
      </plugin>
    </model>"#
    )
}

pub fn generate_drone_model_sdf(name: &str, beacon_rgba: &str, cmd_topic: &str) -> String {
    format!(
        r#"<?xml version="1.0" ?>
<sdf version="1.9">
{}
</sdf>
"#,
        generate_inline_drone_sdf(name, 0.0, 0.0, 0.2, beacon_rgba, cmd_topic)
    )
}

pub fn generate_drone_model_config() -> String {
    r#"<?xml version="1.0"?>
<model>
  <name>recon_drone</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author>
    <name>Swarm Recon Project</name>
  </author>
  <description>
    Autonomous quadrotor UAV model with VelocityControl, PosePublisher, and 360-degree 2D GPU LiDAR for decentralized disaster-zone reconnaissance.
  </description>
</model>
"#
    .to_string()
}

pub fn is_gazebo_installed() -> bool {
    Command::new("gz")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Runs decentralized Zenoh peer controllers connected to Gazebo Harmonic (`gz sim`),
/// or runs in `--dry-run` mode to verify Zenoh + Gazebo Twist command generation offline.
pub fn run_gazebo_bridge(
    num_drones: usize,
    max_steps: usize,
    target_coverage: f64,
    failure_step: Option<usize>,
    failed_drone_id: usize,
    dry_run: bool,
) -> io::Result<()> {
    let gz_available = is_gazebo_installed();
    if !gz_available && !dry_run {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "Gazebo (`gz`) was not found in PATH. Install Gazebo Harmonic (`sudo apt install gz-harmonic`) or re-run with `--dry-run`.",
        ));
    }

    let mut ref_grid = OccupancyGrid::new(100, 100, 1.0);
    ref_grid.add_disaster_zone_layout();
    let spawns = default_spawn_positions(num_drones, 100, 100, &ref_grid);

    println!(
        "Starting Gazebo + Zenoh Swarm Controller ({} peers, max {} steps, mode={})",
        num_drones,
        max_steps,
        if dry_run { "DRY-RUN (Zenoh + Twist preview)" } else { "LIVE GZ-SIM + ZENOH" }
    );

    let hub_ep = vec!["tcp/127.0.0.1:17448".to_string()];
    let mut peers: Vec<ZenohDronePeer> = Vec::with_capacity(num_drones);
    for (i, pos) in spawns.into_iter().enumerate() {
        let peer = if i == 0 {
            ZenohDronePeer::open(i + 1, pos, 6.0, &[], &hub_ep)?
        } else {
            ZenohDronePeer::open(i + 1, pos, 6.0, &hub_ep, &[])?
        };
        peers.push(peer);
    }

    for peer in &peers {
        peer.broadcast_state()?;
    }
    thread::sleep(Duration::from_millis(100));

    let mut final_cov = 0.0;
    let mut executed = 0usize;

    for step in 1..=max_steps {
        executed = step;
        if let Some(f_step) = failure_step {
            if step == f_step {
                if let Some(peer) = peers.iter_mut().find(|p| p.drone.id == failed_drone_id) {
                    peer.fail_and_broadcast("Gazebo simulated hardware failure")?;
                    println!("[GAZEBO+ZENOH FAULT] Drone #{failed_drone_id} crashed at step {step}");
                    if !dry_run {
                        let _ = publish_gz_twist(failed_drone_id, 0.0, 0.0, -1.5);
                    }
                }
            }
        }

        if !dry_run {
            sync_poses_from_gazebo(&mut peers);
        }

        for peer in &mut peers {
            final_cov = peer.step(0.5)?;
            if peer.drone.is_active {
                if dry_run && (step == 1 || step % 30 == 0) {
                    println!(
                        "  [step {:>3}] Zenoh peer #{} -> gz /model/drone_{}/cmd_vel linear: ({:.2}, {:.2}, 0.00) | pos: ({:.1}, {:.1})",
                        step,
                        peer.drone.id,
                        peer.drone.id,
                        peer.drone.velocity.x,
                        peer.drone.velocity.y,
                        peer.drone.position.x,
                        peer.drone.position.y
                    );
                } else if !dry_run {
                    publish_gz_twist(peer.drone.id, peer.drone.velocity.x, peer.drone.velocity.y, 0.0)?;
                }
            }
        }

        if final_cov >= target_coverage {
            println!(
                "Target coverage {:.1}% reached at step {}!",
                final_cov * 100.0,
                step
            );
            break;
        }

        thread::sleep(Duration::from_millis(if dry_run { 4 } else { 500 }));
    }

    if !dry_run {
        for peer in &peers {
            let _ = publish_gz_twist(peer.drone.id, 0.0, 0.0, 0.0);
        }
    }

    println!(
        "Gazebo+Zenoh mission finished: consensus coverage {:.1}% in {} steps.",
        final_cov * 100.0,
        executed
    );

    for peer in peers {
        peer.close();
    }
    Ok(())
}

fn publish_gz_twist(drone_id: usize, vx: f64, vy: f64, vz: f64) -> io::Result<()> {
    let topic = format!("/model/drone_{drone_id}/cmd_vel");
    let payload = format!("linear: {{x: {vx:.4}, y: {vy:.4}, z: {vz:.4}}}, angular: {{x: 0, y: 0, z: 0}}");
    let status = Command::new("gz")
        .args(["topic", "-t", &topic, "-m", "gz.msgs.Twist", "-p", &payload])
        .output()?;
    if !status.status.success() {
        let err = String::from_utf8_lossy(&status.stderr);
        eprintln!("[gz topic warning] {topic}: {}", err.trim());
    }
    Ok(())
}

fn sync_poses_from_gazebo(peers: &mut [ZenohDronePeer]) {
    let output = Command::new("gz")
        .args([
            "topic",
            "-e",
            "-t",
            "/world/disaster_zone/dynamic_pose/info",
            "-n",
            "1",
            "--json-output",
        ])
        .output();

    let Ok(out) = output else {
        return;
    };
    if !out.status.success() {
        return;
    }

    let text = String::from_utf8_lossy(&out.stdout);
    for peer in peers.iter_mut() {
        if !peer.drone.is_active {
            continue;
        }
        let needle = format!("\"drone_{}\"", peer.drone.id);
        if let Some(pos_idx) = text.find(&needle) {
            let slice = &text[pos_idx..];
            if let (Some(x), Some(y)) = (
                extract_json_number(slice, "\"x\":"),
                extract_json_number(slice, "\"y\":"),
            ) {
                peer.drone.position = Vec2::new(x, y);
            }
        }
    }
}

fn extract_json_number(haystack: &str, key: &str) -> Option<f64> {
    let start = haystack.find(key)? + key.len();
    let rest = haystack[start..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-' && c != '+' && c != 'e' && c != 'E')
        .unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}
