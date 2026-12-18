use std::thread;
use std::time::Duration;
use swarm_recon::drone::Vec2;
use swarm_recon::environment::{CellType, OccupancyGrid};
use swarm_recon::gazebo::generate_world_sdf;
use swarm_recon::simulation::SwarmSimulation;
use swarm_recon::zenoh_net::ZenohDronePeer;

#[test]
fn test_occupancy_grid_edt_and_coverage() {
    let mut grid = OccupancyGrid::new(100, 100, 1.0);
    grid.add_disaster_zone_layout();

    let (wall_dist, _, _) = grid.get_distance_and_gradient(Vec2::new(0.0, 0.0));
    assert_eq!(wall_dist, 0.0);
    assert_eq!(grid.get(0, 0), CellType::Wall);

    let (free_dist, _, _) = grid.get_distance_and_gradient(Vec2::new(10.0, 10.0));
    assert!(free_dist > 5.0, "expected free_dist > 5.0, got {free_dist}");

    // Cross-check EDT against brute-force Euclidean distance on sample points
    let mut brute_min = f64::INFINITY;
    for y in 0..grid.height {
        for x in 0..grid.width {
            if grid.get(x, y) == CellType::Wall {
                let d = ((x as f64 - 10.0).powi(2) + (y as f64 - 10.0).powi(2)).sqrt();
                if d < brute_min {
                    brute_min = d;
                }
            }
        }
    }
    assert!((free_dist - brute_min).abs() < 1e-9);

    assert_eq!(grid.get_coverage_ratio(), 0.0);
    grid.update_sensor_coverage(Vec2::new(10.0, 10.0), 6.0);
    assert!(grid.get_coverage_ratio() > 0.01);
}

#[test]
fn test_swarm_simulation_coverage_and_fault_tolerance() {
    let mut sim = SwarmSimulation::new(100, 100, 4, 6.0, 0.5, None);
    for step in 1..=200 {
        if step == 45 {
            sim.inject_drone_failure(2);
        }
        sim.step();
    }

    assert!(!sim.drones[1].is_active);
    let cov = *sim.coverage_history.last().unwrap();
    assert!(
        cov > 0.70,
        "expected >70% coverage in 200 steps even after drone #2 crash, got {:.1}%",
        cov * 100.0
    );
}

#[test]
fn test_gazebo_world_sdf_contains_obstacles_and_drones() {
    let sim = SwarmSimulation::new(100, 100, 4, 6.0, 0.5, None);
    let sdf = generate_world_sdf(&sim);
    assert!(sdf.contains("<world name=\"disaster_zone\">"));
    assert!(sdf.contains("<model name=\"drone_1\">"));
    assert!(sdf.contains("<model name=\"drone_4\">"));
    assert!(sdf.contains("/model/drone_1/cmd_vel"));
    assert!(sdf.contains("gz-sim-velocity-control-system"));
}

#[test]
fn test_zenoh_peer_discovery_and_map_merge() {
    let ep = vec!["tcp/127.0.0.1:17451".to_string()];
    let mut peer1 = ZenohDronePeer::open(1, Vec2::new(10.0, 10.0), 6.0, &[], &ep)
        .expect("peer1 zenoh session");
    let mut peer2 = ZenohDronePeer::open(2, Vec2::new(90.0, 10.0), 6.0, &ep, &[])
        .expect("peer2 zenoh session");

    // Allow TCP peer session handshake & subscription propagation
    thread::sleep(Duration::from_millis(100));
    peer1.broadcast_state().unwrap();
    peer2.broadcast_state().unwrap();

    for _ in 0..30 {
        thread::sleep(Duration::from_millis(25));
        peer1.ingest_zenoh_messages();
        peer2.ingest_zenoh_messages();
        if peer1.peers.contains_key(&2) && peer2.peers.contains_key(&1) {
            break;
        }
    }

    assert!(peer1.peers.contains_key(&2), "peer1 should discover peer2 over Zenoh");
    assert!(peer2.peers.contains_key(&1), "peer2 should discover peer1 over Zenoh");
    // Peer1's local grid should have merged Peer2's coverage around (90, 10)
    assert_eq!(peer1.local_grid.get(90, 10), CellType::Explored);

    peer1.close();
    peer2.close();
}
