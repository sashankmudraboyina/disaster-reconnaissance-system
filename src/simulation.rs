//! Simulation engine coordinating OccupancyGrid, Drones, and SwarmController.

use crate::drone::{Drone, Vec2};
use crate::environment::{CellType, OccupancyGrid};
use crate::planner::SwarmController;

pub const DRONE_PALETTE: &[&str] = &[
    "#00ffff", "#ff007f", "#39ff14", "#ffbf00", "#9d00ff", "#ff5722",
];

pub struct SwarmSimulation {
    pub width: usize,
    pub height: usize,
    pub dt: f64,
    pub grid: OccupancyGrid,
    pub controller: SwarmController,
    pub drones: Vec<Drone>,
    pub step_count: usize,
    pub coverage_history: Vec<f64>,
}

impl SwarmSimulation {
    pub fn new(
        grid_width: usize,
        grid_height: usize,
        num_drones: usize,
        sensor_radius: f64,
        dt: f64,
        custom_spawns: Option<Vec<Vec2>>,
    ) -> Self {
        let mut grid = OccupancyGrid::new(grid_width, grid_height, 1.0);
        grid.add_disaster_zone_layout();

        let spawn_positions = custom_spawns.unwrap_or_else(|| {
            default_spawn_positions(num_drones, grid_width, grid_height, &grid)
        });

        let drones: Vec<Drone> = spawn_positions
            .into_iter()
            .enumerate()
            .map(|(i, pos)| {
                let color = DRONE_PALETTE[i % DRONE_PALETTE.len()];
                Drone::new(i + 1, pos, sensor_radius, color)
            })
            .collect();

        let mut sim = Self {
            width: grid_width,
            height: grid_height,
            dt,
            grid,
            controller: SwarmController::default(),
            drones,
            step_count: 0,
            coverage_history: Vec::new(),
        };

        sim.update_all_sensors();
        sim.coverage_history.push(sim.grid.get_coverage_ratio());
        sim
    }

    pub fn update_all_sensors(&mut self) {
        for drone in &self.drones {
            if drone.is_active {
                self.grid
                    .update_sensor_coverage(drone.position, drone.sensor_radius);
            }
        }
    }

    /// Runs one tick of the simulation and returns the current coverage ratio (0.0..=1.0).
    pub fn step(&mut self) -> f64 {
        self.step_count += 1;
        let forces = self.controller.compute_forces(&mut self.drones, &self.grid);

        for drone in &mut self.drones {
            if drone.is_active {
                let force = forces.get(&drone.id).copied().unwrap_or(Vec2::ZERO);
                drone.apply_physics(force, self.dt, (self.width, self.height));
            }
        }

        self.update_all_sensors();
        let coverage = self.grid.get_coverage_ratio();
        self.coverage_history.push(coverage);
        coverage
    }

    /// Simulates a drone crashing due to debris or battery failure.
    pub fn inject_drone_failure(&mut self, drone_id: usize) {
        for drone in &mut self.drones {
            if drone.id == drone_id && drone.is_active {
                drone.fail();
                println!(
                    "[FAULT INJECTION] Drone #{} suffered catastrophic failure at step {}!",
                    drone_id, self.step_count
                );
                break;
            }
        }
    }
}

/// Generates safe corner/perimeter spawn coordinates for any requested swarm size.
pub fn default_spawn_positions(
    num_drones: usize,
    width: usize,
    height: usize,
    grid: &OccupancyGrid,
) -> Vec<Vec2> {
    let base_corners = [
        Vec2::new(10.0, 10.0),
        Vec2::new((width as f64) - 10.0, 10.0),
        Vec2::new(10.0, (height as f64) - 10.0),
        Vec2::new((width as f64) - 10.0, (height as f64) - 10.0),
        Vec2::new((width as f64) * 0.5, 10.0),
        Vec2::new((width as f64) * 0.5, (height as f64) - 10.0),
        Vec2::new(10.0, (height as f64) * 0.5),
        Vec2::new((width as f64) - 10.0, (height as f64) * 0.5),
    ];

    let mut result = Vec::with_capacity(num_drones);
    for pos in base_corners.iter().take(num_drones) {
        result.push(*pos);
    }

    // For >8 drones, sample additional wall-free coordinates along interior lanes
    let mut candidate_y = 15usize;
    while result.len() < num_drones && candidate_y + 5 < height {
        let mut candidate_x = 15usize;
        while result.len() < num_drones && candidate_x + 5 < width {
            let p = Vec2::new(candidate_x as f64, candidate_y as f64);
            let (dist, _, _) = grid.get_distance_and_gradient(p);
            if grid.get(candidate_x, candidate_y) != CellType::Wall && dist > 3.5 {
                let too_close = result.iter().any(|existing| (*existing - p).norm() < 6.0);
                if !too_close {
                    result.push(p);
                }
            }
            candidate_x += 12;
        }
        candidate_y += 12;
    }

    result
}
