//! Planner module containing:
//! 1. VoronoiGlobalPlanner (Voronoi partitioning with kinematic momentum & proximity weighting)
//! 2. SafetyEngineAPF (Artificial Potential Fields with wall-sliding tangentials)
//! 3. SwarmController (Force combination & arbitration)

use std::collections::HashMap;
use crate::drone::{Drone, Vec2};
use crate::environment::OccupancyGrid;

#[derive(Debug, Clone)]
pub struct VoronoiGlobalPlanner {
    pub momentum_weight: f64,
    pub proximity_offset: f64,
}

impl Default for VoronoiGlobalPlanner {
    fn default() -> Self {
        Self {
            momentum_weight: 1.2,
            proximity_offset: 6.0,
        }
    }
}

impl VoronoiGlobalPlanner {
    pub fn compute_targets(
        &self,
        drones: &mut [Drone],
        grid: &OccupancyGrid,
    ) -> HashMap<usize, Option<Vec2>> {
        let mut targets: HashMap<usize, Option<Vec2>> =
            drones.iter().map(|d| (d.id, None)).collect();

        let active_indices: Vec<usize> = drones
            .iter()
            .enumerate()
            .filter(|(_, d)| d.is_active)
            .map(|(i, _)| i)
            .collect();

        if active_indices.is_empty() {
            return targets;
        }

        let unexplored_coords = grid.get_unexplored_coords();
        if unexplored_coords.is_empty() {
            for &idx in &active_indices {
                drones[idx].current_centroid = drones[idx].position;
                drones[idx].claimed_cell_count = 0;
            }
            return targets;
        }

        // Subsample coordinates when map is large for real-time responsiveness
        let n_unexplored = unexplored_coords.len();
        let step = if n_unexplored > 5000 {
            n_unexplored / 5000 + 1
        } else {
            1
        };

        let k_active = active_indices.len();
        let mut partitions: Vec<Vec<Vec2>> = vec![Vec::new(); k_active];
        let mut nearest_global: Vec<(f64, Vec2)> = vec![(f64::INFINITY, Vec2::ZERO); k_active];

        for &coord in unexplored_coords.iter().step_by(step) {
            let mut best_k = 0usize;
            let mut best_dist = f64::INFINITY;

            for (k, &drone_idx) in active_indices.iter().enumerate() {
                let dist = (coord - drones[drone_idx].position).norm();
                if dist < nearest_global[k].0 {
                    nearest_global[k] = (dist, coord);
                }
                if dist < best_dist {
                    best_dist = dist;
                    best_k = k;
                }
            }
            partitions[best_k].push(coord);
        }

        for (k, &drone_idx) in active_indices.iter().enumerate() {
            let claimed = &partitions[k];
            drones[drone_idx].claimed_cell_count = claimed.len();

            if claimed.is_empty() {
                let fallback = nearest_global[k].1;
                drones[drone_idx].current_centroid = fallback;
                targets.insert(drones[drone_idx].id, Some(fallback));
                continue;
            }

            let d_pos = drones[drone_idx].position;
            let d_vel = drones[drone_idx].velocity;
            let speed = d_vel.norm();
            let v_unit = if speed > 0.2 {
                Some(d_vel / speed)
            } else {
                None
            };

            let mut weighted_sum = Vec2::ZERO;
            let mut weight_total = 0.0;

            for &cell in claimed {
                let d_to_c = cell - d_pos;
                let dist = d_to_c.norm();
                let prox_w = 1.0 / (dist + self.proximity_offset);
                let mom_w = match v_unit {
                    Some(vu) => {
                        let cos_theta = d_to_c.dot(vu) / (dist + 1e-6);
                        (self.momentum_weight * cos_theta).exp()
                    }
                    None => 1.0,
                };
                let w = prox_w * mom_w;
                weighted_sum += cell * w;
                weight_total += w;
            }

            let centroid = if weight_total > 0.0 {
                weighted_sum / weight_total
            } else {
                d_pos
            };

            drones[drone_idx].current_centroid = centroid;
            targets.insert(drones[drone_idx].id, Some(centroid));
        }

        targets
    }
}

#[derive(Debug, Clone)]
pub struct SafetyEngineAPF {
    pub wall_safety_dist: f64,
    pub wall_repulsion_gain: f64,
    pub drone_safety_dist: f64,
    pub drone_repulsion_gain: f64,
    pub slide_gain: f64,
}

impl Default for SafetyEngineAPF {
    fn default() -> Self {
        Self {
            wall_safety_dist: 4.5,
            wall_repulsion_gain: 32.0,
            drone_safety_dist: 5.0,
            drone_repulsion_gain: 24.0,
            slide_gain: 6.0,
        }
    }
}

impl SafetyEngineAPF {
    /// Calculates normal repulsive force away from walls plus tangential sliding force
    /// along the wall toward the target.
    pub fn compute_wall_repulsion(&self, drone: &mut Drone, grid: &OccupancyGrid) -> Vec2 {
        let (dist, gx, gy) = grid.get_distance_and_gradient(drone.position);

        if dist <= 0.8 {
            drone.collision_count += 1;
            let normal = Vec2::new(gx, gy);
            let norm_mag = normal.norm();
            if norm_mag > 1e-4 {
                return (normal / norm_mag) * (self.wall_repulsion_gain * 2.0);
            }
            // Deterministic outward fallback toward grid center if gradient vanishes inside wall
            let center = Vec2::new(grid.width as f64 * 0.5, grid.height as f64 * 0.5);
            return (center - drone.position).normalized() * self.wall_repulsion_gain;
        }

        if dist < self.wall_safety_dist {
            let grad = Vec2::new(gx, gy);
            let grad_mag = grad.norm();
            let normal = if grad_mag > 1e-4 {
                grad / grad_mag
            } else {
                Vec2::new(1.0, 0.0)
            };

            let rep_mag = (self.wall_repulsion_gain
                * (1.0 / dist - 1.0 / self.wall_safety_dist)
                / dist.powf(1.2))
            .min(40.0);
            let f_rep = normal * rep_mag;

            // Tangential wall-following vector perpendicular to normal
            let t1 = Vec2::new(-normal.y, normal.x);
            let to_target = drone.current_centroid - drone.position;
            let tangent = if to_target.dot(t1) >= 0.0 { t1 } else { t1 * -1.0 };
            let f_slide = tangent * self.slide_gain * (1.0 - dist / self.wall_safety_dist);

            return f_rep + f_slide;
        }

        Vec2::ZERO
    }

    /// Calculates mutual repulsive force to keep active drones safely separated.
    pub fn compute_inter_drone_repulsion(&self, drone_idx: usize, drones: &[Drone]) -> Vec2 {
        let drone = &drones[drone_idx];
        let mut total_repulsion = Vec2::ZERO;

        for (j, other) in drones.iter().enumerate() {
            if j == drone_idx || !other.is_active {
                continue;
            }
            let diff = drone.position - other.position;
            let dist = diff.norm();
            if dist > 1e-3 && dist < self.drone_safety_dist {
                let direction = diff / dist;
                let magnitude = (self.drone_repulsion_gain
                    * (1.0 / dist - 1.0 / self.drone_safety_dist)
                    / (dist * dist))
                    .min(25.0);
                total_repulsion += direction * magnitude;
            }
        }

        total_repulsion
    }
}

#[derive(Debug, Clone)]
pub struct SwarmController {
    pub attraction_gain: f64,
    pub voronoi_planner: VoronoiGlobalPlanner,
    pub safety_engine: SafetyEngineAPF,
}

impl Default for SwarmController {
    fn default() -> Self {
        Self {
            attraction_gain: 2.0,
            voronoi_planner: VoronoiGlobalPlanner::default(),
            safety_engine: SafetyEngineAPF::default(),
        }
    }
}

impl SwarmController {
    pub fn compute_forces(&self, drones: &mut [Drone], grid: &OccupancyGrid) -> HashMap<usize, Vec2> {
        let targets = self.voronoi_planner.compute_targets(drones, grid);
        let mut forces = HashMap::with_capacity(drones.len());

        for i in 0..drones.len() {
            if !drones[i].is_active {
                forces.insert(drones[i].id, Vec2::ZERO);
                continue;
            }

            let mut f_att = Vec2::ZERO;
            if let Some(Some(target)) = targets.get(&drones[i].id) {
                let to_target = *target - drones[i].position;
                let dist = to_target.norm();
                if dist > 0.1 {
                    let unit_dir = to_target / dist;
                    f_att = unit_dir * (dist * self.attraction_gain).min(6.5);
                }
            }

            let f_rep_drone = self.safety_engine.compute_inter_drone_repulsion(i, drones);
            let f_rep_wall = self.safety_engine.compute_wall_repulsion(&mut drones[i], grid);

            forces.insert(drones[i].id, f_att + f_rep_wall + f_rep_drone);
        }

        forces
    }
}
