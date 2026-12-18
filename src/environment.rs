//! Environment module for Decentralized Swarm Reconnaissance.
//! Defines the OccupancyGrid representing the disaster zone:
//! 0 = Explored, 1 = Unexplored, 2 = Solid Wall / Obstacle.

use crate::drone::Vec2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CellType {
    Explored = 0,
    Unexplored = 1,
    Wall = 2,
}

#[derive(Debug, Clone, Copy)]
pub struct ObstacleRect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

#[derive(Debug, Clone)]
pub struct OccupancyGrid {
    pub width: usize,
    pub height: usize,
    pub resolution: f64,
    pub grid: Vec<CellType>,
    pub obstacles: Vec<ObstacleRect>,
    distance_to_wall: Vec<f64>,
    wall_grad_x: Vec<f64>,
    wall_grad_y: Vec<f64>,
}

impl OccupancyGrid {
    pub fn new(width: usize, height: usize, resolution: f64) -> Self {
        let len = width * height;
        Self {
            width,
            height,
            resolution,
            grid: vec![CellType::Unexplored; len],
            obstacles: Vec::new(),
            distance_to_wall: vec![0.0; len],
            wall_grad_x: vec![0.0; len],
            wall_grad_y: vec![0.0; len],
        }
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> CellType {
        self.grid[self.idx(x, y)]
    }

    /// Surrounds the map with solid concrete boundary walls.
    pub fn add_boundary_walls(&mut self, thickness: usize) {
        let t = thickness.min(self.width / 2).min(self.height / 2);
        for y in 0..self.height {
            for x in 0..self.width {
                if y < t || y >= self.height - t || x < t || x >= self.width - t {
                    let i = self.idx(x, y);
                    self.grid[i] = CellType::Wall;
                }
            }
        }
        self.update_wall_cache();
    }

    /// Adds a rectangular collapsed structure / wall.
    pub fn add_rectangular_obstacle(&mut self, x: usize, y: usize, w: usize, h: usize) {
        let x1 = (x + w).min(self.width);
        let y1 = (y + h).min(self.height);
        for yy in y..y1 {
            for xx in x..x1 {
                let i = self.idx(xx, yy);
                self.grid[i] = CellType::Wall;
            }
        }
        self.obstacles.push(ObstacleRect {
            x,
            y,
            w: x1.saturating_sub(x),
            h: y1.saturating_sub(y),
        });
        self.update_wall_cache();
    }

    /// Creates the collapsed urban/building floorplan with corridors,
    /// collapsed partitions, rubble clusters, and open plazas.
    pub fn add_disaster_zone_layout(&mut self) {
        self.obstacles.clear();
        self.add_boundary_walls(2);

        // Horizontal corridor walls with breaches
        let walls = [
            (15, 25, 45, 3),
            (70, 25, 25, 3),
            (5, 55, 35, 3),
            (50, 55, 45, 3),
            // Vertical dividing walls with doorways
            (35, 5, 3, 20),
            (65, 28, 3, 27),
            (35, 58, 3, 25),
            (70, 70, 3, 25),
        ];
        for (x, y, w, h) in walls {
            self.add_rectangular_obstacle(x, y, w, h);
        }

        // Rubble clusters (debris in rooms)
        let rubble_zones = [
            (18, 10, 6, 6),
            (75, 12, 8, 5),
            (20, 70, 8, 8),
            (48, 38, 7, 7),
            (82, 40, 6, 8),
            (52, 78, 6, 6),
            (80, 80, 6, 6),
        ];
        for (rx, ry, rw, rh) in rubble_zones {
            self.add_rectangular_obstacle(rx, ry, rw, rh);
        }
    }

    /// Computes exact 2D Euclidean Distance Transform (Felzenszwalb-Huttenlocher)
    /// and finite-difference gradients matching scipy.ndimage.distance_transform_edt + np.gradient.
    pub fn update_wall_cache(&mut self) {
        let w = self.width;
        let h = self.height;
        const INF: f64 = 1e20;

        let mut d = vec![INF; w * h];
        for (i, &cell) in self.grid.iter().enumerate() {
            if cell == CellType::Wall {
                d[i] = 0.0;
            }
        }

        // Pass 1: 1D squared EDT along each column
        let max_dim = w.max(h);
        let mut f = vec![0.0; max_dim];
        let mut v = vec![0usize; max_dim];
        let mut z = vec![0.0; max_dim + 1];
        let mut out = vec![0.0; max_dim];

        for x in 0..w {
            for y in 0..h {
                f[y] = d[y * w + x];
            }
            edt_1d(&f[..h], &mut out[..h], &mut v, &mut z);
            for y in 0..h {
                d[y * w + x] = out[y];
            }
        }

        // Pass 2: 1D squared EDT along each row
        for y in 0..h {
            let row_start = y * w;
            f[..w].copy_from_slice(&d[row_start..row_start + w]);
            edt_1d(&f[..w], &mut out[..w], &mut v, &mut z);
            for x in 0..w {
                self.distance_to_wall[row_start + x] = out[x].max(0.0).sqrt();
            }
        }

        // Compute spatial gradients (central differences inside, forward/backward at edges)
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let gx = if w <= 1 {
                    0.0
                } else if x == 0 {
                    self.distance_to_wall[y * w + 1] - self.distance_to_wall[idx]
                } else if x == w - 1 {
                    self.distance_to_wall[idx] - self.distance_to_wall[y * w + (w - 2)]
                } else {
                    0.5 * (self.distance_to_wall[y * w + x + 1]
                        - self.distance_to_wall[y * w + x - 1])
                };

                let gy = if h <= 1 {
                    0.0
                } else if y == 0 {
                    self.distance_to_wall[w + x] - self.distance_to_wall[idx]
                } else if y == h - 1 {
                    self.distance_to_wall[idx] - self.distance_to_wall[(h - 2) * w + x]
                } else {
                    0.5 * (self.distance_to_wall[(y + 1) * w + x]
                        - self.distance_to_wall[(y - 1) * w + x])
                };

                self.wall_grad_x[idx] = gx;
                self.wall_grad_y[idx] = gy;
            }
        }
    }

    /// Returns `(distance_to_nearest_wall, grad_x, grad_y)` at continuous coordinates.
    pub fn get_distance_and_gradient(&self, pos: Vec2) -> (f64, f64, f64) {
        let ix = pos.x.round().clamp(0.0, (self.width - 1) as f64) as usize;
        let iy = pos.y.round().clamp(0.0, (self.height - 1) as f64) as usize;
        let idx = self.idx(ix, iy);
        (
            self.distance_to_wall[idx],
            self.wall_grad_x[idx],
            self.wall_grad_y[idx],
        )
    }

    /// Marks unexplored cells within `sensor_radius` as explored (0). Solid walls remain walls.
    pub fn update_sensor_coverage(&mut self, drone_pos: Vec2, sensor_radius: f64) {
        let px = drone_pos.x;
        let py = drone_pos.y;
        let r = sensor_radius.ceil() as isize;
        let r_sq = sensor_radius * sensor_radius;

        let min_x = (px.floor() as isize - r).max(0) as usize;
        let max_x = (px.floor() as isize + r + 1).min(self.width as isize).max(0) as usize;
        let min_y = (py.floor() as isize - r).max(0) as usize;
        let max_y = (py.floor() as isize + r + 1).min(self.height as isize).max(0) as usize;

        for y in min_y..max_y {
            let dy = (y as f64) - py;
            let row = y * self.width;
            for x in min_x..max_x {
                let dx = (x as f64) - px;
                if dx * dx + dy * dy <= r_sq && self.grid[row + x] == CellType::Unexplored {
                    self.grid[row + x] = CellType::Explored;
                }
            }
        }
    }

    /// Returns coordinates of all unexplored cells.
    pub fn get_unexplored_coords(&self) -> Vec<Vec2> {
        let mut coords = Vec::new();
        for y in 0..self.height {
            let row = y * self.width;
            for x in 0..self.width {
                if self.grid[row + x] == CellType::Unexplored {
                    coords.push(Vec2::new(x as f64, y as f64));
                }
            }
        }
        coords
    }

    /// Calculates current coverage ratio: explored / (explored + unexplored).
    pub fn get_coverage_ratio(&self) -> f64 {
        let mut explored = 0usize;
        let mut unexplored = 0usize;
        for &cell in &self.grid {
            match cell {
                CellType::Explored => explored += 1,
                CellType::Unexplored => unexplored += 1,
                CellType::Wall => {}
            }
        }
        let total = explored + unexplored;
        if total == 0 {
            1.0
        } else {
            (explored as f64) / (total as f64)
        }
    }
}

/// 1D squared Euclidean distance transform via lower envelope of parabolas.
fn edt_1d(f: &[f64], out: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        loop {
            let vk = v[k];
            let s = ((f[q] + (q * q) as f64) - (f[vk] + (vk * vk) as f64))
                / (2.0 * (q as f64 - vk as f64));
            if s <= z[k] {
                if k == 0 {
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
        if k == 0 && v[0] != q {
            let vk = v[0];
            let s = ((f[q] + (q * q) as f64) - (f[vk] + (vk * vk) as f64))
                / (2.0 * (q as f64 - vk as f64));
            if s <= z[0] {
                v[0] = q;
                z[0] = f64::NEG_INFINITY;
                z[1] = f64::INFINITY;
            }
        }
    }

    let mut k = 0usize;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let dx = q as f64 - v[k] as f64;
        out[q] = dx * dx + f[v[k]];
    }
}
