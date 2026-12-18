//! Drone module representing individual autonomous agents in the swarm.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.x.hypot(self.y)
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.x * self.x + self.y * self.y
    }

    #[inline]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let mag = self.norm();
        if mag > 1e-9 {
            Self::new(self.x / mag, self.y / mag)
        } else {
            Self::ZERO
        }
    }
}

impl std::ops::Add for Vec2 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl std::ops::AddAssign for Vec2 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl std::ops::Sub for Vec2 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl std::ops::Mul<f64> for Vec2 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

impl std::ops::Div<f64> for Vec2 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self::new(self.x / rhs, self.y / rhs)
    }
}

#[derive(Debug, Clone)]
pub struct Drone {
    pub id: usize,
    pub position: Vec2,
    pub velocity: Vec2,
    pub sensor_radius: f64,
    pub max_speed: f64,
    pub max_accel: f64,
    pub drag: f64,
    pub color: &'static str,
    pub is_active: bool,
    pub history: Vec<Vec2>,
    pub current_centroid: Vec2,
    pub claimed_cell_count: usize,
    pub collision_count: usize,
}

impl Drone {
    pub fn new(id: usize, initial_position: Vec2, sensor_radius: f64, color: &'static str) -> Self {
        Self {
            id,
            position: initial_position,
            velocity: Vec2::ZERO,
            sensor_radius,
            max_speed: 3.0,
            max_accel: 4.0,
            drag: 0.08,
            color,
            is_active: true,
            history: vec![initial_position],
            current_centroid: initial_position,
            claimed_cell_count: 0,
            collision_count: 0,
        }
    }

    /// Updates drone velocity and position using semi-implicit Euler integration,
    /// air resistance damping, acceleration/velocity saturation, and boundary clamping.
    pub fn apply_physics(&mut self, force: Vec2, dt: f64, grid_bounds: (usize, usize)) {
        if !self.is_active {
            self.velocity = Vec2::ZERO;
            return;
        }

        let mut accel = force;
        let accel_mag = accel.norm();
        if accel_mag > self.max_accel {
            accel = (accel / accel_mag) * self.max_accel;
        }

        self.velocity = self.velocity * (1.0 - self.drag) + accel * dt;

        let speed = self.velocity.norm();
        if speed > self.max_speed {
            self.velocity = (self.velocity / speed) * self.max_speed;
        }

        let mut new_pos = self.position + self.velocity * dt;
        let margin = 1.5;
        new_pos.x = new_pos
            .x
            .clamp(margin, (grid_bounds.0 as f64) - 1.0 - margin);
        new_pos.y = new_pos
            .y
            .clamp(margin, (grid_bounds.1 as f64) - 1.0 - margin);

        self.position = new_pos;
        self.history.push(self.position);
    }

    /// Simulates drone crash / hardware failure.
    pub fn fail(&mut self) {
        self.is_active = false;
        self.velocity = Vec2::ZERO;
    }
}
