# Mathematical Working of the Decentralized Swarm Reconnaissance System

This document details the exact mathematical formulations, equations, parameters, and discrete algorithms implemented across the codebase.

---

## 1. Environment Representation & Sensor Model

**Source:** [`src/environment.rs`](src/environment.rs)

The disaster zone is modeled as a 2D discrete occupancy grid $\Omega = \{0, \dots, W-1\} \times \{0, \dots, H-1\}$ (default $W = 100,\; H = 100$, resolution $1.0\text{ m/cell}$). Each cell $(x, y) \in \Omega$ stores one of three states:

$$G(x, y) \in \begin{cases} 0 & \text{Explored} \\ 1 & \text{Unexplored} \\ 2 & \text{Wall / Obstacle} \end{cases}$$

### 1.1 Sensor Footprint
An active drone at continuous position $p = (p_x, p_y)$ with sensor radius $R$ (default $R = 6.0$) marks every unexplored cell inside the closed Euclidean disk of radius $R$ as explored (`update_sensor_coverage`):

$$G(x, y) \leftarrow 0 \quad \text{for all } (x, y) \in \Omega \text{ such that } G(x, y) = 1 \text{ and } (x - p_x)^2 + (y - p_y)^2 \le R^2$$

Wall cells ($G(x,y) = 2$) remain unchanged.

### 1.2 Coverage Ratio
Mission progress (`get_coverage_ratio`) is the fraction of traversable cells that have been explored:

$$C = \frac{|\{(x,y) \in \Omega : G(x,y) = 0\}|}{|\{(x,y) \in \Omega : G(x,y) \in \{0, 1\}\}|}$$

(If no traversable cells exist, $C = 1.0$.)

---

## 2. Exact 2D Euclidean Distance Transform (EDT) & Spatial Gradients

**Source:** [`src/environment.rs`](src/environment.rs) (`update_wall_cache`, `edt_1d`, `get_distance_and_gradient`)

To compute obstacle repulsion in $O(1)$ per drone per step without brute-force searches over wall cells, the grid precomputes the exact Euclidean distance from every cell to the nearest wall set $\mathcal{W} = \{(x', y') \in \Omega : G(x', y') = 2\}$:

$$D(x, y) = \min_{(x', y') \in \mathcal{W}} \sqrt{(x - x')^2 + (y - y')^2}$$

### 2.1 Separable 2-Pass Computation (Felzenszwalb–Huttenlocher)
Squaring the distance allows the 2D minimization to decouple into two 1D transforms in $O(W \cdot H)$ time:

$$D^2(x, y) = \min_{x' \in [0, W)} \left( (x - x')^2 + \underbrace{\min_{y' \in [0, H)} \Big((y - y')^2 + d_0(x', y')\Big)}_{d_1(x', y)} \right)$$

where the initial indicator field is:

$$d_0(x, y) = \begin{cases} 0 & \text{if } G(x, y) = 2 \\ 10^{20} \; (\text{INF}) & \text{otherwise} \end{cases}$$

- **Pass 1 (Columns):** Computes $d_1(x, y)$ along each column $x \in [0, W)$.
- **Pass 2 (Rows):** Computes $D^2(x, y)$ along each row $y \in [0, H)$ from $d_1$, then stores $D(x, y) = \sqrt{\max(0, D^2(x, y))}$.

### 2.2 1D Lower Envelope of Parabolas (`edt_1d`)
Given a 1D array $f[0 \dots n-1]$, the 1D transform evaluates:

$$\operatorname{out}[q] = \min_{p \in \{0, \dots, n-1\}} \big((q - p)^2 + f[p]\big)$$

Each root $p$ defines an upward unit parabola $y_p(q) = (q - p)^2 + f[p]$. Two parabolas rooted at $v_k$ and $q$ ($q > v_k$) intersect at the abscissa:

$$s(q, v_k) = \frac{(f[q] + q^2) - (f[v_k] + v_k^2)}{2(q - v_k)}$$

1. **Envelope Construction:** Maintain a stack of active parabola roots $v[0 \dots k]$ and intersection boundaries $z[0 \dots k+1]$ with $z[0] = -\infty,\; z[k+1] = +\infty$. For each $q = 1 \dots n-1$:
   - While $s(q, v[k]) \le z[k]$, parabola $v[k]$ is strictly above the lower envelope everywhere and is popped ($k \leftarrow k - 1$).
   - Push $v[k+1] = q$, $z[k+1] = s(q, v[k])$, and $z[k+2] = +\infty$.
2. **Envelope Sampling:** For $q = 0 \dots n-1$, advance $k$ while $z[k+1] < q$, then evaluate $\operatorname{out}[q] = (q - v[k])^2 + f[v[k]]$.

### 2.3 Finite-Difference Wall Gradient Field
From $D(x, y)$, the outward gradient vector $\nabla D(x, y) = (g_x, g_y)$ pointing away from the nearest wall is computed via central differences on interior cells and one-sided differences at grid borders:

$$g_x(x, y) = \begin{cases} 0 & W \le 1 \\ D(1, y) - D(0, y) & x = 0 \\ D(W-1, y) - D(W-2, y) & x = W - 1 \\ \tfrac{1}{2}\big(D(x+1, y) - D(x-1, y)\big) & 1 \le x \le W - 2 \end{cases}$$

$$g_y(x, y) = \begin{cases} 0 & H \le 1 \\ D(x, 1) - D(x, 0) & y = 0 \\ D(x, H-1) - D(x, H-2) & y = H - 1 \\ \tfrac{1}{2}\big(D(x, y+1) - D(x, y-1)\big) & 1 \le y \le H - 2 \end{cases}$$

For a continuous drone coordinate $p = (p_x, p_y)$, `get_distance_and_gradient` rounds to nearest grid indices:

$$i_x = \operatorname{clamp}(\operatorname{round}(p_x), 0, W-1), \qquad i_y = \operatorname{clamp}(\operatorname{round}(p_y), 0, H-1)$$

and returns $\big(D(i_x, i_y),\; g_x(i_x, i_y),\; g_y(i_x, i_y)\big)$.

---

## 3. Global Task Allocation: Momentum-Weighted Voronoi Partitioning

**Source:** [`src/planner.rs`](src/planner.rs) (`VoronoiGlobalPlanner::compute_targets`)

Let $\mathcal{A} = \{k : \text{drone}_k \text{ is active}\}$ be the set of active drones with positions $\{p_k\}_{k \in \mathcal{A}}$ and velocities $\{v_k\}_{k \in \mathcal{A}}$. Let $\mathcal{U} = \{(x, y) \in \Omega : G(x, y) = 1\}$ be the set of unexplored cells. When $|\mathcal{U}| > 5000$, a strided subset $\tilde{\mathcal{U}}$ is taken with stride $\lfloor |\mathcal{U}| / 5000 \rfloor + 1$.

### 3.1 Voronoi Territory Partitioning
Every sampled unexplored cell $c \in \tilde{\mathcal{U}}$ is claimed exclusively by the closest active drone in Euclidean norm:

$$k^*(c) = \arg\min_{k \in \mathcal{A}} \|c - p_k\|_2$$

$$\mathcal{V}_k = \{c \in \tilde{\mathcal{U}} : k^*(c) = k\}$$

- **Automatic Fault Rebalancing:** Crashed drones are absent from $\mathcal{A}$. On the first tick after a failure, all cells previously in the failed drone's Voronoi cell are automatically absorbed into the nearest surviving drones' $\mathcal{V}_k$.
- **Empty Partition Fallback:** Simultaneously, each drone tracks its globally closest unexplored cell $c_{\text{near}, k} = \arg\min_{c \in \tilde{\mathcal{U}}} \|c - p_k\|_2$. If $\mathcal{V}_k = \emptyset$, its target is set directly to $T_k = c_{\text{near}, k}$.

### 3.2 Proximity & Kinematic Momentum Weighting
Moving toward an unweighted geometric mean of $\mathcal{V}_k$ causes oscillatory "ping-pong" behavior between disconnected unexplored pockets on opposite sides of a drone. Instead, each cell $c \in \mathcal{V}_k$ is assigned a composite weight:

$$w(c) = w_{\text{prox}}(c) \cdot w_{\text{mom}}(c)$$

1. **Proximity Weight** ($\delta_p = \text{proximity\_offset} = 6.0$):
   $$w_{\text{prox}}(c) = \frac{1}{\|c - p_k\|_2 + \delta_p}$$
   Pulls the target toward nearby frontier cells before distant ones.

2. **Kinematic Momentum Weight** ($\beta = \text{momentum\_weight} = 1.2$, $\epsilon = 10^{-6}$):
   Let $\Delta_c = c - p_k$ and $d_c = \|\Delta_c\|_2$. If drone speed $\|v_k\|_2 > 0.2$, let unit heading be $\hat{v}_k = v_k / \|v_k\|_2$:
   $$w_{\text{mom}}(c) = \begin{cases} \exp\!\left(\beta \cdot \dfrac{\Delta_c \cdot \hat{v}_k}{d_c + \epsilon}\right) & \text{if } \|v_k\|_2 > 0.2 \\ 1.0 & \text{otherwise} \end{cases}$$
   Because $\frac{\Delta_c \cdot \hat{v}_k}{d_c} \approx \cos\theta_c \in [-1, 1]$, cells directly ahead ($\theta_c = 0$) receive weight $e^{1.2} \approx 3.32$, whereas cells directly behind ($\theta_c = \pi$) receive $e^{-1.2} \approx 0.30$—an $\approx 11\times$ directional preference that suppresses mid-flight reversals.

3. **Weighted Target Centroid:**
   $$T_k = \frac{\sum_{c \in \mathcal{V}_k} w(c)\, c}{\sum_{c \in \mathcal{V}_k} w(c)}$$
   (Falls back to $T_k = p_k$ if $\sum w(c) \le 0$.)

---

## 4. Local Navigation: Artificial Potential Fields (APF) + Wall Sliding

**Source:** [`src/planner.rs`](src/planner.rs) (`SafetyEngineAPF`, `SwarmController::compute_forces`)

Each active drone $i$ computes its net steering force as the superposition of three fields:

$$F_i = F_{\text{att}, i} + F_{\text{wall}, i} + F_{\text{drone}, i}$$

### 4.1 Target Attraction Force ($F_{\text{att}, i}$)
Given target centroid $T_i$, let $\vec{r}_i = T_i - p_i$ and $d_T = \|\vec{r}_i\|_2$ ($k_{\text{att}} = 2.0$):

$$F_{\text{att}, i} = \begin{cases} \dfrac{\vec{r}_i}{d_T} \cdot \min(k_{\text{att}}\, d_T,\; 6.5) & \text{if } d_T > 0.1 \\ \vec{0} & \text{otherwise} \end{cases}$$

### 4.2 Wall Repulsion & Tangential Sliding ($F_{\text{wall}, i}$)
Let $(d, g_x, g_y)$ be the EDT distance and gradient at $p_i$, $\vec{g} = (g_x, g_y)$, and $\hat{n} = \vec{g} / \|\vec{g}\|_2$. With `wall_safety_dist` $d_{w,\text{safe}} = 4.5$, `wall_repulsion_gain` $k_w = 32.0$, and `slide_gain` $k_s = 6.0$:

1. **Emergency / Collision Regime ($d \le 0.8$):**
   Increments `collision_count` and applies an emergency outward impulse:
   $$F_{\text{wall}, i} = \begin{cases} 2 k_w\, \hat{n} & \text{if } \|\vec{g}\|_2 > 10^{-4} \\ k_w\, \dfrac{p_{\text{center}} - p_i}{\|p_{\text{center}} - p_i\|_2} & \text{otherwise} \end{cases}$$
   where $p_{\text{center}} = (W/2, H/2)$ and $2 k_w = 64.0$.

2. **Safety Buffer Regime ($0.8 < d < d_{w,\text{safe}}$):**
   If $\|\vec{g}\|_2 \le 10^{-4}$, fallback normal is $\hat{n} = (1, 0)$.
   - **Normal Repulsion Force:**
     $$F_{\text{rep}, i} = \hat{n} \cdot \min\!\left(k_w\, \frac{\frac{1}{d} - \frac{1}{d_{w,\text{safe}}}}{d^{1.2}},\; 40.0\right)$$
   - **Tangential Wall-Sliding Force:**
     Construct $\vec{t}_1 = (-n_y, n_x)$ orthogonal to $\hat{n}$ ($\hat{n} \cdot \vec{t}_1 = 0$), and select the sign that aligns with the direction to the goal $T_i$:
     $$\hat{t} = \begin{cases} \vec{t}_1 & \text{if } (T_i - p_i) \cdot \vec{t}_1 \ge 0 \\ -\vec{t}_1 & \text{otherwise} \end{cases}$$
     $$F_{\text{slide}, i} = \hat{t} \cdot k_s \left(1 - \frac{d}{d_{w,\text{safe}}}\right)$$
     Because $F_{\text{slide}, i} \perp F_{\text{rep}, i}$, a drone approaching a wall nearly head-on does not stall at the APF saddle point ($F_{\text{att}} + F_{\text{rep}} \approx \vec{0}$); instead, $F_{\text{slide}, i}$ steers it smoothly along the wall face toward breaches/doorways.
   - **Combined Wall Force:** $F_{\text{wall}, i} = F_{\text{rep}, i} + F_{\text{slide}, i}$.

3. **Clear Space ($d \ge d_{w,\text{safe}}$):**
   $$F_{\text{wall}, i} = \vec{0}$$

### 4.3 Inter-Drone Repulsion Force ($F_{\text{drone}, i}$)
To prevent mid-air collisions between active drones, with `drone_safety_dist` $d_{d,\text{safe}} = 5.0$ and `drone_repulsion_gain` $k_d = 24.0$:

$$F_{\text{drone}, i} = \sum_{\substack{j \in \mathcal{A},\; j \ne i \\ 10^{-3} < d_{ij} < d_{d,\text{safe}}}} \frac{p_i - p_j}{d_{ij}} \cdot \min\!\left(k_d\, \frac{\frac{1}{d_{ij}} - \frac{1}{d_{d,\text{safe}}}}{d_{ij}^2},\; 25.0\right), \qquad d_{ij} = \|p_i - p_j\|_2$$

---

## 5. Discrete-Time Kinematics (Semi-Implicit Euler)

**Source:** [`src/drone.rs`](src/drone.rs) (`Drone::apply_physics`)

Each active drone treats the total control force $F_t$ as commanded acceleration (unit mass), integrated over time step $\Delta t$ (default $\Delta t = 0.5$) with linear air drag $\gamma = 0.08$, maximum acceleration $a_{\max} = 4.0$, maximum speed $v_{\max} = 3.0$, and wall-margin $m = 1.5$:

1. **Acceleration Saturation:**
   $$a_t = \begin{cases} F_t & \|F_t\|_2 \le a_{\max} \\ a_{\max} \dfrac{F_t}{\|F_t\|_2} & \|F_t\|_2 > a_{\max} \end{cases}$$

2. **Damped Velocity Update & Saturation:**
   $$\tilde{v}_{t+1} = (1 - \gamma)\, v_t + a_t\, \Delta t$$
   $$v_{t+1} = \begin{cases} \tilde{v}_{t+1} & \|\tilde{v}_{t+1}\|_2 \le v_{\max} \\ v_{\max} \dfrac{\tilde{v}_{t+1}}{\|\tilde{v}_{t+1}\|_2} & \|\tilde{v}_{t+1}\|_2 > v_{\max} \end{cases}$$

3. **Semi-Implicit Position Update & Domain Clamping:**
   $$p_{t+1} = \Big(\operatorname{clamp}(p_{x,t} + v_{x,t+1}\Delta t,\; m,\; W - 1 - m),\;\; \operatorname{clamp}(p_{y,t} + v_{y,t+1}\Delta t,\; m,\; H - 1 - m)\Big)$$

Note that under zero force ($a_t = \vec{0}$), velocity decays exponentially as $v_{t+k} = (0.92)^k v_t$, providing natural damping when a drone reaches its target.

---

## 6. Decentralized Map Synchronization & Fault Detection

**Source:** [`src/zenoh_net.rs`](src/zenoh_net.rs) (`ZenohDronePeer`)

In distributed mode, each drone maintains its own independent occupancy grid $G_i$ and peer table without shared memory.

### 6.1 Monotonic Semilattice Map Merging
Ignoring static walls ($G(x,y) = 2$), the exploration state of each traversable cell forms a two-element join-semilattice under logical disjunction ($\lor$, where $\text{Explored} = 1$, $\text{Unexplored} = 0$):
- **Patch updates (`CoveragePatchMsg`):** Peer $j$ broadcasts $(p_j, R_j)$, and peer $i$ applies the sensor disk operator (§1.1) onto $G_i$.
- **Bitset gossip (`MapSyncMsg`):** Every 5 steps (`step_count % 5 == 0`), peer $j$ packs all `Explored` flags into a bit vector $b \in \{0, 1\}^{\lceil WH / 8 \rceil}$ ($1{,}250\text{ bytes}$ for $100 \times 100$), mapping linear index $\ell = yW + x$ to byte $\ell \gg 3$ and bit $\ell \mathbin{\&} 7$. Receiver $i$ merges:
  $$G_i(\ell) \leftarrow 0 \quad \text{if } G_i(\ell) = 1 \text{ and } \Big((b[\ell \gg 3] \gg (\ell \mathbin{\&} 7)) \mathbin{\&} 1\Big) = 1$$

Because bitwise OR is **commutative, associative, and idempotent**, all surviving peers converge monotonically to the union of explored regions regardless of message arrival order or duplicates.

### 6.2 Heartbeat & Explicit Fault Detection
Peer $j$ is marked inactive (`is_active = false`) in peer $i$'s local `swarm_view` if either:
1. An explicit `FaultMsg` for $j$ is received, or
2. $t_i - t_{\text{last\_seen}, j} > \tau_{\text{timeout}}$ where $\tau_{\text{timeout}} = 6$ steps.

Once marked inactive, $j$ drops out of $\mathcal{A}$ in peer $i$'s local `VoronoiGlobalPlanner` and `SafetyEngineAPF` evaluations.

---

## 7. Baseline Comparison: Lawnmower (Boustrophedon) Sweep

**Source:** [`src/benchmark.rs`](src/benchmark.rs) (`LawnmowerDroneSweep`)

The baseline divides width $W$ into $N$ equal vertical lanes of width $L = W / N$. Drone $i \in \{0, \dots, N-1\}$ starts at $x_i = (i + 0.5)L$ and moves vertically at constant speed $v_{\text{lawn}} = 2.5$ with direction $d_i \in \{+1, -1\}$:
- **Boundary turn:** When $y$ reaches $5.0$ or $H - 5.0$, $d_i \leftarrow -d_i$ and $x_i \leftarrow \min(x_i + 1.5 R,\; W - 5.0)$.
- **Wall collision:** If the candidate next cell $(x_{\text{next}}, y_{\text{next}})$ has $G = 2$, the drone logs a collision/stall event, stays at $(x_i, y_i)$, and reverses $d_i \leftarrow -d_i$.

Because the lawnmower pattern has no gradient-following or tangential sliding, interior corridor walls trap drones in partial sub-lanes, leaving unvisited blindspots.
