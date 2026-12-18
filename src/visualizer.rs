//! Pure-Rust rasterizer and GIF89a LZW encoder for generating `swarm_reconnaissance.gif`.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use crate::environment::CellType;
use crate::simulation::SwarmSimulation;

const CANVAS_W: usize = 840;
const CANVAS_H: usize = 540;
const MAP_X0: usize = 20;
const MAP_Y0: usize = 20;
const MAP_SCALE: usize = 5; // 100 * 5 = 500 px

// 32-color global GIF palette (RGB)
const PALETTE: [[u8; 3]; 32] = [
    [6, 9, 14],      // 0: #06090e main background
    [13, 17, 23],    // 1: #0d1117 sidebar background
    [34, 42, 53],    // 2: #222a35 explored cell
    [11, 15, 20],    // 3: #0b0f14 unexplored cell
    [217, 83, 79],   // 4: #d9534f wall
    [48, 54, 61],    // 5: #30363d border / bar bg border
    [33, 38, 45],    // 6: #21262d progress bar bg
    [88, 166, 255],  // 7: #58a6ff title blue
    [201, 209, 217], // 8: #c9d1d9 primary text
    [139, 148, 158], // 9: #8b949e secondary text
    [57, 255, 20],   // 10: #39ff14 neon green (also drone 3)
    [255, 68, 68],   // 11: #ff4444 alert red
    [255, 0, 51],    // 12: #ff0033 failed X red
    [255, 255, 255], // 13: #ffffff white
    [0, 255, 255],   // 14: #00ffff drone 1 cyan
    [255, 0, 127],   // 15: #ff007f drone 2 magenta
    [255, 191, 0],   // 16: #ffbf00 drone 4 amber
    [157, 0, 255],   // 17: #9d00ff drone 5 purple
    [255, 87, 34],   // 18: #ff5722 drone 6 orange
    [0, 128, 128],   // 19: trail cyan dim
    [140, 0, 70],    // 20: trail magenta dim
    [25, 130, 12],   // 21: trail green dim
    [140, 105, 0],   // 22: trail amber dim
    [85, 0, 140],    // 23: trail purple dim
    [140, 48, 18],   // 24: trail orange dim
    [0, 0, 0],       // 25..31 padding
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
];

const IDX_BG: u8 = 0;
const IDX_SIDEBAR: u8 = 1;
const IDX_EXPLORED: u8 = 2;
const IDX_UNEXPLORED: u8 = 3;
const IDX_WALL: u8 = 4;
const IDX_BORDER: u8 = 5;
const IDX_BAR_BG: u8 = 6;
const IDX_BLUE: u8 = 7;
const IDX_TEXT: u8 = 8;
const IDX_MUTED: u8 = 9;
const IDX_GREEN: u8 = 10;
const IDX_ALERT: u8 = 11;
const IDX_FAILED: u8 = 12;
const IDX_WHITE: u8 = 13;

fn drone_palette_idx(drone_idx: usize) -> (u8, u8) {
    match drone_idx % 6 {
        0 => (14, 19),
        1 => (15, 20),
        2 => (10, 21),
        3 => (16, 22),
        4 => (17, 23),
        _ => (18, 24),
    }
}

struct Framebuffer {
    w: usize,
    h: usize,
    pixels: Vec<u8>,
}

impl Framebuffer {
    fn new(w: usize, h: usize, fill: u8) -> Self {
        Self {
            w,
            h,
            pixels: vec![fill; w * h],
        }
    }

    #[inline]
    fn set(&mut self, x: isize, y: isize, color: u8) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            self.pixels[(y as usize) * self.w + (x as usize)] = color;
        }
    }

    fn fill_rect(&mut self, x: usize, y: usize, w: usize, h: usize, color: u8) {
        let x1 = (x + w).min(self.w);
        let y1 = (y + h).min(self.h);
        for yy in y..y1 {
            let row = yy * self.w;
            for xx in x..x1 {
                self.pixels[row + xx] = color;
            }
        }
    }

    fn stroke_rect(&mut self, x: usize, y: usize, w: usize, h: usize, color: u8) {
        if w == 0 || h == 0 {
            return;
        }
        for xx in x..(x + w).min(self.w) {
            self.set(xx as isize, y as isize, color);
            self.set(xx as isize, (y + h - 1) as isize, color);
        }
        for yy in y..(y + h).min(self.h) {
            self.set(x as isize, yy as isize, color);
            self.set((x + w - 1) as isize, yy as isize, color);
        }
    }

    fn draw_line(&mut self, x0: isize, y0: isize, x1: isize, y1: isize, color: u8, dashed: bool) {
        let mut x = x0;
        let mut y = y0;
        let dx = (x1 - x0).abs();
        let dy = -(y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let mut step = 0usize;

        loop {
            if !dashed || (step / 4) % 2 == 0 {
                self.set(x, y, color);
            }
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
            step += 1;
        }
    }

    fn fill_circle(&mut self, cx: isize, cy: isize, r: isize, color: u8) {
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r * r {
                    self.set(cx + dx, cy + dy, color);
                }
            }
        }
    }

    fn draw_star(&mut self, cx: isize, cy: isize, color: u8) {
        for d in -4..=4 {
            self.set(cx + d, cy, color);
            self.set(cx, cy + d, color);
        }
        for d in -3..=3 {
            self.set(cx + d, cy + d, color);
            self.set(cx + d, cy - d, color);
        }
    }

    fn draw_x(&mut self, cx: isize, cy: isize, r: isize, color: u8) {
        for d in -r..=r {
            for t in -1..=1 {
                self.set(cx + d + t, cy + d, color);
                self.set(cx + d + t, cy - d, color);
            }
        }
    }

    fn draw_text(&mut self, mut x: isize, y: isize, text: &str, color: u8, scale: isize) {
        for ch in text.chars() {
            if ch == '\n' {
                continue;
            }
            let glyph = glyph_5x7(ch);
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 == 1 {
                        for sy in 0..scale {
                            for sx in 0..scale {
                                self.set(x + (col as isize) * scale + sx, y + (row as isize) * scale + sy, color);
                            }
                        }
                    }
                }
            }
            x += 6 * scale;
        }
    }
}

pub struct SwarmVisualizer;

impl SwarmVisualizer {
    pub fn create_animation(
        sim: &mut SwarmSimulation,
        output_filename: &str,
        max_steps: usize,
        coverage_target: f64,
        failure_step: Option<usize>,
        failed_drone_id: usize,
        fps: u16,
    ) -> io::Result<()> {
        let total_frames = max_steps.max(1);
        let delay_cs = (100u16 / fps.max(1)).max(2);

        let file = File::create(output_filename)?;
        let mut writer = BufWriter::new(file);
        write_gif_header(&mut writer, CANVAS_W as u16, CANVAS_H as u16)?;

        println!("Rendering simulation animation ({total_frames} frames)...");
        let mut coverage = *sim.coverage_history.last().unwrap_or(&0.0);

        for _frame in 0..total_frames {
            if let Some(f_step) = failure_step {
                if sim.step_count == f_step {
                    sim.inject_drone_failure(failed_drone_id);
                }
            }

            if coverage < coverage_target && sim.step_count < max_steps {
                coverage = sim.step();
            }

            let fb = render_frame(sim, coverage, max_steps, coverage_target);
            write_gif_frame(&mut writer, &fb, delay_cs)?;
        }

        // GIF Trailer
        writer.write_all(&[0x3B])?;
        writer.flush()?;
        println!("Animation successfully saved to: {output_filename}");
        Ok(())
    }
}

fn render_frame(
    sim: &SwarmSimulation,
    coverage: f64,
    max_steps: usize,
    coverage_target: f64,
) -> Framebuffer {
    let mut fb = Framebuffer::new(CANVAS_W, CANVAS_H, IDX_BG);

    // Map grid (origin lower -> flip Y so y=0 is bottom of map)
    let map_px_w = sim.width * MAP_SCALE;
    let map_px_h = sim.height * MAP_SCALE;

    for gy in 0..sim.height {
        let py = MAP_Y0 + (sim.height - 1 - gy) * MAP_SCALE;
        for gx in 0..sim.width {
            let color = match sim.grid.get(gx, gy) {
                CellType::Explored => IDX_EXPLORED,
                CellType::Unexplored => IDX_UNEXPLORED,
                CellType::Wall => IDX_WALL,
            };
            let px = MAP_X0 + gx * MAP_SCALE;
            fb.fill_rect(px, py, MAP_SCALE, MAP_SCALE, color);
        }
    }
    fb.stroke_rect(MAP_X0 - 1, MAP_Y0 - 1, map_px_w + 2, map_px_h + 2, IDX_BORDER);

    let to_px = |x: f64, y: f64| -> (isize, isize) {
        let px = MAP_X0 as f64 + x * MAP_SCALE as f64;
        let py = MAP_Y0 as f64 + ((sim.height as f64) - y) * MAP_SCALE as f64;
        (px.round() as isize, py.round() as isize)
    };

    // Draw trails, targets, and drones
    let mut active_count = 0usize;
    for (i, drone) in sim.drones.iter().enumerate() {
        let (body_col, trail_col) = drone_palette_idx(i);
        if drone.is_active {
            active_count += 1;

            // Trail
            for w in drone.history.windows(2) {
                let (x0, y0) = to_px(w[0].x, w[0].y);
                let (x1, y1) = to_px(w[1].x, w[1].y);
                fb.draw_line(x0, y0, x1, y1, trail_col, false);
            }

            // Attraction line & centroid star
            let (dx, dy) = to_px(drone.position.x, drone.position.y);
            let (tx, ty) = to_px(drone.current_centroid.x, drone.current_centroid.y);
            fb.draw_line(dx, dy, tx, ty, trail_col, true);
            fb.draw_star(tx, ty, body_col);

            // Drone body with white border
            fb.fill_circle(dx, dy, 6, IDX_WHITE);
            fb.fill_circle(dx, dy, 4, body_col);
        } else {
            let (dx, dy) = to_px(drone.position.x, drone.position.y);
            fb.draw_x(dx, dy, 6, IDX_FAILED);
        }
    }

    // Sidebar HUD
    let sx = 540usize;
    let sw = 280usize;
    fb.fill_rect(sx, 20, sw, 500, IDX_SIDEBAR);
    fb.stroke_rect(sx, 20, sw, 500, IDX_BORDER);

    fb.draw_text((sx + 14) as isize, 36, "MISSION TELEMETRY", IDX_BLUE, 2);
    fb.draw_text(
        (sx + 14) as isize,
        74,
        &format!("Step: {} / {}", sim.step_count, max_steps),
        IDX_TEXT,
        1,
    );
    fb.draw_text(
        (sx + 14) as isize,
        96,
        &format!("Coverage: {:.1}%", coverage * 100.0),
        IDX_GREEN,
        2,
    );

    // Progress bar
    let bar_x = sx + 14;
    let bar_y = 122;
    let bar_w = sw - 28;
    let bar_h = 14;
    fb.fill_rect(bar_x, bar_y, bar_w, bar_h, IDX_BAR_BG);
    fb.stroke_rect(bar_x, bar_y, bar_w, bar_h, IDX_BORDER);
    let fill_w = ((bar_w as f64) * (coverage / coverage_target.max(1e-6)).min(1.0)).round() as usize;
    if fill_w > 2 {
        fb.fill_rect(bar_x + 1, bar_y + 1, fill_w - 2, bar_h - 2, IDX_GREEN);
    }

    let total_drones = sim.drones.len();
    fb.draw_text(
        (sx + 14) as isize,
        152,
        &format!("Drones Active: {} / {}", active_count, total_drones),
        IDX_TEXT,
        1,
    );

    if active_count < total_drones {
        fb.draw_text((sx + 14) as isize, 174, "ALERT: DRONE DOWN", IDX_ALERT, 1);
        fb.draw_text((sx + 14) as isize, 188, "Swarm Re-partitioned!", IDX_ALERT, 1);
    } else if coverage >= coverage_target {
        fb.draw_text((sx + 14) as isize, 174, "MISSION ACCOMPLISHED", IDX_GREEN, 1);
    } else {
        fb.draw_text((sx + 14) as isize, 174, "Status: Autonomous Recon", IDX_GREEN, 1);
    }

    let legend_lines = [
        (230, "Legend & Mechanics:", IDX_TEXT),
        (248, "- Grey: Explored zone", IDX_MUTED),
        (262, "- Black: Unexplored rubble", IDX_MUTED),
        (276, "- Red: Wall (APF Shield)", IDX_MUTED),
        (290, "- Dots: Active Drones", IDX_MUTED),
        (304, "- Stars: Voronoi Centroids", IDX_MUTED),
        (318, "- Dashed: Attraction Vecs", IDX_MUTED),
        (332, "- Trails: Kinematic Path", IDX_MUTED),
        (360, "Decentralized Rules:", IDX_TEXT),
        (378, "1. Voronoi Partitioning", IDX_MUTED),
        (392, "2. APF Collision Shield", IDX_MUTED),
        (406, "3. Dynamic Fault Tolerance", IDX_MUTED),
        (440, "Engine: Pure Rust + Gazebo", IDX_BLUE),
    ];
    for (ly, line, col) in legend_lines {
        fb.draw_text((sx + 14) as isize, ly, line, col, 1);
    }

    fb
}

fn write_gif_header<W: Write>(w: &mut W, width: u16, height: u16) -> io::Result<()> {
    w.write_all(b"GIF89a")?;
    w.write_all(&width.to_le_bytes())?;
    w.write_all(&height.to_le_bytes())?;
    // Global color table flag=1, color res=4 (5 bits), sort=0, size=4 (2^(4+1)=32 colors)
    w.write_all(&[0xC4, 0x00, 0x00])?;
    for rgb in &PALETTE {
        w.write_all(rgb)?;
    }
    // Netscape 2.0 application extension for infinite looping
    w.write_all(&[
        0x21, 0xFF, 0x0B, b'N', b'E', b'T', b'S', b'C', b'A', b'P', b'E', b'2', b'.', b'0', 0x03,
        0x01, 0x00, 0x00, 0x00,
    ])?;
    Ok(())
}

fn write_gif_frame<W: Write>(w: &mut W, fb: &Framebuffer, delay_cs: u16) -> io::Result<()> {
    // Graphic Control Extension
    w.write_all(&[0x21, 0xF9, 0x04, 0x00])?;
    w.write_all(&delay_cs.to_le_bytes())?;
    w.write_all(&[0x00, 0x00])?;

    // Image Descriptor
    w.write_all(&[0x2C])?;
    w.write_all(&0u16.to_le_bytes())?;
    w.write_all(&0u16.to_le_bytes())?;
    w.write_all(&(fb.w as u16).to_le_bytes())?;
    w.write_all(&(fb.h as u16).to_le_bytes())?;
    w.write_all(&[0x00])?; // no local color table

    // LZW minimum code size = 5 (for 32-color palette)
    const MIN_CODE_SIZE: u8 = 5;
    w.write_all(&[MIN_CODE_SIZE])?;

    let compressed = lzw_encode(&fb.pixels, MIN_CODE_SIZE);
    for chunk in compressed.chunks(255) {
        w.write_all(&[chunk.len() as u8])?;
        w.write_all(chunk)?;
    }
    w.write_all(&[0x00])?; // Block terminator
    Ok(())
}

/// Standard GIF variable-width LZW compressor using 12-bit max code width.
fn lzw_encode(indices: &[u8], min_code_size: u8) -> Vec<u8> {
    let clear_code: u16 = 1 << min_code_size;
    let eoi_code: u16 = clear_code + 1;
    let mut next_code: u16 = eoi_code + 1;
    let mut code_size: u8 = min_code_size + 1;

    // Flat trie/hash table: (prefix_code, byte) -> code using open addressing
    const TABLE_CAP: usize = 8192;
    let mut keys = vec![u32::MAX; TABLE_CAP];
    let mut vals = vec![0u16; TABLE_CAP];

    let mut out = Vec::with_capacity(indices.len() / 2);
    let mut bit_buf: u32 = 0;
    let mut bit_cnt: u8 = 0;

    let emit = |code: u16, csize: u8, out: &mut Vec<u8>, bit_buf: &mut u32, bit_cnt: &mut u8| {
        *bit_buf |= (code as u32) << *bit_cnt;
        *bit_cnt += csize;
        while *bit_cnt >= 8 {
            out.push((*bit_buf & 0xFF) as u8);
            *bit_buf >>= 8;
            *bit_cnt -= 8;
        }
    };

    emit(clear_code, code_size, &mut out, &mut bit_buf, &mut bit_cnt);
    if indices.is_empty() {
        emit(eoi_code, code_size, &mut out, &mut bit_buf, &mut bit_cnt);
        if bit_cnt > 0 {
            out.push((bit_buf & 0xFF) as u8);
        }
        return out;
    }

    let mut prefix: u16 = indices[0] as u16;

    for &b in &indices[1..] {
        let key = ((prefix as u32) << 8) | (b as u32);
        let mut slot = ((key.wrapping_mul(2654435761)) >> 19) as usize & (TABLE_CAP - 1);
        let mut found = None;

        while keys[slot] != u32::MAX {
            if keys[slot] == key {
                found = Some(vals[slot]);
                break;
            }
            slot = (slot + 1) & (TABLE_CAP - 1);
        }

        if let Some(code) = found {
            prefix = code;
        } else {
            emit(prefix, code_size, &mut out, &mut bit_buf, &mut bit_cnt);
            if next_code < 4096 {
                keys[slot] = key;
                vals[slot] = next_code;
                if next_code == (1 << code_size) && code_size < 12 {
                    code_size += 1;
                }
                next_code += 1;
            } else {
                emit(clear_code, code_size, &mut out, &mut bit_buf, &mut bit_cnt);
                keys.fill(u32::MAX);
                next_code = eoi_code + 1;
                code_size = min_code_size + 1;
            }
            prefix = b as u16;
        }
    }

    emit(prefix, code_size, &mut out, &mut bit_buf, &mut bit_cnt);
    emit(eoi_code, code_size, &mut out, &mut bit_buf, &mut bit_cnt);
    if bit_cnt > 0 {
        out.push((bit_buf & 0xFF) as u8);
    }
    out
}

/// Minimal 5x7 ASCII bitmap font for HUD rendering.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        'a' => [0b00000, 0b00000, 0b01110, 0b00001, 0b01111, 0b10001, 0b01111],
        'b' => [0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b11110],
        'c' => [0b00000, 0b00000, 0b01110, 0b10000, 0b10000, 0b10001, 0b01110],
        'd' => [0b00001, 0b00001, 0b01111, 0b10001, 0b10001, 0b10001, 0b01111],
        'e' => [0b00000, 0b00000, 0b01110, 0b10001, 0b11111, 0b10000, 0b01110],
        'f' => [0b00110, 0b01001, 0b01000, 0b11100, 0b01000, 0b01000, 0b01000],
        'g' => [0b00000, 0b00000, 0b01111, 0b10001, 0b01111, 0b00001, 0b01110],
        'h' => [0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b10001],
        'i' => [0b00100, 0b00000, 0b01100, 0b00100, 0b00100, 0b00100, 0b01110],
        'j' => [0b00010, 0b00000, 0b00110, 0b00010, 0b00010, 0b10010, 0b01100],
        'k' => [0b10000, 0b10000, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010],
        'l' => [0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'm' => [0b00000, 0b00000, 0b11010, 0b10101, 0b10101, 0b10001, 0b10001],
        'n' => [0b00000, 0b00000, 0b11110, 0b10001, 0b10001, 0b10001, 0b10001],
        'o' => [0b00000, 0b00000, 0b01110, 0b10001, 0b10001, 0b10001, 0b01110],
        'p' => [0b00000, 0b00000, 0b11110, 0b10001, 0b11110, 0b10000, 0b10000],
        'q' => [0b00000, 0b00000, 0b01111, 0b10001, 0b01111, 0b00001, 0b00001],
        'r' => [0b00000, 0b00000, 0b10110, 0b11001, 0b10000, 0b10000, 0b10000],
        's' => [0b00000, 0b00000, 0b01111, 0b10000, 0b01110, 0b00001, 0b11110],
        't' => [0b01000, 0b01000, 0b11100, 0b01000, 0b01000, 0b01001, 0b00110],
        'u' => [0b00000, 0b00000, 0b10001, 0b10001, 0b10001, 0b10011, 0b01101],
        'v' => [0b00000, 0b00000, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'w' => [0b00000, 0b00000, 0b10001, 0b10001, 0b10101, 0b10101, 0b01010],
        'x' => [0b00000, 0b00000, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001],
        'y' => [0b00000, 0b00000, 0b10001, 0b10001, 0b01111, 0b00001, 0b01110],
        'z' => [0b00000, 0b00000, 0b11111, 0b00010, 0b00100, 0b01000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '&' => [0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101],
        '#' => [0b01010, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0b01010],
        _ => [0; 7],
    }
}
