//! CLI entry point for Decentralized Swarm Reconnaissance (Rust + Zenoh + Gazebo).

use std::env;
use std::path::Path;
use std::process;

use swarm_recon::benchmark::run_benchmark;
use swarm_recon::drone::Vec2;
use swarm_recon::gazebo::{export_gazebo_assets, run_gazebo_bridge};
use swarm_recon::simulation::SwarmSimulation;
use swarm_recon::visualizer::SwarmVisualizer;
use swarm_recon::zenoh_net::{run_standalone_node, run_zenoh_swarm_demo};

fn print_usage() {
    println!(
        r#"Decentralized Swarm Reconnaissance (Rust + Eclipse Zenoh + Gazebo Harmonic)

USAGE:
  swarm_recon <COMMAND> [OPTIONS]

COMMANDS:
  sim           Run simulation & render animated GIF (default if omitted)
  zenoh-swarm   Run multi-peer decentralized swarm over live Eclipse Zenoh pub/sub
  node          Run a single standalone drone peer node on the Zenoh network
  benchmark     Compare Decentralized Swarm vs Traditional Lawnmower sweep (SVG)
  export-sdf    Export Gazebo Harmonic SDF world & drone model files to ./gazebo
  gazebo        Run Zenoh-backed swarm controller against Gazebo Harmonic (`gz sim`)

OPTIONS (sim / zenoh-swarm / gazebo):
  --drones <N>       Number of drones (default: 4)
  --steps <N>        Maximum simulation steps (default: 150)
  --target <R>       Target coverage ratio 0.0..1.0 (default: 0.95)
  --fail-step <N>    Step to inject drone crash, -1 to disable (default: 50)
  --fail-id <ID>     Drone ID to crash (default: 2)
  --output <PATH>    Output GIF/SVG path
  --fps <N>          GIF framerate (default: 15)
  --dry-run          Preview Gazebo Twist commands + Zenoh without `gz` running

OPTIONS (node):
  --id <ID>          Drone peer ID (default: 1)
  --spawn <X,Y>      Optional initial position, e.g. 10,10
  --connect <EP>     Zenoh endpoint to connect (repeatable, e.g. tcp/127.0.0.1:7447)
  --listen <EP>      Zenoh endpoint to listen (repeatable)"#
    );
}

fn parse_arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.windows(2)
        .find(|w| w[0] == flag)
        .and_then(|w| w[1].parse::<T>().ok())
        .unwrap_or(default)
}

fn parse_multi_arg(args: &[String], flag: &str) -> Vec<String> {
    args.windows(2)
        .filter(|w| w[0] == flag)
        .map(|w| w[1].clone())
        .collect()
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn main() {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    if has_flag(&raw_args, "--help") || has_flag(&raw_args, "-h") {
        print_usage();
        return;
    }

    let (cmd, args) = match raw_args.first().map(|s| s.as_str()) {
        Some("sim") | Some("zenoh-swarm") | Some("node") | Some("benchmark")
        | Some("export-sdf") | Some("gazebo") => (raw_args[0].as_str(), &raw_args[1..]),
        _ => ("sim", raw_args.as_slice()),
    };

    let drones = parse_arg(args, "--drones", 4usize);
    let steps = parse_arg(args, "--steps", if cmd == "benchmark" { 200 } else { 150 });
    let target = parse_arg(args, "--target", if cmd == "benchmark" { 0.85 } else { 0.95 });
    let fail_step_raw = parse_arg(args, "--fail-step", 50isize);
    let failure_step = if fail_step_raw > 0 {
        Some(fail_step_raw as usize)
    } else {
        None
    };
    let fail_id = parse_arg(args, "--fail-id", 2usize);

    let res = match cmd {
        "sim" => {
            let output = parse_arg(args, "--output", "swarm_reconnaissance.gif".to_string());
            let fps = parse_arg(args, "--fps", 15u16);
            println!("{}", "=".repeat(65));
            println!("      DECENTRALIZED SWARM RECONNAISSANCE SIMULATOR (RUST)   ");
            println!("{}", "=".repeat(65));
            println!("Swarm Size:        {drones} autonomous drones");
            println!("Target Coverage:   {:.0}%", target * 100.0);
            println!("Max Steps:         {steps}");
            if let Some(fs) = failure_step {
                println!("Fault Tolerance:   Drone #{fail_id} fails at Step {fs}");
            } else {
                println!("Fault Tolerance:   Disabled");
            }
            println!("Output GIF:        {output}");
            println!("{}", "=".repeat(65));

            let mut sim = SwarmSimulation::new(100, 100, drones, 6.0, 0.5, None);
            let out = SwarmVisualizer::create_animation(
                &mut sim,
                &output,
                steps,
                target,
                failure_step,
                fail_id,
                fps,
            );
            if out.is_ok() {
                let final_cov = *sim.coverage_history.last().unwrap_or(&0.0);
                let active_left = sim.drones.iter().filter(|d| d.is_active).count();
                println!("\n{}", "=".repeat(65));
                println!("                 MISSION DEBRIEFING                      ");
                println!("{}", "=".repeat(65));
                println!("Total Steps Executed:   {}", sim.step_count);
                println!("Final Area Explored:    {:.1}%", final_cov * 100.0);
                println!("Active Drones Left:     {} / {}", active_left, sim.drones.len());
                println!("Animation saved to:     {output}");
                println!("{}", "=".repeat(65));
            }
            out
        }
        "zenoh-swarm" => run_zenoh_swarm_demo(drones, steps, target, failure_step, fail_id),
        "node" => {
            let id = parse_arg(args, "--id", 1usize);
            let spawn_str = parse_arg(args, "--spawn", String::new());
            let spawn = if let Some((xs, ys)) = spawn_str.split_once(',') {
                match (xs.trim().parse::<f64>(), ys.trim().parse::<f64>()) {
                    (Ok(x), Ok(y)) => Some(Vec2::new(x, y)),
                    _ => None,
                }
            } else {
                None
            };
            let connect = parse_multi_arg(args, "--connect");
            let listen = parse_multi_arg(args, "--listen");
            run_standalone_node(id, spawn, steps, target, &connect, &listen)
        }
        "benchmark" => {
            let output = parse_arg(args, "--output", "benchmark_comparison.svg".to_string());
            run_benchmark(steps, target, &output)
        }
        "export-sdf" => {
            let out_dir = parse_arg(args, "--output", "gazebo".to_string());
            let r = export_gazebo_assets(Path::new(&out_dir), drones);
            if r.is_ok() {
                println!(
                    "Exported Gazebo Harmonic SDF world & drone models to ./{out_dir}/"
                );
            }
            r
        }
        "gazebo" => {
            let dry_run = has_flag(args, "--dry-run");
            run_gazebo_bridge(drones, steps, target, failure_step, fail_id, dry_run)
        }
        _ => unreachable!(),
    };

    if let Err(err) = res {
        eprintln!("Error: {err}");
        process::exit(1);
    }
}
