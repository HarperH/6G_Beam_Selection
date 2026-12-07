"""
Generate reproducible Sionna channel trajectories to be used for training and testing the models
"""
import argparse
import hashlib
import json
import os
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import warehouse_sionna_pilot as base
from check_warehouse_physics import beam_power
from sionna.rt import PathSolver
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


STATE_COLUMNS = ["rx_x", "rx_y", "rx_vx", "rx_vy",
                 "obstacle_x", "obstacle_y", "obstacle_vx", "obstacle_vy"]
"Keep training, validation, and test seeds separate so the model is not scored on its own training routes."
SPLIT_SEEDS = {"train": 41000, "validation": 52000, "test": 63000}


def make_route(receiver, route_seed, dt, fixed_duration):
    "Create one receiver route and obstacle motion. Matching seeds keep the comparisons paired."
    "Paired obstacle conditions share the receiver route and initial obstacle pose."
    rng = np.random.default_rng(route_seed)
    speed = base.SPEEDS[receiver]
    duration = fixed_duration if speed == 0 else 12.0/speed
    times = np.arange(0.0, duration+1e-10, dt)
    state = np.zeros((len(times),8), dtype=np.float64)
    state[:,0] = rng.uniform(22.0,27.0)
    direction = float(rng.choice([-1,1]))
    if speed == 0:
        state[:,1] = rng.uniform(7.0,13.0)
    else:
        state[:,1] = (4.0 if direction>0 else 16.0) + direction*speed*times
        state[:,3] = direction*speed
    state[:,4] = rng.uniform(10.0,15.0)
    obstacle_y = rng.uniform(6.5,13.5)
    obstacle_v = float(rng.choice([-1,1])) * rng.uniform(1.0,2.0)
    next_change = rng.uniform(0.6,1.8)
    for i,t in enumerate(times):
        if i:
            obstacle_y += obstacle_v*dt
            if obstacle_y < 6:
                obstacle_y,obstacle_v = 12-obstacle_y,abs(obstacle_v)
            elif obstacle_y > 14:
                obstacle_y,obstacle_v = 28-obstacle_y,-abs(obstacle_v)
        if t >= next_change:
            obstacle_v = float(rng.choice([-1,1])) * rng.uniform(1.0,2.0)
            next_change = t + rng.uniform(0.6,1.8)
        state[i,5] = obstacle_y
        state[i,7] = obstacle_v
    return times,state


def atomic_npz(path, **arrays):
    "Finish writing a temporary file before replacing the checkpoint, so an interrupted save is not treated as complete."
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**arrays)
    os.replace(tmp,path)


def dataset_scene(mesh_dir, layout):
    "Move the base racks to their final asymmetric positions."
    scene,rx,blocker = base.build_scene(mesh_dir)
    if layout == "asymmetric":
        scene.get("rack_0").position = [10.5,3.0,2.0]
        scene.get("rack_1").position = [17.0,17.0,2.0]
    return scene,rx,blocker


def plot_layout(out, layout):
    "Draw the rack footprints and the allowed receiver and obstacle regions for this dataset."
    racks = ([(7,1.5,7,3),(13.5,15.5,7,3)] if layout=="asymmetric"
             else base.RACKS)
    fig,ax = plt.subplots(figsize=(8,5))
    ax.add_patch(Rectangle((0,0),30,20,fill=False,color="black"))
    for x,y,w,h in racks:
        ax.add_patch(Rectangle((x,y),w,h,color="gray"))
    ax.plot(2,10,"^",label="Base station (height 3 m)")
    ax.add_patch(Rectangle((22,4),5,12,alpha=.15,color="blue"))
    ax.plot([],[],color="blue",label="Moving-receiver route region")
    ax.add_patch(Rectangle((10,6),5,8,alpha=.15,color="orange"))
    ax.plot([],[],color="orange",label="Obstacle center region")
    ax.set(xlim=(-1,31),ylim=(-1,21),aspect="equal",xlabel="x (m)",
           ylabel="y (m)",title=f"Dataset warehouse: {layout}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "dataset_layout.png",dpi=180)
    plt.close(fig)


def main():
    "Generate the channel dataset."
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("results_sionna/dataset"))
    parser.add_argument("--frequencies",type=float,nargs="+",default=[1,3.5,12,28,39],
                        help="Carrier frequencies in GHz")
    parser.add_argument("--train-routes",type=int,default=6)
    parser.add_argument("--val-routes",type=int,default=2)
    parser.add_argument("--test-routes",type=int,default=4)
    parser.add_argument("--dt",type=float,default=.02)
    parser.add_argument("--fixed-duration",type=float,default=2.0)
    parser.add_argument("--samples",type=int,default=10000)
    parser.add_argument("--points",type=int,default=64)
    parser.add_argument("--layout",choices=["asymmetric","symmetric"],default="asymmetric")
    parser.add_argument("--max-frames",type=int,default=None,
                        help="Truncate each route for a short execution check only")
    args = parser.parse_args()
    counts = dict(train=args.train_routes,validation=args.val_routes,test=args.test_routes)
    if min(counts.values()) < 1 or args.dt <= 0 or args.fixed_duration <= 0:
        parser.error("Route counts, dt, and fixed duration must be positive")
    if args.samples < 1 or args.points < 2 or any(f<1 or f>100 for f in args.frequencies):
        parser.error("Use positive samples, >=2 frequency points, and carriers 1..100 GHz")
    if len(set(args.frequencies)) != len(args.frequencies):
        parser.error("Frequencies must be unique")
    if args.max_frames is not None and args.max_frames < 2:
        parser.error("max-frames must be >=2")
    args.out.mkdir(parents=True,exist_ok=True)
    sources = [Path(__file__), Path(base.__file__),
               Path(__file__).with_name("check_warehouse_physics.py")]
    "Even comment edits change this hash. Use unchanged source for an old generation resume, or generate a new dataset folder."
    source_hash = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    config = dict(format_version=1, frequencies_ghz=args.frequencies,counts=counts,
        dt_s=args.dt,fixed_duration_s=args.fixed_duration,samples=args.samples,
        frequency_points=args.points,layout=args.layout,max_frames=args.max_frames,
        state_columns=STATE_COLUMNS,split_seeds=SPLIT_SEEDS,source_hash=source_hash,
        synthetic_array=False,diffraction=True,refraction=False,max_depth=2,
        tx_power_dbm=base.TX_POWER_DBM,bandwidth_hz=base.BANDWIDTH_HZ,
        noise_figure_db=base.NOISE_FIGURE_DB,noise_dbm=float(base.NOISE_DBM),
        receive_speeds_mps=base.SPEEDS,beam_angles_deg=base.BEAM_ANGLES.tolist(),
        versions={p:version(p) for p in ["sionna-rt","mitsuba","drjit"]},
        notes=["Generic uncalibrated warehouse, opaque metal box obstacles, no roof",
          "Explicit antenna tracing; specular reflection and UTD diffraction",
          "64 frequency samples by default, not a full NR waveform",
          "No transmitter interference, packet stack, or Doppler waveform impairment",
          "Full beam gains are ground truth; online policies must count all requested probes",
          "Static/moving obstacle conditions and bands are paired by route seed",
          "Different splits use disjoint seeds; scenario variants are not independent routes",
          "Five bands compare fixed antenna count and wavelength spacing, not fixed aperture",
          "Small default route counts support an initial class-project study, not deployment claims"])
    config_path = args.out / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise SystemExit("Settings/source differ from cached data. Use a new --out directory.")
    else:
        config_path.write_text(json.dumps(config,indent=2))
    plot_layout(args.out,args.layout)
    scene,rx,blocker = dataset_scene(args.out / "meshes",args.layout)
    solver,weights = PathSolver(),base.codebook()
    total_files = len(args.frequencies)*6*sum(counts.values())
    print(f"Plan: {total_files} trajectory files; explicit array + diffraction.",flush=True)
    print("Existing complete files and checkpoints will be resumed.",flush=True)
    manifest,done = [],0
    run_start = time.perf_counter()
    run_solves,run_solver_seconds = 0,0.0
    for split,n_routes in counts.items():
        for route_id in range(n_routes):
            route_seed = SPLIT_SEEDS[split] + route_id
            for receiver,speed in base.SPEEDS.items():
                times,moving_state = make_route(receiver,route_seed,args.dt,args.fixed_duration)
                if args.max_frames is not None:
                    times,moving_state = times[:args.max_frames],moving_state[:args.max_frames]
                for obstacle in ["stationary","moving"]:
                    states = moving_state.copy()
                    if obstacle == "stationary":
                        states[:,5] = states[0,5]
                        states[:,6:8] = 0
                    for frequency in args.frequencies:
                        label = f"{frequency:g}GHz_{receiver}_{obstacle}_r{route_id:03d}"
                        directory = args.out / split
                        directory.mkdir(exist_ok=True)
                        path = directory / f"{label}.npz"
                        partial = path.with_name(path.stem + ".partial.npz")
                        entry = dict(split=split,route_id=route_id,route_seed=route_seed,
                            receiver=receiver,speed_mps=speed,obstacle=obstacle,
                            frequency_ghz=frequency,frames=len(times),
                            path=str(path.relative_to(args.out)))
                        manifest.append(entry)
                        if path.exists():
                            done += 1
                            print(f"[{done}/{total_files}] cached {split}/{label}",flush=True)
                            continue
                        scene.frequency = frequency*1e9
                        gains = np.zeros((len(times),24),dtype=np.float32)
                        runtime = np.zeros(len(times),dtype=np.float32)
                        start_index = 0
                        if partial.exists():
                            with np.load(partial,allow_pickle=False) as old:
                                start_index = int(old["completed"])
                                gains[:start_index] = old["gain_db"][:start_index]
                                runtime[:start_index] = old["runtime_s"][:start_index]
                        began = time.perf_counter()
                        print(f"[{done+1}/{total_files}] {split}/{label}: "
                              f"{start_index}/{len(times)} frames",flush=True)
                        for i in range(start_index,len(times)):
                            if i>0 and np.array_equal(states[i,[0,1,4,5]],states[i-1,[0,1,4,5]]):
                                "Static channel needs only one solve."
                                gains[i] = gains[i-1]
                            else:
                                rx.position = [float(states[i,0]),float(states[i,1]),base.RX_Z]
                                blocker.position = [float(states[i,4]),float(states[i,5]),1.5]
                                power,elapsed = beam_power(scene,solver,weights,args.samples,
                                    False,True,points=args.points,seed=42)
                                gains[i] = 10*np.log10(np.maximum(power,1e-30))
                                runtime[i] = elapsed
                                run_solves += 1
                                run_solver_seconds += elapsed
                            if (i+1)%32 == 0:
                                atomic_npz(partial,completed=i+1,gain_db=gains,runtime_s=runtime)
                                print(f"  checkpoint {i+1}/{len(times)}",flush=True)
                        atomic_npz(path,time_s=times,state=states.astype(np.float32),
                            gain_db=gains,runtime_s=runtime,metadata_json=json.dumps(entry))
                        if partial.exists():
                            partial.unlink()
                        done += 1
                        print(f"  saved in {time.perf_counter()-began:.1f}s; "
                              f"best gain range {gains.max(axis=1).min():.1f}.."
                              f"{gains.max(axis=1).max():.1f} dB",flush=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest,indent=2))
    print(f"\nCOMPLETE: {done} trajectory files in {args.out.resolve()}")
    print(f"This invocation: {run_solves} new solves in {time.perf_counter()-run_start:.1f}s")
    if run_solves:
        print(f"Mean solver time: {run_solver_seconds/run_solves:.3f}s")
    if args.max_frames is not None:
        print("TRUNCATED CHECK DATA: not a complete route-performance experiment.")


if __name__ == "__main__":
    main()
