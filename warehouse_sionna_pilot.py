"""
Base warehouse, antenna codebook, and early smoke checks.
The final dataset imports this file but changes the rack positions and power calculation.
"""
import argparse
import csv
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import mitsuba as mi

mi.set_variant("llvm_ad_mono_polarized")
from sionna.rt import (  # noqa: E402
    load_scene, PlanarArray, Transmitter, Receiver, PathSolver,
    SceneObject, ITURadioMaterial,
)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FREQUENCIES = [1e9, 3.5e9, 12e9, 28e9, 39e9]
SPEEDS = {"fixed": 0.0, "pedestrian": 3 * 0.44704,
          "vehicle_stress": 60 * 0.44704}
"Choose among these 24 directions instead of calculating new antenna weights online."
BEAM_ANGLES = np.linspace(-70.0, 70.0, 24)
TX_POSITION = np.array([2.0, 10.0, 3.0])
RX_X, RX_Z = 22.0, 1.5
"These are the symmetric base footprints: x, y, width, depth. The final generator overrides their positions."
RACKS = [(9, 1, 7, 3), (9, 16, 7, 3)]
"Total power, shared across the transmit array."
TX_POWER_DBM = 10.0
BANDWIDTH_HZ = 100e6
NOISE_FIGURE_DB = 7.0
"Convert thermal noise density to total noise over 100 MHz, then include the receiver noise figure."
NOISE_DBM = -174 + 10 * np.log10(BANDWIDTH_HZ) + NOISE_FIGURE_DB


def write_ply(path, vertices, faces):
    "Write small triangle mesh to create obstacles/terrain"
    with path.open("w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\nend_header\n")
        for v in vertices:
            f.write(" ".join(map(str, v)) + "\n")
        for face in faces:
            f.write("3 " + " ".join(map(str, face)) + "\n")


def box_mesh(path, x0, x1, y0, y1, z0, z1):
    "Build a closed box from eight corners and twelve triangles."
    vertices = [(x0,y0,z0), (x1,y0,z0), (x1,y1,z0), (x0,y1,z0),
                (x0,y0,z1), (x1,y0,z1), (x1,y1,z1), (x0,y1,z1)]
    faces = [(0,2,1),(0,3,2), (4,5,6),(4,6,7),
             (0,1,5),(0,5,4), (1,2,6),(1,6,5),
             (2,3,7),(2,7,6), (3,0,4),(3,4,7)]
    write_ply(path, vertices, faces)


def build_scene(mesh_dir):
    "Build the base warehouse. These racks start symmetric; dataset_scene moves them for the final experiment."
    mesh_dir.mkdir(parents=True, exist_ok=True)
    scene = load_scene()
    scene.frequency = 1e9
    concrete = ITURadioMaterial(name="wall_concrete", itu_type="concrete",
                                thickness=0.15)
    metal = ITURadioMaterial(name="rack_metal", itu_type="metal", thickness=0.01)
    objects = []

    "Floor and four walls of a 30 x 20 x 6 m warehouse. Roof omitted."
    panels = {
        "floor": [(0,0,0),(30,0,0),(30,20,0),(0,20,0)],
        "south": [(0,0,0),(0,0,6),(30,0,6),(30,0,0)],
        "north": [(0,20,0),(30,20,0),(30,20,6),(0,20,6)],
        "west": [(0,0,0),(0,20,0),(0,20,6),(0,0,6)],
        "east": [(30,0,0),(30,0,6),(30,20,6),(30,20,0)],
    }
    for name, vertices in panels.items():
        path = mesh_dir / f"{name}.ply"
        write_ply(path, vertices, [(0,1,2),(0,2,3)])
        objects.append(SceneObject(fname=str(path), name=name,
                                   radio_material=concrete))
    for i, (x,y,w,h) in enumerate(RACKS):
        path = mesh_dir / f"rack_{i}.ply"
        box_mesh(path, x, x+w, y, y+h, 0, 4)
        objects.append(SceneObject(fname=str(path), name=f"rack_{i}",
                                   radio_material=metal))

    "Create a metal box as an obstruction, this could be a forklift or truck in real life."
    path = mesh_dir / "blocker.ply"
    box_mesh(path, -0.7, 0.7, -1.1, 1.1, -1.5, 1.5)
    blocker = SceneObject(fname=str(path), name="blocker", radio_material=metal)
    objects.append(blocker)
    scene.edit(add=objects)
    blocker.position = [12, 6, 1.5]
    scene.tx_array = PlanarArray(num_rows=1, num_cols=16,
        vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1,
        vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="V")
    tx = Transmitter(name="tx", position=TX_POSITION.tolist())
    rx = Receiver(name="rx", position=[RX_X,10,RX_Z])
    scene.add(tx)
    scene.add(rx)
    return scene, rx, blocker


def codebook():

    """
    The array faces the positive x direction, with the antennas spaced half a wavelength apart.
    Create 24 beams by changing the antenna phases, keeping the total transmit power the same.
    """
    y_over_lambda = 0.5 * (np.arange(16) - 7.5)
    return np.exp(-2j * np.pi * np.sin(np.deg2rad(BEAM_ANGLES))[:,None]
                  * y_over_lambda[None,:]) / np.sqrt(16)


def query(scene, solver, weights, samples, reflections=True):
    "Use the earlier path-power approximation for the pilot checks. The final dataset uses beam_power instead."
    start = time.perf_counter()
    paths = solver(scene, max_depth=2, samples_per_src=samples,
        max_num_paths_per_src=10000, synthetic_array=True, los=True,
        specular_reflection=reflections, diffuse_reflection=False,
        refraction=False, seed=42)
    a, _ = paths.cir(out_type="numpy")

    "CIR shape: [rx, rx_ant, tx, tx_ant, path, time]."
    if a.ndim != 6 or a.shape[:4] != (1,1,1,16):
        raise RuntimeError(f"Unexpected CIR shape {a.shape}")
    h = a[0,0,0,:,:,0]


    """
    Sum antenna fields coherently within each path, then sum path powers.
    This is path-averaged beam power, not instantaneous coherent fading.
    """
    power = np.sum(np.abs(weights @ h)**2, axis=1)
    count = int(np.count_nonzero(np.sum(np.abs(h)**2, axis=0) > 0))
    return power, count, time.perf_counter() - start


def antenna_check(scene, rx, blocker, solver, weights, samples):
    "Check the steering sign, expected array gain, and direct-path blockage before trusting the simulation."
    blocker.position = [12, 2, 1.5]
    rx.position = [RX_X, float(10 + 20*np.tan(np.deg2rad(20))), RX_Z]
    power, _, _ = query(scene, solver, weights, samples, reflections=False)
    angle = float(BEAM_ANGLES[np.argmax(power)])
    if abs(angle - 20) > 4:
        raise RuntimeError(f"Codebook direction check failed: expected ~20 deg, got {angle}")

    "At +x broadside, 16 unit-norm transmit weights should give ~16x power."
    rx.position = [RX_X,10,RX_Z]
    a, _, _ = query(scene, solver, np.ones((1,16))/4, samples, reflections=False)
    distance = np.linalg.norm(TX_POSITION - [RX_X,10,RX_Z])
    expected = 16 * (299792458 / 1e9 / (4*np.pi*distance))**2
    if not np.isclose(a[0], expected, rtol=0.03):
        raise RuntimeError(f"Array gain check failed: got {a[0]}, expected {expected}")
    blocker.position = [12,10,1.5]
    blocked, _, _ = query(scene, solver, weights, samples, reflections=False)
    if np.max(blocked) > expected * 1e-8:
        raise RuntimeError("The central blocker did not obstruct the direct path")
    print(f"PASS: steering direction ({angle:.2f} deg), array gain, and LOS blockage.", flush=True)


def row_for(frequency, scenario, condition, t, speed, ry, by, power, count, elapsed):
    "Convert one channel snapshot into the values saved in the pilot CSV."
    best = int(np.argmax(power))
    best_db = float(10*np.log10(max(float(power[best]), 1e-30)))
    return dict(frequency_ghz=frequency/1e9, receiver=scenario,
        obstacle=condition, time_s=float(t), speed_mps=speed,
        rx_x=RX_X, rx_y=float(ry), blocker_x=12, blocker_y=float(by),
        best_beam_index=best, best_beam_angle_deg=float(BEAM_ANGLES[best]),
        best_gain_db=best_db, received_power_dbm=TX_POWER_DBM+best_db,
        snr_db=TX_POWER_DBM+best_db-NOISE_DBM,
        no_path=bool(count == 0), num_paths=count, runtime_s=elapsed)


def layout_plot(out):
    "Draw the original symmetric pilot layout, not the final asymmetric dataset layout."
    fig, ax = plt.subplots(figsize=(8,5))
    ax.add_patch(Rectangle((0,0),30,20,fill=False,color="black"))
    for x,y,w,h in RACKS:
        ax.add_patch(Rectangle((x,y),w,h,color="gray"))
    ax.plot(2,10,"^",label="Base station (z=3 m)")
    ax.plot(RX_X,10,"o",label="Fixed receiver (z=1.5 m)")
    ax.plot([RX_X,RX_X],[4,16],"--",label="Moving receiver route")
    ax.plot([12,12],[6,14],":",label="Moving obstacle route")
    ax.add_patch(Rectangle((11.3,8.9),1.4,2.2,alpha=0.4,color="orange"))
    ax.set(xlim=(-1,31),ylim=(-1,21),xlabel="x (m)",ylabel="y (m)",
           title="Simplified warehouse: top view",aspect="equal")
    ax.legend(fontsize=8,loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "warehouse_layout.png",dpi=180)
    plt.close(fig)


def main():
    "Run the short smoke check or the original mobility pilot. Neither mode trains an AI controller."
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke","pilot"], default="smoke")
    parser.add_argument("--samples",type=int,default=10000)
    parser.add_argument("--dt",type=float,default=0.02)
    parser.add_argument("--steps",type=int,default=None,
                        help="Optional limit per trajectory for runtime checks")
    parser.add_argument("--out",type=Path,default=None)
    args = parser.parse_args()
    if args.samples < 1 or args.dt <= 0 or (args.steps is not None and args.steps < 1):
        parser.error("samples, dt, and steps must be positive")
    out = args.out or Path("results_sionna") / args.mode
    out.mkdir(parents=True,exist_ok=True)
    print(f"Backend: {mi.variant()} | mode: {args.mode}",flush=True)
    scene, rx, blocker = build_scene(out / "meshes")
    solver, weights = PathSolver(), codebook()
    antenna_check(scene,rx,blocker,solver,weights,args.samples)
    layout_plot(out)
    rows, gains = [], []

    "Write each completed row immediately so interrupted runs retain diagnostics."
    with (out / "channels.csv").open("w",newline="") as f:
        writer = None
        if args.mode == "smoke":
            scenarios = [("fixed",0.0,"position_sweep",np.arange(5))]
        else:
            scenarios = []
            for name,speed in SPEEDS.items():
                duration = 8.0 if speed == 0 else 12.0/speed
                times = np.arange(0,duration+1e-10,args.dt)
                if args.steps is not None:
                    times = times[:args.steps]
                for condition in ["stationary","moving"]:
                    scenarios.append((name,speed,condition,times))
        for frequency in FREQUENCIES:
            scene.frequency = frequency
            for name,speed,condition,times in scenarios:
                for step,t in enumerate(times):
                    if args.mode == "smoke":
                        ry, by, saved_t = 10.0, 6.0+2*step, 0.0
                    else:
                        ry = 10.0 if speed == 0 else 4.0 + speed*t

                        "Moving obstacle travels at 1.5 m/s, reversing at y=6,14."
                        by = 10.0 if condition == "stationary" else (
                            6 + (8 - abs(((4 + 1.5*t) % 16) - 8)))
                        saved_t = t
                    rx.position = [RX_X,float(ry),RX_Z]
                    blocker.position = [12,float(by),1.5]
                    power,count,elapsed = query(scene,solver,weights,args.samples)
                    row = row_for(frequency,name,condition,saved_t,speed,
                                  ry,by,power,count,elapsed)
                    if writer is None:
                        writer = csv.DictWriter(f,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    rows.append(row)
                    gains.append(power)
                    if args.mode == "smoke" or step % 50 == 0:
                        print(f"{frequency/1e9:4g} GHz {name:14s} {condition:14s} "
                              f"t={saved_t:5.2f} blocker_y={by:4.1f} "
                              f"beam={row['best_beam_angle_deg']:6.1f} deg "
                              f"gain={row['best_gain_db']:7.2f} dB "
                              f"paths={count:2d} {elapsed:.2f}s",flush=True)
    np.savez_compressed(out / "beam_powers.npz",power=np.asarray(gains),
                        beam_angles_deg=BEAM_ANGLES)
    metadata = dict(mode=args.mode, frequencies_hz=FREQUENCIES,
        speeds_mps=SPEEDS, dt_s=args.dt, samples_per_src=args.samples,
        steps_limit=args.steps, transmit_antennas=16, receive_antennas=1,
        num_beams=24, spacing_wavelengths=0.5, tx_power_dbm=TX_POWER_DBM,
        bandwidth_hz=BANDWIDTH_HZ, noise_figure_db=NOISE_FIGURE_DB,
        versions={p:version(p) for p in ["sionna-rt","mitsuba","drjit"]},
        limitations=["Simplified uncalibrated site model; roof omitted",
            "Synthetic planar-wave array approximation; check finite-aperture effects at 1 GHz",
            "Specular reflections up to depth 2; opaque obstacles",
            "No transmission, diffraction, diffuse scattering or other-cell interference",
            "Path-averaged beam power; no coherent multipath fading or Doppler impairment",
            "16 half-wavelength elements give a different physical aperture per band",
            "One deterministic route per condition; no statistical controller claims"])
    (out / "config.json").write_text(json.dumps(metadata,indent=2))
    if args.mode == "smoke":
        fig, axes = plt.subplots(1,2,figsize=(11,4))
        for frequency in FREQUENCIES:
            subset = [r for r in rows if r["frequency_ghz"] == frequency/1e9]
            y = [r["blocker_y"] for r in subset]
            axes[0].plot(y,[r["best_gain_db"] for r in subset],"o-",
                         label=f"{frequency/1e9:g} GHz")
            axes[1].plot(y,[r["best_beam_angle_deg"] for r in subset],"o-")
        axes[0].set(ylabel="Best codebook beam gain (dB)",title="Available beam power")
        axes[1].set(ylabel="Best transmit beam angle (degrees)",title="Selected beam")
        for ax in axes:
            ax.set_xlabel("Obstacle center y (m)")
            ax.grid(alpha=0.3)
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(out / "blockage_check.png",dpi=180)
        plt.close(fig)
    runtimes = np.array([r["runtime_s"] for r in rows])
    print(f"\nSaved {len(rows)} snapshots to {out.resolve()}",flush=True)
    print(f"Median solver time: {np.median(runtimes):.3f} s/snapshot",flush=True)
    print("This run generates channels only; it does not evaluate an AI controller.")


if __name__ == "__main__":
    main()
