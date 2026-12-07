"""
Propagation checks and the beam_power function used by the final dataset.
This file does not train the model or compare controllers.
"""
import argparse
import csv
import json
import time
from pathlib import Path
from importlib.metadata import version

import numpy as np
import warehouse_sionna_pilot as base
import mitsuba as mi
from sionna.rt import PathSolver
import matplotlib.pyplot as plt


MODES = {
    "synthetic_reflection": (True, False),
    "synthetic_diffraction": (True, True),
    "explicit_reflection": (False, False),
    "explicit_diffraction": (False, True),
}


def beam_power(scene, solver, weights, samples, synthetic, diffraction,
               points=64, seed=42, reflections=True):
    "Trace the paths, combine their complex fields, and average each beam power across the sampled bandwidth."
    start = time.perf_counter()
    paths = solver(scene, max_depth=2, samples_per_src=samples,
        max_num_paths_per_src=10000, synthetic_array=synthetic, los=True,
        specular_reflection=reflections, diffuse_reflection=False,
        refraction=False, diffraction=diffraction, edge_diffraction=False,
        diffraction_lit_region=True, seed=seed)
    offsets = np.linspace(-base.BANDWIDTH_HZ/2, base.BANDWIDTH_HZ/2,
                          points, endpoint=False, dtype=np.float32)
    h = paths.cfr(frequencies=mi.Float(offsets), normalize=False,
                  normalize_delays=False, out_type="numpy")
    h = np.asarray(h)
    if h.ndim != 6 or h.shape[:4] != (1,1,1,16):
        raise RuntimeError(f"Unexpected CFR shape: {h.shape}")
    h = h[0,0,0,:,0,:]
    "Apply all beam weights, square the complex magnitude, and average across frequency."
    power = np.mean(np.abs(weights @ h)**2, axis=1)
    if not np.all(np.isfinite(power)):
        raise RuntimeError("Nonfinite channel power")
    return power, time.perf_counter() - start


def main():
    "Compare array approximations and diffraction using the same power calculation."
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--points", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path,
                        default=Path("results_sionna/physics_check"))
    args = parser.parse_args()
    if args.samples < 1 or args.points < 2:
        parser.error("samples must be positive and points must be >= 2")
    args.out.mkdir(parents=True, exist_ok=True)
    scene, rx, blocker = base.build_scene(args.out / "meshes")
    solver, weights = PathSolver(), base.codebook()
    print(f"Backend: {mi.variant()}", flush=True)
    print("Power metric: coherent channel power averaged across frequency.", flush=True)


    "Verify the explicit array before relying on its beam directions."
    scene.frequency = 1e9
    blocker.position = [12,2,1.5]
    rx.position = [base.RX_X,float(10 + 20*np.tan(np.deg2rad(20))),base.RX_Z]
    power, _ = beam_power(scene, solver, weights, args.samples, False, False,
                          points=args.points, seed=args.seed, reflections=False)
    angle = float(base.BEAM_ANGLES[np.argmax(power)])
    if abs(angle - 20) > 4:
        raise RuntimeError(f"Explicit-array steering check failed: {angle} degrees")
    print(f"PASS: explicit-array beam direction = {angle:.2f} degrees.",flush=True)
    rx.position = [base.RX_X,10,base.RX_Z]

    rows, all_powers = [], []
    with (args.out / "physics_check.csv").open("w",newline="") as f:
        writer = None
        for frequency in base.FREQUENCIES:
            scene.frequency = frequency
            for name,(synthetic,diffraction) in MODES.items():
                for state,by in [("clear",6.0),("blocked",10.0)]:
                    blocker.position = [12,by,1.5]
                    power,elapsed = beam_power(scene,solver,weights,args.samples,
                        synthetic,diffraction,points=args.points,seed=args.seed)
                    best = int(np.argmax(power))
                    db = float(10*np.log10(max(float(power[best]),1e-30)))
                    row = dict(frequency_ghz=frequency/1e9,mode=name,state=state,
                        best_beam=best,best_angle_deg=float(base.BEAM_ANGLES[best]),
                        best_gain_db=db,best_snr_db=base.TX_POWER_DBM+db-base.NOISE_DBM,
                        no_power=bool(np.max(power)==0),runtime_s=elapsed)
                    if writer is None:
                        writer = csv.DictWriter(f,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    rows.append(row)
                    all_powers.append(power)
                    print(f"{frequency/1e9:4g} GHz {name:23s} {state:7s} "
                          f"beam={row['best_angle_deg']:6.1f} deg "
                          f"gain={db:7.2f} dB {elapsed:.2f}s",flush=True)
    np.savez_compressed(args.out / "physics_beam_powers.npz",
        power=np.asarray(all_powers),beam_angles_deg=base.BEAM_ANGLES)
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    for name in MODES:
        subset = [r for r in rows if r["mode"]==name and r["state"]=="blocked"]
        axes[0].plot([r["frequency_ghz"] for r in subset],
                     [r["best_gain_db"] for r in subset],"o-",label=name)
        axes[1].plot([r["frequency_ghz"] for r in subset],
                     [r["best_angle_deg"] for r in subset],"o-",label=name)
    axes[0].set(ylabel="Best beam gain (dB)",title="Blocked link")
    axes[1].set(ylabel="Best beam angle (degrees)",title="Blocked-link beam choice")
    for ax in axes:
        ax.set_xlabel("Carrier frequency (GHz)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out / "physics_comparison.png",dpi=180)
    plt.close(fig)
    info = dict(samples_per_src=args.samples,frequency_points=args.points,
        bandwidth_hz=base.BANDWIDTH_HZ,seed=args.seed,
        versions={p:version(p) for p in ["sionna-rt","mitsuba","drjit"]},
        modes={k:dict(synthetic_array=v[0],diffraction=v[1]) for k,v in MODES.items()},
        notes=["No transmission through metal; no diffuse scattering; roof omitted",
            "CFR is frequency averaged, not the pilot's sum of separate path powers",
            "Modes use the same power estimator so their comparison is consistent",
            "Representative frequency samples; not a full NR waveform or Doppler test",
            "Two obstacle poses; no AI or outage-duration evaluation",
            "Finite ray sampling may miss paths; compare ray counts before final dataset"])
    (args.out / "config.json").write_text(json.dumps(info,indent=2))
    print(f"\nSaved {len(rows)} diagnostic snapshots to {args.out.resolve()}")
    print(f"Median solver time: {np.median([r['runtime_s'] for r in rows]):.3f}s")


if __name__ == "__main__":
    main()
