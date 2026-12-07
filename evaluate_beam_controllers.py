"""
Train and compare the controllers using saved Sionna channels
The predictor sees delayed environmental observations, requested radio measurements remain current
"""
import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import t as student_t
from sklearn.ensemble import ExtraTreesRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

"Environmental observation ages for this experiment. The original pilot uses a different delay sweep."
DELAYS = np.array([0, .02, .04, .08, .16])
"State columns containing positions; VEL identifies the matching velocity columns."
POS = [0,1,4,5]
VEL = [2,3,6,7]
LABELS = {"reactive": "Reactive neighbor/cyclic", "geometry": "Geometry CV",
          "ai_zero": "AI assumes fresh observations", "ai_delay": "Delay-aware AI",
          "adaptive": "Age-aware AI + fallback", "full": "Full sweep",
          "oracle": "Ideal per-sample oracle"}
COLORS = dict(reactive="#777777",geometry="#2a9d8f",ai_zero="#e9a23b",
              ai_delay="#2775b6",adaptive="#8a46a7",full="#ba4a4a",oracle="black")


def load_dataset(root):
    "Check the saved channel shapes, timestamps, and route splits before training."
    config = json.loads((root / "config.json").read_text())
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit("Dataset generation has not finished: manifest.json is missing.")
    manifest = json.loads(manifest_path.read_text())
    expected = len(config["frequencies_ghz"])*6*sum(config["counts"].values())
    if len(manifest) != expected:
        raise ValueError(f"Expected {expected} complete files; manifest has {len(manifest)}")
    episodes,seed_sets = [],defaultdict(set)
    for item in manifest:
        path = root / item["path"]
        with np.load(path,allow_pickle=False) as data:
            times,state,gain = data["time_s"],data["state"],data["gain_db"]
        if gain.shape != (len(times),24) or state.shape != (len(times),8):
            raise ValueError(f"Invalid array shapes: {path}")
        if len(times)<2 or not np.all(np.isfinite(gain)) or not np.all(np.isfinite(state)):
            raise ValueError(f"Invalid channel/state data: {path}")
        if not np.allclose(np.diff(times),config["dt_s"],atol=1e-6):
            raise ValueError(f"Nonuniform sampling: {path}")
        seed_sets[item["split"]].add(item["route_seed"])
        episodes.append(dict(meta=item,time=times,state=state,gain=gain))
    for a,b in [("train","validation"),("train","test"),("validation","test")]:
        if seed_sets[a] & seed_sets[b]:
            raise ValueError(f"Route leakage between {a} and {b}")
    return config,episodes


def noisy_states(episode,position_sd,velocity_sd):
    "Add repeatable tracking error to mimic imperfect sensors."
    meta=episode["meta"]
    receiver_code={"fixed":0,"pedestrian":1,"vehicle_stress":2}[meta["receiver"]]

    "Paired bands and obstacle conditions receive the same sensor-noise realization."
    rng=np.random.default_rng(meta["route_seed"]*10+receiver_code)
    observed=episode["state"].astype(float).copy()
    observed[:,POS]+=rng.normal(0,position_sd,(len(observed),4))
    observed[:,VEL]+=rng.normal(0,velocity_sd,(len(observed),4))
    return observed


def features(states,horizon):
    "Add the requested prediction horizon to the eight observed state values."
    return np.column_stack([states,np.broadcast_to(horizon,len(states))])


def horizon_steps(dt,hold_steps):
    "Express every observation age and end-of-hold forecast horizon as whole channel samples."
    ages=np.rint(DELAYS/dt).astype(int)
    if not np.allclose(ages*dt,DELAYS,atol=1e-7):
        raise ValueError("Dataset dt must represent delays 0,20,40,80,160 ms exactly")
    return ages,sorted(set([0,*ages.tolist(),*(ages+hold_steps-1).tolist()]))


def fit_predictor(episodes,dt,horizons,position_sd,velocity_sd):
    "Train on noisy earlier observations and later simulated beam gains."
    xs,ys=[],[]
    for episode in episodes:
        observed=noisy_states(episode,position_sd,velocity_sd)
        for h in horizons:
            idx=np.arange(0,len(observed)-h,2)
            if not len(idx):
                continue
            xs.append(features(observed[idx],h*dt))
            ys.append(np.clip(episode["gain"][idx+h],-160,0))
    x,y=np.vstack(xs),np.vstack(ys)
    "Average predictions from randomized trees."
    model=ExtraTreesRegressor(n_estimators=60,max_depth=16,min_samples_leaf=4,
                             max_features=1.0,n_jobs=1,random_state=42)
    model.fit(x,y)
    return model,len(x)


def decision_indices(n,age_steps,hold):

    "Use the same scored time window for every observation age and leave room for a complete beam hold."
    return np.arange(int(max(age_steps)),n-hold+1,hold)


def calibrate(model,episodes,dt,ages,hold,pos_sd,vel_sd):
    "Use validation routes to set an overprediction margin and recommendation expiration."
    optimism=[]
    coverages=[]
    for age in ages:
        hits=[]
        for ep in episodes:
            idx=decision_indices(len(ep["time"]),ages,hold)
            observed=noisy_states(ep,pos_sd,vel_sd)
            pred=model.predict(features(observed[idx-age],(age+hold-1)*dt))
            actual=ep["gain"][idx+hold-1]
            best=pred.argmax(axis=1)
            optimism.extend((pred[np.arange(len(idx)),best]-actual[np.arange(len(idx)),best]).tolist())
            top=np.argsort(-pred,axis=1,kind="stable")[:,:3]
            hits.extend((np.take_along_axis(actual,top,axis=1).max(axis=1)
                         >= actual.max(axis=1)-3).tolist())
        coverages.append(float(np.mean(hits)))

    "Empirical validation heuristics."
    margin=max(0.0,float(np.quantile(optimism,.9)))
    expiry=0.0
    for age,coverage in zip(ages,coverages):
        if coverage < .9:
            break
        expiry=float(age*dt)
    return dict(optimism_margin_db=margin,expiry_s=expiry,
                validation_top3_within3db_by_age=coverages,
                note="Empirical heuristics on validation routes; no formal guarantee")


def intersects_box(a,b,box):
    "Check whether a straight path segment crosses an axis-aligned obstacle."
    lo,hi=0.0,1.0
    delta=b-a
    for axis,(mn,mx) in enumerate(box):
        if abs(delta[axis])<1e-12:
            if a[axis]<mn or a[axis]>mx:
                return False
        else:
            u,v=(mn-a[axis])/delta[axis],(mx-a[axis])/delta[axis]
            lo,hi=max(lo,min(u,v)),min(hi,max(u,v))
            if lo>hi:
                return False
    return True


def geometry_predictions(observed,horizon,frequency,angles,config):
    "Forecast motion with constant velocity and estimate direct and two wall-reflected paths."
    """
    Simple 2D direct/two-wall image model with opaque rectangle blockage.
    
    This intentionally inexpensive baseline does not reproduce the RT model.
    It omits floor paths, diffraction, coherent fading, and finite-array effects.
    """
    state=observed.copy()
    state[:,[0,1,4,5]]+=horizon*state[:,[2,3,6,7]]
    tx=np.array([2.,10.])
    racks=([(7,14,1.5,4.5),(13.5,20.5,15.5,18.5)] if config["layout"]=="asymmetric"
           else [(9,16,1,4),(9,16,16,19)])
    predicted=np.empty((len(state),24))
    wavelength=299792458/(frequency*1e9)
    for i,s in enumerate(state):
        rx=s[:2]
        boxes=[((x0,x1),(y0,y1)) for x0,x1,y0,y1 in racks]
        boxes.append(((s[4]-.7,s[4]+.7),(s[5]-1.1,s[5]+1.1)))
        paths=[(rx,[tx,rx],1.0)]
        for wall in [0.,20.]:
            virtual=np.array([rx[0],2*wall-rx[1]])
            alpha=(wall-tx[1])/(virtual[1]-tx[1])
            bounce=tx+alpha*(virtual-tx)
            paths.append((virtual,[tx,bounce,rx],.5))
        power=np.zeros(24)
        for virtual,segments,reflectivity in paths:
            if any(intersects_box(a,b,box) for a,b in zip(segments[:-1],segments[1:]) for box in boxes):
                continue
            vector=virtual-tx
            phi=np.arctan2(vector[1],vector[0])
            psi=np.pi*(np.sin(np.deg2rad(angles))-np.sin(phi))
            array_gain=16*(np.sinc(16*psi/(2*np.pi))/np.sinc(psi/(2*np.pi)))**2
            power+=reflectivity*(wavelength/(4*np.pi*np.linalg.norm(vector)))**2*array_gain
        predicted[i]=10*np.log10(np.maximum(power,1e-30))
    return predicted


class Probes:
    "A controller only receives values it requests. Requests are counted."
    def __init__(self,snr,noise):
        "Keep the true SNR private to the measurement interface and start with no requested beams."
        self._snr=snr
        self._noise=noise
        self.values={}

    def read(self,beam):
        "Return one noisy beam measurement. Reading it again in the same decision reuses that measurement."
        beam=int(beam)
        if beam not in self.values:
            self.values[beam]=float(self._snr[beam]+self._noise[beam])
        return self.values[beam]


def distinct(items):
    "Remove duplicate beam indices while keeping the candidate order."
    return list(dict.fromkeys(int(x) for x in items))


def choose(method,budget,prediction,active,recover,cursor,angles,probe,
           threshold,age,calibration):
    "Spend the permitted probes and select a measured beam. Control policies are implemented here."
    cyclic=[(cursor+i)%24 for i in range(24)]
    local=np.argsort(np.abs(angles-angles[active]),kind="stable").tolist()
    expired=method=="adaptive" and age>calibration["expiry_s"]+1e-9
    reactive=method=="reactive" or expired
    if method=="full":
        order=list(range(24))
        count=24
    elif reactive:
        count=3 if method=="adaptive" else budget
        order=(cyclic if recover and count==1 else distinct([active,*(cyclic if recover else local)]))
    else:
        ranking=np.argsort(-prediction,kind="stable").tolist()
        count=budget
        if method=="adaptive":
            safe=prediction[ranking[0]]-calibration["optimism_margin_db"] >= threshold+3
            count=1 if safe else 3
        order=distinct(([active] if count>=2 else [])+ranking)
    if recover and count>=2 and method!="full":

        "Reserve one probe for exploration during recovery for every limited method."
        order=distinct(order[:count-1]+[b for b in cyclic if b not in order[:count-1]]+order)
    for beam in order[:count]:
        probe.read(beam)
    if method=="adaptive" and max(probe.values.values())<threshold+3:
        remaining=distinct(cyclic+order) if expired else distinct(order+cyclic)
        for beam in remaining:
            if len(probe.values)>=5:
                break
            probe.read(beam)
    beams=np.array(list(probe.values),dtype=int)
    measured=np.array(list(probe.values.values()))
    if reactive or method=="full":
        winner=int(beams[np.argmax(measured)])
    else:

        """
        Prefer a beam viable now and predicted to remain good through the hold.
        First require a measured safety margin, then prefer a beam that is also predicted to remain useful.
        """
        eligible=measured>=threshold+3
        if np.any(eligible):
            utility=np.minimum(measured,prediction[beams])
            utility[~eligible]=-np.inf
            winner=int(beams[np.argmax(utility)])
        else:
            winner=int(beams[np.argmax(measured)])
    return winner,probe.values[winner]<threshold+3,(cursor+max(1,len(probe.values)-1))%24


def outage_runs(mask):
    "Count the lengths of consecutive below-threshold intervals."
    edges=np.diff(np.r_[False,mask,False].astype(int))
    return np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)


def evaluate_episode(ep,model,calibration,config,args,age_steps,hold,age,method,budget):
    "Run one controller on one held-out route at one observation age, including the initial sweep and failures between checks."
    dt=config["dt_s"]
    idx=decision_indices(len(ep["time"]),age_steps,hold)
    if len(idx)<2:
        raise ValueError("Route too short for delay/hold settings; use complete generated routes")
    "Convert the saved channel gain to received SNR using the transmit power and noise declared in the dataset."
    snr=ep["gain"]+config["tx_power_dbm"]-config["noise_dbm"]
    angles=np.array(config["beam_angles_deg"])
    observed=noisy_states(ep,args.position_noise,args.velocity_noise)
    horizon=(age+hold-1)*dt
    if method in ["ai_zero","ai_delay","adaptive"]:
        horizon_used=(hold-1)*dt if method=="ai_zero" else horizon
        prediction=model.predict(features(observed[idx-age],horizon_used))
        prediction+=config["tx_power_dbm"]-config["noise_dbm"]
    elif method=="geometry":
        prediction=geometry_predictions(observed[idx-age],horizon,ep["meta"]["frequency_ghz"],angles,config)
        prediction+=config["tx_power_dbm"]-config["noise_dbm"]
    else:
        prediction=np.zeros((len(idx),24))
    rng=np.random.default_rng(ep["meta"]["route_seed"]+730000)
    noise=rng.normal(0,args.measurement_noise,snr.shape)

    "All deployable methods start with the same charged, full-codebook acquisition."
    active=int(np.argmax(snr[idx[0]]+noise[idx[0]]))
    recover=bool(snr[idx[0],active]+noise[idx[0],active]<args.outage_threshold+3)
    cursor=0
    used=[]
    selections=[]
    for decision,j in enumerate(idx):
        if method=="oracle":
            selections.extend(snr[j:j+hold].argmax(axis=1).tolist())
            used.append(0)
            continue
        if decision==0:
            used.append(24)
        else:
            probe=Probes(snr[j],noise[j])
            active,recover,cursor=choose(method,budget,prediction[decision],active,
                recover,cursor,angles,probe,args.outage_threshold,age*dt,calibration)
            used.append(len(probe.values))
        selections.extend([active]*hold)
    "Score every sampled instant within the holds, including the samples between beam decisions."
    frames=np.concatenate([np.arange(j,j+hold) for j in idx])
    selected=snr[frames,np.array(selections)]
    oracle=snr[frames].max(axis=1)
    outage=selected<args.outage_threshold
    runs=outage_runs(outage)
    values=dict(ep["meta"])
    values.update(method=method,budget=budget,delay_ms=float(age*dt*1000),
        evaluated_frames=len(frames),evaluated_duration_s=len(frames)*dt,
        decisions=len(idx),total_probes=int(sum(used)),startup_probes=0 if method=="oracle" else 24,
        steady_probes_per_decision=float(np.mean(used[1:])),
        outage_percent=float(100*np.mean(outage)),
        avoidable_outage_percent=float(100*np.mean(outage & (oracle>=args.outage_threshold))),
        outage_events=int(len(runs)),max_outage_ms=float(max(runs,default=0)*dt*1000),
        mean_snr_db=float(np.mean(selected)),mean_beam_loss_db=float(np.mean(oracle-selected)),
        spectral_efficiency_proxy=float(np.mean(np.log2(1+10**(np.clip(selected,-100,100)/10)))),
        probe_reduction_vs_full_percent=float(100*(1-sum(used)/(24*len(idx)))) if method!="oracle" else float("nan"))
    return values,dict(time=ep["time"][frames],snr=selected,oracle=oracle,
                       frequency_ghz=ep["meta"]["frequency_ghz"])


def write_csv(path,rows):
    "Write the records with a header taken from their dictionary keys."
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    "Average within each scenario and use route means for uncertainty."
    keys=["frequency_ghz","receiver","obstacle","delay_ms","method","budget"]
    metrics=["outage_percent","avoidable_outage_percent","max_outage_ms",
             "mean_snr_db","mean_beam_loss_db","steady_probes_per_decision",
             "total_probes","probe_reduction_vs_full_percent","spectral_efficiency_proxy"]
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result=[]
    for group,items in groups.items():
        row=dict(zip(keys,group))
        row["n_test_routes"]=len(items)
        for metric in metrics:
            vals=np.array([v[metric] for v in items],dtype=float)
            row[metric]=float(np.mean(vals))
            if metric in ["outage_percent","mean_beam_loss_db"]:
                half=float(student_t.ppf(.975,len(vals)-1)*vals.std(ddof=1)/np.sqrt(len(vals))) if len(vals)>1 else float("nan")
                row[metric+"_ci_halfwidth"]=half
        result.append(row)
    return result


def make_plots(summary,traces,out):
    "Plot the actual controller results. K equals three in the delay plots; the adaptive controller can use up to five."
    receivers=["fixed","pedestrian","vehicle_stress"]
    for frequency in sorted(set(r["frequency_ghz"] for r in summary)):
        relevant=[r for r in summary if r["frequency_ghz"]==frequency]
        fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
        for row,obstacle in enumerate(["stationary","moving"]):
            for col,receiver in enumerate(receivers):
                ax=axes[row,col]
                for method in LABELS:
                    budget=24 if method=="full" else 0 if method=="oracle" else 5 if method=="adaptive" else 3
                    subset=sorted([r for r in relevant if r["receiver"]==receiver and r["obstacle"]==obstacle and r["method"]==method and r["budget"]==budget],key=lambda r:r["delay_ms"])
                    if subset:
                        ax.plot([r["delay_ms"] for r in subset],[r["outage_percent"] for r in subset],"o-",color=COLORS[method],label=LABELS[method],markersize=3)
                ax.set_title(f"{receiver}; {obstacle} obstacle",fontsize=9)
                ax.grid(alpha=.25)
                if col==0:
                    ax.set_ylabel("Outage time (%)")
                if row==1:
                    ax.set_xlabel("Observation age (ms)")
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="lower center",ncol=3,fontsize=8)
        fig.suptitle(f"{frequency:g} GHz: outage versus observation age (fixed methods K=3)")
        fig.tight_layout(rect=[0,.1,1,.95])
        fig.savefig(out/f"{frequency:g}GHz_outage_vs_delay.png",dpi=180)
        plt.close(fig)
        fig,axes=plt.subplots(2,3,figsize=(12,7))
        for row,obstacle in enumerate(["stationary","moving"]):
            for col,receiver in enumerate(receivers):
                ax=axes[row,col]
                matching=[r for r in relevant if r["receiver"]==receiver and r["obstacle"]==obstacle and np.isclose(r["delay_ms"],80)]
                for method in ["reactive","geometry","ai_zero","ai_delay","adaptive"]:
                    subset=sorted([r for r in matching if r["method"]==method],key=lambda r:r["steady_probes_per_decision"])
                    ax.plot([r["steady_probes_per_decision"] for r in subset],[r["outage_percent"] for r in subset],"o-",color=COLORS[method],label=LABELS[method])
                oracle=[r for r in matching if r["method"]=="oracle"]
                if oracle:
                    ax.axhline(oracle[0]["outage_percent"],color="black",ls="--",lw=1)
                ax.set(title=f"{receiver}; {obstacle}",xlabel="Mean probes per decision (after acquisition)",ylabel="Outage time (%)")
                ax.grid(alpha=.25)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="lower center",ncol=3,fontsize=8)
        fig.suptitle(f"{frequency:g} GHz: resource–reliability tradeoff at 80 ms observation age")
        fig.tight_layout(rect=[0,.1,1,.95])
        fig.savefig(out/f"{frequency:g}GHz_resource_tradeoff.png",dpi=180)
        plt.close(fig)
    if traces:
        fig,ax=plt.subplots(figsize=(10,4))
        for method,trace in traces.items():
            ax.plot(trace["time"],trace["snr"],label=LABELS[method],color=COLORS[method],lw=1)
        frequency=next(iter(traces.values()))["frequency_ghz"]
        ax.set(xlabel="Simulation time (s)",ylabel="Selected-beam SNR (dB)",title=f"{frequency:g} GHz: held-out pedestrian route, moving obstacle, 80 ms age")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out/"example_test_trajectory.png",dpi=180)
        plt.close(fig)


def main():
    "Train one predictor per band, calibrate it on validation routes, then evaluate every method on the test routes."
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("results_sionna/dataset_12ghz"))
    parser.add_argument("--out",type=Path,default=Path("results_sionna/evaluation_12ghz"))
    parser.add_argument("--position-noise",type=float,default=.1,help="Position observation standard deviation, meters")
    parser.add_argument("--velocity-noise",type=float,default=.1,help="Velocity observation standard deviation, m/s")
    parser.add_argument("--measurement-noise",type=float,default=.8,help="Beam SNR measurement standard deviation, dB")
    parser.add_argument("--outage-threshold",type=float,default=10.,help="SNR service threshold; not a measured BLER threshold")
    parser.add_argument("--check-ms",type=float,default=40.,help="Beam check/hold interval")
    args=parser.parse_args()
    if min(args.position_noise,args.velocity_noise,args.measurement_noise)<0:
        parser.error("Noise standard deviations cannot be negative")
    config,episodes=load_dataset(args.data)
    dt=config["dt_s"]
    hold=int(round(args.check_ms/1000/dt))
    if hold<1 or not np.isclose(hold*dt,args.check_ms/1000):
        parser.error("check-ms must be an integer multiple of dataset sampling interval")
    ages,horizons=horizon_steps(dt,hold)
    args.out.mkdir(parents=True,exist_ok=True)
    settings=dict(position_noise=args.position_noise,velocity_noise=args.velocity_noise,
        measurement_noise=args.measurement_noise,outage_threshold=args.outage_threshold,
        check_ms=args.check_ms,delays_s=DELAYS.tolist(),trees=60,max_depth=16,
        min_samples_leaf=4,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        dataset_config=config,notes=["SNR-threshold outage proxy; no packet/BLER simulation",
          "Full beam gains are hidden from policy except charged probes",
          "Common initial full sweep costs 24 probes for every deployable policy",
          "Radio probes are current; environmental state is noisy and delayed",
          "Probes modeled within decision epoch; no pilot airtime or feedback latency simulation",
          "Model forecasts end of hold; predictor utility uses current measured and forecast SNR",
          "Adaptive policy uses validation heuristics, not a formal reliability guarantee",
          "Per-sample oracle is an ideal bound, not a zero-cost deployable controller",
          "Resource count does not establish congested-network throughput or energy savings",
          "Confidence intervals are across route seeds within each condition; small test set"])
    settings_path=args.out/"evaluation_config.json"
    if settings_path.exists() and json.loads(settings_path.read_text())!=settings:
        raise SystemExit("Evaluation settings changed. Choose a new --out directory.")
    settings_path.write_text(json.dumps(settings,indent=2))
    all_rows,traces=[],{}
    for frequency in config["frequencies_ghz"]:
        training=[e for e in episodes if e["meta"]["split"]=="train" and e["meta"]["frequency_ghz"]==frequency]
        validation=[e for e in episodes if e["meta"]["split"]=="validation" and e["meta"]["frequency_ghz"]==frequency]
        testing=[e for e in episodes if e["meta"]["split"]=="test" and e["meta"]["frequency_ghz"]==frequency]
        if any(len(decision_indices(len(e["time"]),ages,hold))<2 for e in episodes):
            raise SystemExit("Data are too short for these delays. Use full, untruncated trajectories.")
        model_path=args.out/f"predictor_{frequency:g}GHz.joblib"
        print(f"Training {frequency:g} GHz predictor on {len(training)} training trajectories...",flush=True)
        start=time.perf_counter()
        model,n_examples=fit_predictor(training,dt,horizons,args.position_noise,args.velocity_noise)
        joblib.dump(model,model_path,compress=3)
        calibration=calibrate(model,validation,dt,ages,hold,args.position_noise,args.velocity_noise)
        calibration.update(training_examples=n_examples,fit_seconds=time.perf_counter()-start)
        (args.out/f"calibration_{frequency:g}GHz.json").write_text(json.dumps(calibration,indent=2))
        print(f"  {n_examples} examples; validation margin {calibration['optimism_margin_db']:.2f} dB; "
              f"expiry {calibration['expiry_s']*1000:.0f} ms",flush=True)
        for number,ep in enumerate(testing):
            print(f"Evaluating {number+1}/{len(testing)}: {ep['meta']['receiver']}, {ep['meta']['obstacle']}, route {ep['meta']['route_id']}",flush=True)
            for age in ages:
                "Four fixed-budget policies at three budgets, plus adaptive, full sweep, and oracle, give fifteen configurations."
                methods=[(m,k) for m in ["reactive","geometry","ai_zero","ai_delay"] for k in [1,3,5]]
                methods += [("adaptive",5),("full",24),("oracle",0)]
                for method,budget in methods:
                    row,trace=evaluate_episode(ep,model,calibration,config,args,ages,hold,int(age),method,budget)
                    all_rows.append(row)
                    if (ep["meta"]["receiver"]=="pedestrian" and ep["meta"]["obstacle"]=="moving"
                        and ep["meta"]["route_id"]==0 and np.isclose(age*dt,.08)
                        and ((method in ["reactive","geometry","ai_delay"] and budget==3) or method=="oracle")):
                        traces[method]=trace
    write_csv(args.out/"per_trajectory.csv",all_rows)
    summary=summarize(all_rows)
    write_csv(args.out/"summary.csv",summary)
    make_plots(summary,traces,args.out)
    print(f"\nCOMPLETE: saved {len(all_rows)} trajectory/controller comparisons to {args.out.resolve()}")
    print("Inspect outage, beam loss, and probe counts together; AI improvement is not assumed.")


if __name__=="__main__":
    main()
