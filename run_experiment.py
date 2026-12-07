"""
Original presentation pilot using a simplified 2D radio model.
This remains here as earlier work; it is not the final Sionna experiment.
"""
from pathlib import Path
import json, time, platform
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import t as student_t
from sklearn.ensemble import ExtraTreesRegressor
import sklearn, joblib

OUT = Path(__file__).parent / 'results'
OUT.mkdir(exist_ok=True)
DT = 0.02
N_BEAMS = 24
ANGLES = np.linspace(-70, 70, N_BEAMS) * np.pi / 180
BS = np.array([2., 10.])
"Environmental observation ages for this experiment. The original pilot uses a different delay sweep."
DELAYS = np.array([0., .1, .2, .4, .6, .8])
"These are the symmetric base footprints: x, y, width, depth. The final generator overrides their positions."
RACKS = [(9., 1., 7., 3.), (9., 16., 7., 3.)]
METHODS = ['Delayed measurement', 'AI, ignores delay', 'AI, uses delay', 'Twin, constant velocity', 'Oracle (evaluation only)']
COLORS = ['#cf5b42', '#9a77b5', '#008f87', '#e5ac30', '#77848e']

def intersects(a, b, lo, hi):
    "Check whether direct or reflected path segments cross a rack or the moving box."
    "Vectorized segment/axis-aligned rectangle slab test."
    v = b-a
    safe = np.where(np.abs(v) < 1e-10, 1e-10, v)
    u, w = (lo-a)/safe, (hi-a)/safe
    enter, leave = np.maximum(np.minimum(u,w).max(axis=-1),0), np.minimum(np.maximum(u,w).min(axis=-1),1)
    parallel_out = ((np.abs(v)<1e-10) & ((a<lo)|(a>hi))).any(axis=-1)
    return (enter <= leave) & ~parallel_out

def channel(state, twin=False):
    "Estimate SNR with the original 2D geometric model. This is not Sionna and has no carrier-frequency comparison."
    """
    Incoherent LOS + two first-order wall paths, normalized 16-element ULA.
    
    SNR = 28 dB at 10 m on aligned LOS, inverse-square distance,
    7 dB reflection loss, 24 dB forklift blockage, 18 dB per rack.
    Fixed omnidirectional receiver. No phase, diffraction or interference.
    Twin intentionally uses slightly different wall/blockage losses.
    """
    s=np.atleast_2d(state)
    ue=s[:,:2]; block=s[:,4:6]
    total=np.zeros((len(s),N_BEAMS))
    for side in [None, 0., 20.]:
        if side is None:
            start=np.broadcast_to(BS,ue.shape); end=ue
            segments=[(start,end)]
            length=np.linalg.norm(end-start,axis=1)
            angle=np.arctan2((end-start)[:,1],(end-start)[:,0])
            loss=np.zeros(len(s))
        else:
            image=ue.copy(); image[:,1]=2*side-ue[:,1]
            direction=image-BS
            frac=(side-BS[1])/direction[:,1]
            point=BS+frac[:,None]*direction
            segments=[(np.broadcast_to(BS,ue.shape),point),(point,ue)]
            length=np.linalg.norm(direction,axis=1)
            angle=np.arctan2(direction[:,1],direction[:,0])
            loss=np.full(len(s),8. if twin else 7.)
        for a,b in segments:
            loss += intersects(a,b,block-[.7,1.1],block+[.7,1.1])*(22. if twin else 24.)
            for x,y,w,h in RACKS:
                loss += intersects(a,b,np.array([x,y]),np.array([x+w,y+h]))*18.
        psi=np.pi*(np.sin(angle)[:,None]-np.sin(ANGLES)[None,:])

        "numpy.sinc gives a stable normalized array-factor expression."
        "Use the normalized 16-element array factor to estimate the angular response."
        gain=(np.sinc(16*psi/(2*np.pi))/np.sinc(psi/(2*np.pi)))**2
        power=10**((28-20*np.log10(length/10)-loss)/10)
        total += power[:,None]*np.maximum(gain,1e-5)
    return 10*np.log10(np.maximum(total,1e-12))

def trajectory(seed, seconds=30):
    "Create the original robot and forklift motion, noisy state estimates, and full noisy beam snapshots."
    rng=np.random.default_rng(seed)
    n=int(seconds/DT)+1
    t=np.arange(n)*DT

    "A robot travels in a clear aisle. Forklift turns are unannounced."
    phase=rng.uniform(0,2*np.pi,4)
    ue=np.column_stack((23+4*np.sin(.19*t+phase[0]),10+3.8*np.sin(.29*t+phase[1])))
    uv=np.column_stack((.76*np.cos(.19*t+phase[0]),1.102*np.cos(.29*t+phase[1])))
    block=np.zeros((n,2)); bv=np.zeros((n,2))
    block[0]=[rng.uniform(8,18),rng.uniform(5,15)]
    velocity=np.array([rng.uniform(-1,1),rng.choice([-1,1])*rng.uniform(1.5,3.)])
    until=rng.uniform(2,5)
    for i in range(n):
        if i and t[i]>=until:
            angle=rng.uniform(0,2*np.pi); speed=rng.uniform(1.2,3.)
            velocity=speed*np.array([np.cos(angle),np.sin(angle)])
            until=t[i]+rng.uniform(2,5)
        if i:
            p=block[i-1]+velocity*DT
            for d,(low,high) in enumerate([(7,18),(4,16)]):
                if p[d]<low or p[d]>high:
                    velocity[d]*=-1
                    p[d]=np.clip(p[d],low,high)
            block[i]=p
        bv[i]=velocity
    state=np.column_stack((ue,uv,block,bv))
    obs=state.copy()

    "Position and velocity estimates available at the observation timestamp."
    obs[:,[0,1,4,5]]+=rng.normal(0,.05,(n,4))
    obs[:,[2,3,6,7]]+=rng.normal(0,.08,(n,4))
    true=channel(state)
    measured=true+rng.normal(0,.8,true.shape)
    return dict(seed=seed,t=t,state=state,obs=obs,q=true,measured=measured)

def features(obs, measured, delay):
    "Combine eight state values, all 24 earlier beam measurements, and the delay. This differs from the final nine-input predictor."
    delay=np.broadcast_to(np.asarray(delay),(len(obs),))
    return np.column_stack((obs, measured, delay)).astype(np.float32)

def records(seeds):
    "Build training inputs at earlier observation times and labels at the later command-application times."
    xs=[]; ys=[]
    for seed in seeds:
        tr=trajectory(seed)
        "train every 200 ms"
        idx=np.arange(0,len(tr['t'])-int(.8/DT)-1,10)
        for delay in DELAYS:
            j=idx+int(round(delay/DT))
            xs.append(features(tr['obs'][idx],tr['measured'][idx],delay))
            ys.append(tr['q'][j])
    return np.concatenate(xs),np.concatenate(ys).astype(np.float32)

def ci(x):
    "Calculate a Student-t confidence-interval halfwidth across route-level values."
    x=np.asarray(x)
    return float(student_t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))

def main():
    "Rebuild the original presentation experiment. Do not mix its outputs with the final Sionna evaluation."
    start=time.time()
    print('Generating training trajectories...',flush=True)
    X,y=records(range(100,140))

    "Fixed pilot settings, chosen before viewing test results. No test tuning."
    "Average predictions from randomized trees. These are fixed practical settings, not tuned on the test routes."
    model=ExtraTreesRegressor(n_estimators=60,max_depth=20,min_samples_leaf=4,max_features=.9,n_jobs=2,random_state=42)
    print('Training',X.shape,'samples/features...',flush=True)
    model.fit(X,y)
    joblib.dump(model,OUT/'beam_predictor.joblib',compress=3)
    print('Evaluating independent trajectories...',flush=True)
    rows=[]; traces=[]
    for seed in range(1000,1020):
        tr=trajectory(seed)
        "one command every 100 ms"
        idx=np.arange(0,len(tr['t'])-int(.8/DT)-1,5)
        old=np.argmax(tr['measured'][idx],axis=1)
        current=np.argmax(model.predict(features(tr['obs'][idx],tr['measured'][idx],0)),axis=1)
        for delay in DELAYS:
            j=idx+int(round(delay/DT))
            q=tr['q'][j]
            predicted=np.argmax(model.predict(features(tr['obs'][idx],tr['measured'][idx],delay)),axis=1)
            forecast=tr['obs'][idx].copy()
            forecast[:,:2]+=delay*forecast[:,2:4]
            forecast[:,4:6]+=delay*forecast[:,6:8]
            physics=np.argmax(channel(forecast,twin=True),axis=1)
            oracle=q.argmax(axis=1)
            for name,beam in zip(METHODS,[old,current,predicted,physics,oracle]):
                selected=q[np.arange(len(q)),beam]
                regret=q.max(axis=1)-selected

                "Shannon spectral efficiency proxy, not measured throughput."
                efficiency=np.log2(1+10**(selected/10))
                rows.append((seed,round(delay*1000),name,len(j),float(selected.mean()),float((selected<10).mean()*100),float(regret.mean()),float(efficiency.mean()),float((regret<=3).mean()*100)))
                if seed==1000 and np.isclose(delay,.4):
                    traces.append((name,tr['t'][j],selected,beam))
    import csv
    with (OUT/'per_trajectory.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['seed','delay_ms','method','n_decisions','mean_snr_db','outage_percent_below_10db','mean_beam_loss_db','spectral_efficiency_bits_s_hz','within_3db_percent']);w.writerows(rows)
    summary=[]
    for delay in DELAYS:
        for name in METHODS:
            r=[x for x in rows if x[1]==round(delay*1000) and x[2]==name]
            summary.append(dict(delay_ms=round(delay*1000),method=name,n_trajectories=len(r),n_decisions=sum(x[3] for x in r),mean_snr_db=np.mean([x[4] for x in r]),outage_percent=np.mean([x[5] for x in r]),outage_ci95=ci([x[5] for x in r]),beam_loss_db=np.mean([x[6] for x in r]),spectral_efficiency=np.mean([x[7] for x in r]),spectral_efficiency_ci95=ci([x[7] for x in r]),within_3db_percent=np.mean([x[8] for x in r])))
    with (OUT/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    paired={}
    for delay in DELAYS:
        a=np.array([x[5] for x in rows if x[1]==round(delay*1000) and x[2]==METHODS[0]])
        b=np.array([x[5] for x in rows if x[1]==round(delay*1000) and x[2]==METHODS[2]])
        paired[str(round(delay*1000))]=dict(outage_reduction_pp=float((a-b).mean()),ci95_pp=ci(a-b))
    metadata=dict(training_trajectory_seeds=[100,139],test_trajectory_seeds=[1000,1019],training_samples=len(X),features=X.shape[1],duration_s=30,simulation_step_ms=20,command_interval_ms=100,n_beams=N_BEAMS,array_elements=16,position_noise_sd_m=.05,velocity_noise_sd_m_s=.08,measurement_noise_sd_db=.8,outage_threshold_db=10,paired_effects=paired,python=platform.python_version(),sklearn=sklearn.__version__,run_seconds=time.time()-start,limitations=['Synthetic 2D channel, not Sionna RT','No interference, phase, diffraction, 3D geometry or protocol stack','State/velocity estimates are assumed available','Per-decision evaluation at command arrival, not continuous packet simulation','Full noisy beam snapshot at observation time, no beam-testing budget claim','One predictor, fixed settings, no test-set tuning','Local fallback, expiration, top-K probing and xApp integration are future work'])
    (OUT/'metrics.json').write_text(json.dumps(dict(metadata=metadata,summary=summary),indent=2))

    "Save the full example, enabling plots and demo reproduction."
    tr=trajectory(1000)
    np.savez_compressed(OUT/'example_trajectory.npz',**tr)
    plots(summary,tr,traces)
    print(json.dumps(dict(metadata=metadata,at_400ms=[x for x in summary if x['delay_ms']==400]),indent=2),flush=True)

def plots(summary,tr,traces):
    "Draw the original delay comparison, example timeline, and symmetric warehouse."
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.labelcolor':'#143d47','text.color':'#143d47'})
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    for k,name in enumerate(METHODS):
        r=[x for x in summary if x['method']==name]
        for ax,key,err in [(axes[0],'outage_percent','outage_ci95'),(axes[1],'spectral_efficiency','spectral_efficiency_ci95')]:
            ax.errorbar([x['delay_ms'] for x in r],[x[key] for x in r],yerr=[x[err] for x in r],label=name,color=COLORS[k],marker='o',ms=4,capsize=3,linestyle='--' if k==4 else '-')
            ax.set_xlabel('Observation-to-application delay (ms)');ax.grid(alpha=.17)
    axes[0].set_ylabel('Decisions below 10 dB SNR (%)');axes[0].set_ylim(bottom=0)
    axes[1].set_ylabel('Spectral efficiency proxy (bits/s/Hz)')
    axes[0].legend(fontsize=8,loc='upper left')
    fig.savefig(OUT/'delay_comparison.png',dpi=190);fig.savefig(OUT/'delay_comparison.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
    for name,t,q,b in traces:
        if name in [METHODS[0],METHODS[2],METHODS[4]]:
            k=METHODS.index(name);ax.plot(t,q,label=name,color=COLORS[k],lw=1.4,alpha=.9)
    ax.axhline(10,color='#143d47',ls=':',label='10 dB threshold')
    ax.set(xlabel='Time command takes effect (s)',ylabel='Selected-beam SNR (dB)',title='One held-out trajectory at 400 ms delay');ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.15)
    fig.savefig(OUT/'example_timeline.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.7),layout='constrained')
    ax.set(xlim=(0,30),ylim=(0,20),xlabel='x (m)',ylabel='y (m)',title='Simplified warehouse geometry');ax.set_aspect('equal')
    for x,y,w,h in RACKS:ax.add_patch(Rectangle((x,y),w,h,color='#9caeb2'));ax.text(x+w/2,y+h/2,'Rack',ha='center',va='center',color='white')
    ax.plot(tr['state'][:,0],tr['state'][:,1],color=COLORS[2],lw=2,label='Robot route')
    ax.plot(tr['state'][:,4],tr['state'][:,5],color=COLORS[0],lw=1,alpha=.6,label='Forklift route')
    i=350;s=tr['state'][i];ax.scatter(*BS,s=110,marker='^',color='#143d47',label='Base station')
    ax.scatter(*s[:2],s=90,color=COLORS[2]);ax.add_patch(Rectangle((s[4]-.7,s[5]-1.1),1.4,2.2,color=COLORS[0],alpha=.85))
    ax.plot([BS[0],s[0]],[BS[1],s[1]],'--',color='#143d47',lw=1)
    ax.legend(loc='upper left',fontsize=8);fig.savefig(OUT/'warehouse_geometry.png',dpi=180);plt.close(fig)

if __name__=='__main__': main()
