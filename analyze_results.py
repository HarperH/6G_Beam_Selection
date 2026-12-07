"""
Extra figures and paired comparisons for the original 2D pilot.
Run run_experiment.py in this folder first. The final Sionna evaluator does its own analysis.
"""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from run_experiment import OUT,METHODS,COLORS,DELAYS,ci

def main():
    "Read the original pilot outputs, calculate paired route differences, and draw its beam-loss figure. This does not read the final Sionna CSV format."
    payload=json.loads((OUT/'metrics.json').read_text())
    rows=list(csv.DictReader((OUT/'per_trajectory.csv').open()))
    effects={}
    for d in DELAYS:
        groups=[[r for r in rows if int(r['delay_ms'])==round(d*1000) and r['method']==m] for m in METHODS]
        a=np.array([float(r['mean_beam_loss_db']) for r in groups[0]])
        b=np.array([float(r['mean_beam_loss_db']) for r in groups[2]])
        u=np.array([float(r['spectral_efficiency_bits_s_hz']) for r in groups[0]])
        v=np.array([float(r['spectral_efficiency_bits_s_hz']) for r in groups[2]])
        effects[str(round(d*1000))]=dict(beam_loss_reduction_db=float((a-b).mean()),beam_loss_reduction_ci95_db=ci(a-b),efficiency_gain_bits_s_hz=float((v-u).mean()),efficiency_gain_ci95=ci(v-u),efficiency_gain_percent=float((v.mean()/u.mean()-1)*100))
    payload['paired_analysis']=effects
    (OUT/'metrics.json').write_text(json.dumps(payload,indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'text.color':'#143d47'})
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
    for k,m in enumerate(METHODS[:-1]):
        g=[[r for r in rows if int(r['delay_ms'])==round(d*1000) and r['method']==m] for d in DELAYS]
        vals=[np.array([float(r['mean_beam_loss_db']) for r in sub]) for sub in g]
        ax.errorbar(DELAYS*1000,[v.mean() for v in vals],yerr=[ci(v) for v in vals],label=m,color=COLORS[k],marker='o',capsize=3,lw=2)
    ax.set(xlabel='Observation-to-application delay (ms)',ylabel='Mean loss versus best beam (dB)',ylim=(-.02,1.35))
    ax.grid(alpha=.15);ax.legend(fontsize=10)
    fig.savefig(OUT/'beam_loss.png',dpi=190);fig.savefig(OUT/'beam_loss.pdf');plt.close(fig)
    print(json.dumps(effects,indent=2))

if __name__=='__main__':main()
