"""
Program correctness checks using artificial channels with known behavior.
"""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import evaluate_beam_controllers as ev


class ConstantModel:
    def __init__(self):
        "Remember the last predictor input so the delay test can inspect exactly what the controller saw."
        self.inputs=None

    def predict(self,x):
        "Return a fixed prediction for this software test. It is not the research model."
        self.inputs=x.copy()
        return np.tile(np.linspace(-75,-60,24),(len(x),1))


def fixtures(n=40):
    "Make a small artificial dataset with known values for software checks only."
    config=dict(dt_s=.02,tx_power_dbm=10.,noise_dbm=-87.,
                beam_angles_deg=np.linspace(-70,70,24).tolist(),layout="asymmetric")
    state=np.zeros((n,8))
    state[:,0]=np.arange(n)
    state[:,1]=10
    state[:,4]=12
    state[:,5]=8
    meta=dict(split="test",route_id=0,route_seed=63000,receiver="pedestrian",
              obstacle="moving",frequency_ghz=12.,frames=n,path="test/toy.npz")
    ep=dict(meta=meta,time=np.arange(n)*.02,state=state,
            gain=np.full((n,24),-70.))
    args=SimpleNamespace(position_noise=0.,velocity_noise=0.,measurement_noise=0.,
                         outage_threshold=10.)
    calibration=dict(expiry_s=.08,optimism_margin_db=3.)
    return config,ep,args,calibration


class EvaluationChecks(unittest.TestCase):
    def test_probe_budgets(self):
        "Check that each fixed policy uses its stated budget and the adaptive policy never exceeds five probes."
        angles=np.linspace(-70,70,24)
        pred=np.linspace(0,30,24)
        for method in ["reactive","geometry","ai_zero","ai_delay"]:
            for k in [1,3,5]:
                for recovery in [False,True]:
                    p=ev.Probes(np.linspace(-10,30,24),np.zeros(24))
                    chosen,_,_=ev.choose(method,k,pred,12,recovery,4,angles,p,10,.08,
                                          dict(expiry_s=.08,optimism_margin_db=3))
                    self.assertEqual(len(p.values),k)
                    self.assertIn(chosen,p.values)
        for age in [0.,.16]:
            p=ev.Probes(np.full(24,-20.),np.zeros(24))
            ev.choose("adaptive",5,pred,12,True,4,angles,p,10,age,
                       dict(expiry_s=.08,optimism_margin_db=3))
            self.assertLessEqual(len(p.values),5)

    def test_radio_is_counted_and_repeated_reads_are_not_new_probes(self):
        "Check that repeated access to the same measurement is not counted as another radio probe."
        p=ev.Probes(np.arange(24),np.zeros(24))
        p.read(3)
        p.read(3)
        self.assertEqual(len(p.values),1)
        self.assertEqual(p.values[3],3)

    def test_prediction_only_sees_delayed_state(self):
        "Check the observation timestamp and horizon, then change later state to check that it cannot affect earlier decisions."
        config,ep,args,cal=fixtures()
        model=ConstantModel()
        ages=np.array([0,1,2,4,8])
        _,trace=ev.evaluate_episode(ep,model,cal,config,args,ages,2,4,"ai_delay",3)
        idx=ev.decision_indices(len(ep["time"]),ages,2)
        np.testing.assert_array_equal(model.inputs[:,:8],ep["state"][idx-4])
        np.testing.assert_allclose(model.inputs[:,-1],.10)
        modified={**ep,"state":ep["state"].copy()}
        modified["state"][idx[1]-4+1:]+=1000
        _,trace2=ev.evaluate_episode(modified,ConstantModel(),cal,config,args,ages,2,4,"ai_delay",3)
        np.testing.assert_array_equal(trace["snr"][:4],trace2["snr"][:4])

    def test_equal_quality_beams_have_zero_regret(self):
        "All beams are equally good here, so every valid selection must have zero beam loss."
        config,ep,args,cal=fixtures()
        row,_=ev.evaluate_episode(ep,ConstantModel(),cal,config,args,np.array([0,1,2,4,8]),2,4,"ai_delay",3)
        self.assertEqual(row["mean_beam_loss_db"],0)
        self.assertEqual(row["startup_probes"],24)
        self.assertEqual(row["steady_probes_per_decision"],3)

    def test_failures_between_checks_are_included(self):
        "Make a beam fail between checks and confirm that the outage calculation catches it."
        config,ep,args,cal=fixtures()
        ep["gain"][:]=-70
        ep["gain"][::2,0]=-60
        ep["gain"][1::2,0]=-100
        common=(ep,ConstantModel(),cal,config,args,np.array([0,1,2,4,8]),2,0)
        full,_=ev.evaluate_episode(*common,"full",24)
        ideal,_=ev.evaluate_episode(*common,"oracle",0)
        self.assertEqual(full["outage_percent"],50)
        self.assertEqual(ideal["outage_percent"],0)
        self.assertEqual(full["max_outage_ms"],20)

    def test_end_to_end_artificial_fixture(self):
        "Run the whole evaluation in a temporary folder. Its artificial output is deleted and must not enter the report."
        with tempfile.TemporaryDirectory(prefix="beam_software_check_") as temp:
            root=Path(temp)/"artificial_channels"
            root.mkdir()
            config,_,_,_=fixtures(40)
            config.update(frequencies_ghz=[12.],counts=dict(train=1,validation=1,test=1),
                          software_test_only=True)
            manifest=[]
            for split,seed in [("train",41000),("validation",52000),("test",63000)]:
                (root/split).mkdir()
                for receiver in ["fixed","pedestrian","vehicle_stress"]:
                    for obstacle in ["stationary","moving"]:
                        _,ep,_,_=fixtures(40)
                        phase=np.arange(40)/4+(seed%7)
                        beam_center=12+5*np.sin(phase)
                        ep["gain"]=-65-.6*(np.arange(24)[None,:]-beam_center[:,None])**2
                        ep["state"][:,0]=22+np.sin(phase)
                        ep["state"][:,4]=12+np.cos(phase)
                        path=f"{split}/{receiver}_{obstacle}.npz"
                        meta=dict(ep["meta"],split=split,route_seed=seed,receiver=receiver,
                                  obstacle=obstacle,path=path)
                        np.savez_compressed(root/path,time_s=ep["time"],state=ep["state"],
                            gain_db=ep["gain"],metadata_json=json.dumps(meta))
                        manifest.append(meta)
            (root/"config.json").write_text(json.dumps(config))
            (root/"manifest.json").write_text(json.dumps(manifest))
            output=Path(temp)/"software_check_output"
            command=[sys.executable,str(Path(ev.__file__)),"--data",str(root),"--out",str(output)]
            result=subprocess.run(command,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            with (output/"per_trajectory.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),450)
            self.assertTrue((output/"12GHz_resource_tradeoff.png").exists())
            self.assertTrue((output/"12GHz_outage_vs_delay.png").exists())
            self.assertTrue((output/"example_test_trajectory.png").exists())


if __name__=="__main__":
    print("SOFTWARE CHECKS ONLY: artificial channels are not experiment results.",flush=True)
    unittest.main(verbosity=2)
