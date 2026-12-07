"""
Build an offline HTML replay of the original held-out synthetic route.
The replay is for the earlier 2D pilot and does not show the final Sionna controller results.
"""
import json
import numpy as np
import joblib
from run_experiment import OUT,trajectory,features,channel,ANGLES

"Load the earlier pilot model before calculating the replay beam choices."
model=joblib.load(OUT/'beam_predictor.joblib')
tr=trajectory(1000)
idx=np.arange(0,len(tr['t'])-41,5)
data={}
for delay in [.4,.8]:
    j=idx+round(delay/.02)
    old=tr['measured'][idx].argmax(axis=1)
    ai=model.predict(features(tr['obs'][idx],tr['measured'][idx],delay)).argmax(axis=1)
    forecast=tr['obs'][idx].copy()
    forecast[:,:2]+=delay*forecast[:,2:4]
    forecast[:,4:6]+=delay*forecast[:,6:8]
    cv=channel(forecast,twin=True).argmax(axis=1)
    data[str(round(delay*1000))]=dict(t=tr['t'][j].round(3).tolist(),state=tr['state'][j].round(4).tolist(),obs=tr['obs'][idx].round(4).tolist(),q=tr['q'][j].round(4).tolist(),beam=np.column_stack([old,ai,cv]).tolist())

"The embedded HTML and JavaScript draw an offline replay from the data calculated above."
html=r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Warehouse beam selection pilot</title>
<style>body{font:16px system-ui,Arial;color:#143d47;background:#f4f7f8;margin:0}header{background:#143d47;color:white;padding:24px 5%}header h1{font-size:28px;margin:0 0 8px}main{max-width:1200px;margin:24px auto;padding:0 20px}.controls{display:flex;gap:22px;align-items:center;flex-wrap:wrap}button,select{font:inherit;padding:8px;border:1px solid #a7b9bd;border-radius:4px;background:white}button{cursor:pointer}input[type=range]{width:100%;margin:20px 0}.grid{display:grid;grid-template-columns:3fr 2fr;gap:24px}canvas{width:100%;background:white;border:1px solid #d4e1e4}h2{font-size:20px}#status{font-size:20px;font-weight:600;margin:16px 0}.note{color:#506b73;line-height:1.6}table{border-collapse:collapse;width:100%;background:white}td,th{text-align:left;padding:10px;border-bottom:1px solid #dde7e9}.active{background:#e0f2ef}a{color:#008f87}@media(max-width:800px){.grid{grid-template-columns:1fr}}</style>
<header><h1>Warehouse beam selection under control delay</h1><div>Replay of an actual held-out synthetic trajectory. Simplified geometric twin, fixed 24-beam codebook.</div></header>
<main><div class="controls"><button id="play">Play</button><label>Delay <select id="delay"><option value="400">400 ms</option><option value="800" selected>800 ms stress test</option></select></label><label>Show beam <select id="method"><option value="0">Delayed measurement</option><option value="1" selected>AI uses delay</option><option value="2">Twin extrapolation</option></select></label><span id="time"></span></div><input id="slider" aria-label="Replay time" type="range" min="0" value="0" step="1"><div class="grid"><section><canvas id="scene" width="900" height="610"></canvas><p class="note">Teal: robot. Orange: forklift. Gray: racks. Dashed outlines show the earlier observations supplied to the controller. The colored ray shows the chosen transmit beam's center direction, not a traced propagation path.</p></section><section><h2>Beam quality when the command takes effect</h2><canvas id="beams" width="650" height="350"></canvas><div id="status"></div><table><thead><tr><th>Controller</th><th>SNR</th><th>Beam loss</th></tr></thead><tbody id="rows"></tbody></table></section></div><p class="note">SNR is in dB. Beam loss compares the chosen beam with the best beam at this same application time. The AI receives only earlier observations and the specified delay. No live hardware, Sionna RT or OCUDU/FlexRIC connection is present. This replay uses test seed 1000. Aggregate results use 20 test seeds.</p></main>
<script>const DATA=__DATA__,ANGLE=__ANGLES__;
const colors=['#cf5b42','#008f87','#d9a21f'], names=['Delayed measurement','AI uses delay','Twin extrapolation'];
const slider=document.getElementById('slider'),delay=document.getElementById('delay'),method=document.getElementById('method');let playing=false,last=0;
const scene=document.getElementById('scene'),ctx=scene.getContext('2d'),chart=document.getElementById('beams'),c=chart.getContext('2d');
function paint(){const d=DATA[delay.value],i=+slider.value,m=+method.value;slider.max=d.t.length-1;const s=d.state[i],o=d.obs[i],q=d.q[i],b=d.beam[i][m],best=Math.max(...q);
document.getElementById('time').textContent='Application time: '+d.t[i].toFixed(1)+' s';
ctx.clearRect(0,0,900,610);const X=x=>50+x*26,Y=y=>565-y*26;
ctx.strokeStyle='#d4e1e4';ctx.strokeRect(X(0),Y(20),780,520);ctx.font='19px Arial';ctx.fillStyle='#143d47';ctx.fillText('30 m',410,600);ctx.fillText('20 m',4,40);
for(const [x,y,w,h] of [[9,1,7,3],[9,16,7,3]]){ctx.fillStyle='#9caeb2';ctx.fillRect(X(x),Y(y+h),w*26,h*26);ctx.fillStyle='white';ctx.fillText('Rack',X(x)+60,Y(y+h)+45)}
ctx.strokeStyle='#d6e7e3';ctx.lineWidth=2;ctx.beginPath();for(let k=0;k<=i;k++){const p=d.state[k];k?ctx.lineTo(X(p[0]),Y(p[1])):ctx.moveTo(X(p[0]),Y(p[1]))}ctx.stroke();
ctx.strokeStyle=colors[m];ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(X(2),Y(10));ctx.lineTo(X(2+28*Math.cos(ANGLE[b])),Y(10+28*Math.sin(ANGLE[b])));ctx.save();ctx.beginPath();ctx.rect(X(0),Y(20),780,520);ctx.clip();ctx.beginPath();ctx.moveTo(X(2),Y(10));ctx.lineTo(X(2+28*Math.cos(ANGLE[b])),Y(10+28*Math.sin(ANGLE[b])));ctx.stroke();ctx.restore();
ctx.fillStyle='#143d47';ctx.fillRect(X(2)-10,Y(10)-14,20,28);ctx.fillText('BS',X(2)-14,Y(10)+42);
ctx.fillStyle='#cf5b42';ctx.fillRect(X(s[4]-.7),Y(s[5]+1.1),1.4*26,2.2*26);
ctx.fillStyle='#008f87';ctx.beginPath();ctx.arc(X(s[0]),Y(s[1]),11,0,Math.PI*2);ctx.fill();
ctx.setLineDash([6,5]);ctx.lineWidth=2;ctx.strokeStyle='#cf5b42';ctx.strokeRect(X(o[4]-.7),Y(o[5]+1.1),1.4*26,2.2*26);ctx.strokeStyle='#008f87';ctx.beginPath();ctx.arc(X(o[0]),Y(o[1]),13,0,Math.PI*2);ctx.stroke();ctx.setLineDash([]);
c.clearRect(0,0,650,350);c.font='16px Arial';const yy=v=>290-(Math.max(-35,Math.min(30,v))+35)/65*240;for(const v of [-30,-10,10,30]){c.fillStyle='#506b73';c.fillText(v,5,yy(v)+5);c.strokeStyle='#edf1f3';c.beginPath();c.moveTo(40,yy(v));c.lineTo(640,yy(v));c.stroke()}for(let k=0;k<24;k++){c.fillStyle=k===b?colors[m]:'#a9bdc2';c.fillRect(43+k*24.6,yy(q[k]),18,290-yy(q[k]));if(k%3===0){c.fillStyle='#143d47';c.fillText(k,43+k*24.6,315)}}c.fillText('Beam index (zero based)',210,345);c.fillText('SNR (dB), display clipped below -35',150,25);
document.getElementById('status').textContent='Beam '+b+' gives '+q[b].toFixed(1)+' dB SNR';
document.getElementById('rows').innerHTML=names.map((name,k)=>{const v=q[d.beam[i][k]];return '<tr class="'+(k===m?'active':'')+'"><td>'+name+'</td><td>'+v.toFixed(1)+' dB</td><td>'+(best-v).toFixed(2)+' dB</td></tr>'}).join('');}
function tick(t){if(playing&&t-last>100){slider.value=(+slider.value+1)%DATA[delay.value].t.length;paint();last=t}requestAnimationFrame(tick)}
document.getElementById('play').onclick=()=>{playing=!playing;document.getElementById('play').textContent=playing?'Pause':'Play'};slider.oninput=paint;delay.onchange=paint;method.onchange=paint;paint();requestAnimationFrame(tick);
</script></html>'''
"Embed the arrays in the HTML so the replay does not need a server or Python after it is built."
html=html.replace('__DATA__',json.dumps(data,separators=(',',':'))).replace('__ANGLES__',json.dumps(ANGLES.tolist()))
(OUT.parent/'warehouse_demo.html').write_text(html)
print('Wrote warehouse_demo.html')
