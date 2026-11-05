"""2026-11-01: Build a self-contained, dependency-free review viewer."""

import json
from pathlib import Path

import numpy as np

TEMPLATE = '''<!doctype html><meta charset="utf-8"><title>Exhaust splice POC</title>
<style>body{margin:0;background:#15191d;color:#dde5eb;font:15px system-ui}header{padding:16px 22px;background:#20272d}h1{font-size:20px;margin:0 0 8px}button,select{padding:6px;margin:3px;background:#303c47;color:white;border:1px solid #71808b;border-radius:4px}canvas{width:100vw;height:calc(100vh - 175px);display:block}small{display:block;margin:8px 0}label{margin-left:15px}</style>
<header><h1>Exhaust splice v3 — shortest face gap with normals below 90°</h1>
<select id="vehicle"><option>hopper</option><option>percheron</option></select>
<select id="mode"><option value="result">Shortest-gap splice</option><option value="previous">Previous (v2)</option><option value="overlay">Original + mirror</option><option value="original">Original</option><option value="mirrored">Mirror</option></select>
<button onclick="view(0,1.5707)">Top</button><button onclick="view(0,0)">Front</button><button onclick="view(1.5707,0)">Side</button><button onclick="focusJoin()">Focus join</button><button onclick="reset()">Fit</button>
<label><input type="checkbox" id="wire">Wireframe</label>
<small><span style="color:#55b9ef">Blue: original inlet</span> · <span style="color:#f6a45c">Orange: mirrored outlet</span> · <span style="color:#70e596">Green: new bridge</span>. Drag to orbit · Shift-drag to pan · Wheel to zoom.</small>
<small>Whole faces removed at authored loops. Shortest filled-face gap with flow normals &lt;90°; zero-roll sweep and intersection checks retained. JBeam and whole-vehicle fit remain unvalidated.</small></header><canvas id="canvas"></canvas>
<script>const data=DATA;
const canvas=document.getElementById('canvas'),ctx=canvas.getContext('2d'),vehicle=document.getElementById('vehicle'),mode=document.getElementById('mode'),wire=document.getElementById('wire');
let yaw=.5,pitch=.5,center=[0,0,0],scale=200,pan=[0,0],last=null;
function vectors(){return [[Math.cos(yaw),Math.sin(yaw),0],[-Math.sin(yaw)*Math.sin(pitch),Math.cos(yaw)*Math.sin(pitch),Math.cos(pitch)],[Math.sin(yaw)*Math.cos(pitch),-Math.cos(yaw)*Math.cos(pitch),Math.sin(pitch)]]}
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),sub=(a,b)=>a.map((x,i)=>x-b[i]);
function reset(){document.querySelector('option[value=previous]').disabled=!data[vehicle.value].previous;if(mode.value==='previous'&&!data[vehicle.value].previous)mode.value='result';const p=data[vehicle.value].result.p,lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];for(const v of p)for(let j=0;j<3;j++){lo[j]=Math.min(lo[j],v[j]);hi[j]=Math.max(hi[j],v[j])}center=lo.map((v,j)=>(v+hi[j])/2);scale=Math.min(canvas.width,canvas.height)*.75/Math.hypot(...sub(hi,lo));pan=[0,0];draw()}
function focusJoin(){center=data[vehicle.value].center;scale=Math.min(canvas.width,canvas.height)/.65;pan=[0,0];draw()}
function view(y,p){yaw=y;pitch=p;draw()}
function draw(){ctx.fillStyle='#15191d';ctx.fillRect(0,0,canvas.width,canvas.height);const basis=vectors(),meshes=mode.value==='overlay'?['original','mirrored']:[mode.value],tris=[];for(const key of meshes){const mesh=data[vehicle.value][key];for(let i=0;i<mesh.p.length;i+=3){const p=mesh.p.slice(i,i+3).map(v=>basis.map(b=>dot(sub(v,center),b)));tris.push({p,depth:p.reduce((s,v)=>s+v[2],0)/3,region:mesh.r[i/3]})}}tris.sort((a,b)=>a.depth-b.depth);const colors=[[85,185,239],[246,164,92],[112,229,150]];for(const tri of tris){const p=tri.p,a=sub(p[1],p[0]),b=sub(p[2],p[0]),n=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],shade=.45+.55*Math.abs(n[2])/(Math.hypot(...n)||1);ctx.beginPath();p.forEach((v,i)=>ctx[i?'lineTo':'moveTo'](canvas.width/2+pan[0]+v[0]*scale,canvas.height/2+pan[1]-v[1]*scale));ctx.closePath();ctx.fillStyle=`rgb(${colors[tri.region].map(c=>Math.round(c*shade)).join(',')})`;ctx.fill();if(wire.checked){ctx.strokeStyle='#17222b';ctx.lineWidth=.6;ctx.stroke()}}}
function resize(){canvas.width=window.innerWidth;canvas.height=Math.max(300,window.innerHeight-175);reset()}
canvas.onpointerdown=e=>{last=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)};canvas.onpointerup=()=>last=null;canvas.onpointermove=e=>{if(!last)return;let dx=e.clientX-last[0],dy=e.clientY-last[1];if(e.shiftKey){pan[0]+=dx;pan[1]+=dy}else{yaw+=dx*.008;pitch=Math.max(-1.57,Math.min(1.57,pitch+dy*.008))}last=[e.clientX,e.clientY];draw()};canvas.onwheel=e=>{e.preventDefault();scale*=Math.exp(-e.deltaY*.001);draw()};vehicle.onchange=reset;mode.onchange=draw;wire.onchange=draw;window.onresize=resize;const query=new URLSearchParams(location.search);if(data[query.get('vehicle')])vehicle.value=query.get('vehicle');resize();if(query.get('focus')==='join')focusJoin();if(query.get('view')==='side')view(1.5707,0);
</script>'''


def main():
    root = Path('.tmp/exhaust-splice-poc')
    data = {}
    for name in ('hopper', 'percheron'):
        archive = np.load(root/name/'meshes.npz')
        report = json.loads((root/name/'report.json').read_text())
        data[name] = {'center': np.array(report['bridge_centers']).mean(0).tolist()}
        for key, region in [('original', 0), ('mirrored', 1), ('result', 2)]:
            mesh = archive[key]
            data[name][key] = {'p': mesh[:, :, :3].reshape(-1, 3).round(7).tolist(),
                               'r': archive['regions'].tolist() if key == 'result' else [region]*len(mesh)}
        previous_path = root/'v2'/name/'meshes.npz'
        if previous_path.exists():
            previous = np.load(previous_path)
            data[name]['previous'] = {'p': previous['result'][:, :, :3].reshape(-1, 3).round(7).tolist(),
                                      'r': previous['regions'].tolist()}
    path = root/'viewer.html'
    path.write_text(TEMPLATE.replace('DATA', json.dumps(data, separators=(',', ':'))), encoding='utf-8')
    print(path.resolve())


if __name__ == '__main__':
    main()
