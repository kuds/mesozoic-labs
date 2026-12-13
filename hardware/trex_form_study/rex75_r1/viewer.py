"""Build an offline geometry inspector. Run python viewer.py [BASE.xml] [rex75.xml]."""

import hashlib
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np


def triangles(m, i):
    """Local vertices and triangles, using MuJoCo's compiled mesh frame."""
    kind = m.geom_type[i]
    r, h, _ = m.geom_size[i]
    if kind == mj.mjtGeom.mjGEOM_MESH:
        k = m.geom_dataid[i]
        a, b = m.mesh_vertadr[k], m.mesh_faceadr[k]
        return (m.mesh_vert[a : a + m.mesh_vertnum[k]], m.mesh_face[b : b + m.mesh_facenum[k]])
    if kind == mj.mjtGeom.mjGEOM_BOX:
        points = (
            np.array([[x, y, z] for z in [-1, 1] for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]) * m.geom_size[i]
        )
        faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
        for j in range(4):
            k = (j + 1) % 4
            faces.extend([[j, k, j + 4], [k, k + 4, j + 4]])
        return points, np.array(faces)
    if kind == mj.mjtGeom.mjGEOM_CYLINDER:
        rings = [(0, -h), (r, -h), (r, h), (0, h)]
        n = 32
    elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
        rings = [(r * np.cos(t), s * (h + r * np.sin(t))) for s in (-1, 1) for t in np.linspace(0, np.pi / 2, 5)[::s]]
        n = 12
    else:
        raise ValueError(m.geom(i).name)
    points = [[a * np.cos(t), a * np.sin(t), z] for a, z in rings for t in np.arange(n) * 2 * np.pi / n]
    faces = []
    for j in range(len(points) - n):
        k = j + 1 if j % n != n - 1 else j + 1 - n
        if rings[j // n][0] > 1e-10:
            faces.append([j, k, j + n])
        if rings[j // n + 1][0] > 1e-10:
            faces.append([k, k + n, j + n])
    return np.array(points), np.array(faces)


def scene(path):
    m = mj.MjModel.from_xml_path(str(path))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    mj.mj_forward(m, d)
    parts = {}
    for i in range(m.ngeom):
        name = m.geom(i).name
        if not name.startswith(("hw_", "cover_")):
            continue
        v, f = triangles(m, i)
        world = v @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
        dimensions = ""
        size = m.geom_size[i] * 2000
        if m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
            dimensions = " × ".join(f"{v:g}" for v in size) + " mm"
        elif m.geom_type[i] == mj.mjtGeom.mjGEOM_CYLINDER:
            dimensions = f"Ø{size[0]:g} × {size[1]:g} mm"
        elif m.geom_type[i] == mj.mjtGeom.mjGEOM_CAPSULE:
            dimensions = f"Ø{size[0]:g} × {size[0] + size[1]:g} mm overall"
        parts[name] = dict(
            dimensions=dimensions,
            v=np.round(world * 1000, 3).ravel().tolist(),
            f=f.ravel().tolist(),
            body=m.body(m.geom_bodyid[i]).name,
            shell=name.startswith("cover_"),
        )
    anchors = [d.xanchor[m.joint("left_" + j).id] * 1000 for j in ("hip_roll", "hip_pitch", "knee", "ankle_pitch")]
    return dict(
        parts=parts,
        hip=((anchors[0] + anchors[1]) / 2).tolist(),
        knee=anchors[2].tolist(),
        ankle=((anchors[2] + anchors[3]) / 2).tolist(),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        mass=round(float(m.body_mass.sum()), 3),
    )


def build(base, refined):
    old, new = scene(base), scene(refined)
    common = {k: v for k, v in old["parts"].items() if new["parts"].get(k) == v}
    for model in (old, new):
        for k in common:
            model["parts"].pop(k)
        for part in model["parts"].values():
            part["changed"] = True
    data = json.dumps([common, new, old], separators=(",", ":"))
    return HTML.replace("__DATA__", data)


HTML = r"""<!DOCTYPE html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mesozoic Labs · T. rex 75</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#faf9f5;color:#183538;font:15px/1.4 system-ui,sans-serif;display:flex;flex-direction:column;height:100dvh;min-height:420px}
header,footer,nav,.bar,.key{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,footer{padding:18px 4vw;justify-content:space-between}header{border-bottom:1px solid #d6ddd8}footer{font-size:13px;color:#526665}
h1{font:600 clamp(18px,3vw,30px)/1.3 system-ui;margin:3px 0 0;letter-spacing:-.04em}
small{font:bold 11px monospace;color:#007872;letter-spacing:.14em}
nav{gap:3px;background:#e8ece8;border-radius:10px;padding:4px}
button,label{cursor:pointer;color:inherit;border:0;font:600 14px system-ui;white-space:nowrap}
button{padding:8px 14px;background:transparent;border-radius:7px}button:hover{background:#d8e1dc}button.on{background:#173e40;color:#fff}
.tools{display:flex;align-items:center;gap:5px}.tools button{border:1px solid #d3ddd9;padding:6px 10px}input{accent-color:#007872;vertical-align:middle}main{position:relative;flex:1;background:radial-gradient(ellipse,#fffef9,#e5ebe6);overflow:hidden}
canvas{display:block;width:100%;height:100%;position:absolute;touch-action:none;cursor:grab}canvas:active{cursor:grabbing}
.bar{padding:10px 4vw;justify-content:space-between}.key{gap:16px;font-size:13px}
i{display:inline-block;width:10px;height:10px;background:#ed6639;border-radius:2px;margin-right:6px}
#read,#tip,#scale{position:absolute;pointer-events:none;font:13px monospace;background:#faf9f5de;border-radius:6px;padding:7px 10px}
#read{top:14px;left:4vw}#tip{bottom:14px;left:4vw}#scale{bottom:14px;right:4vw;text-align:center}
#rule{border:1px solid;border-top:0;height:6px;margin-top:4px}
@media(max-width:759px),(max-height:515px){.tools label:nth-child(2){display:none}}
@media(max-width:640px){header,footer{padding:10px 3vw;gap:6px}button{padding:7px 8px;font-size:13px}.bar{padding:6px 3vw;gap:6px}footer{font-size:11px}#tip{font-size:11px;max-width:62%}.key{font-size:12px;gap:8px}}
</style>
<header><div><small>MESOZOIC LABS &nbsp; / &nbsp; 75-M-H-10</small><h1>T. rex &nbsp;·&nbsp; 75 cm study</h1></div>
<nav id="edition" aria-label="Model"><button>Refined</button><button>Original</button></nav></header>
<section class="bar"><nav id="views" aria-label="Inspect"><button>Full body</button><button>Left hip</button><button>Left knee</button><button>Left ankle</button></nav>
<div class="tools"><label><input type="checkbox" id="shells" checked> Shells</label>
<label><input type="checkbox" id="labels" checked> Labels</label>
<button id="minus" aria-label="Zoom out">−</button><button id="plus" aria-label="Zoom in">+</button><button id="reset">Reset view</button></div></section>
<main><canvas aria-label="Drag to orbit the model, use the wheel to zoom"></canvas>
<div id="read"></div><div id="tip" hidden></div><div id="scale"><span></span><div id="rule"></div></div></main>
<footer><div class="key"><span><i></i>Changed parts</span><span><i style="background:#216a70"></i>Other motors</span><span><i style="background:#536170"></i>Other hardware</span></div>
<span>Drag to orbit · Shift-drag to pan · Tap or hover for part details</span>
<span>MuJoCo home pose · Concept geometry</span></footer>
<script>
const [common,...models]=__DATA__;
const $=s=>document.querySelector(s), canvas=$('canvas'),ctx=canvas.getContext('2d'),shells=$('#shells');
let view=0, edition=0, yaw, pitch, zoom, active, hit, frame, drag, panX=0, panY=0;
for(const set of [common,...models.map(m=>m.parts)])for(const [name,p] of Object.entries(set)){
  p.name=name.replace(/^(hw|cover)_/,'').replaceAll('_',' ');
  p.color=p.changed?[242,103,53]:p.shell?[177,197,183]:name.includes('motor')?[33,106,112]:[83,97,112];
  p.points=new Float32Array(p.v.length);
}
function select(bar,i){
  [...$(bar).children].forEach((b,j)=>{b.classList.toggle('on',i===j);b.setAttribute('aria-pressed',i===j)});
}
function draw(){
  frame=null;
  const model=models[edition], w=canvas.width, h=canvas.height;
  const center=[[ -88,0,347 ], model.hip.slice(),model.knee.slice(),model.ankle.slice()][view];
  if(view===1)center[2]-=20;
  if(view===2)center[2]-=51;
  if(view===3){center[0]-=57;center[2]-=13}
  const unit=zoom*Math.min(w/[1980,390,300,292][view],h/[1000,318,368,362][view]);
  const step=[1,2,5,10,20,50,100,200,500,1000].find(x=>x*unit*canvas.clientWidth/w>=46)||1000;
  $('#scale span').textContent=step+' mm';
  $('#rule').style.width=step*unit*canvas.clientWidth/w+'px';
  $('#read').textContent=['Full body','Left hip detail','Left knee detail','Left ankle detail'][view]+'  /  '+model.mass.toFixed(3)+' kg total';
  $('#read').title='Model SHA-256 '+model.sha256;
  active=Object.values({...common,...model.parts}).filter(p=>{
    if(p.shell&&!shells.checked)return false;
    if(view===1)return /^left (hip|thigh|yaw adapter|pitch spacer|yaw anchor)|^pelvis/.test(p.name);
    if(view===3)return /^left (ankle|metatarsus|foot plate|calf)/.test(p.name);
    if(view===2)return /^left (knee|femur|tibia|ankle|calf|thigh lower|shank|hock|yaw adapter)/.test(p.name);
    return true;
  });
  const im=ctx.createImageData(w,h), rgb=im.data, zbuf=new Float32Array(w*h).fill(-Infinity);
  hit=new Uint16Array(w*h);
  const a=Math.cos(yaw),b=Math.sin(yaw),c=Math.cos(pitch),d=Math.sin(pitch);
  // Orthographic projection. Rasterize with depth testing so intersections stay visible.
  active.forEach(({v,f,points:P,color},idx)=>{
    for(let i=0;i<v.length;i+=3){
      const x=v[i]-center[0],y=v[i+1]-center[1],z=v[i+2]-center[2],u=b*x+a*y;
      P[i]=w*(.5+panX)+unit*(-a*x+b*y);P[i+1]=h*(.5+panY)+unit*(d*u-c*z);P[i+2]=unit*(c*u+d*z);
    }
    for(let t=0;t<f.length;t+=3){
      const i=3*f[t],j=3*f[t+1],k=3*f[t+2],x=P[i],y=P[i+1],z=P[i+2];
      const dx=P[j]-x,dy=P[j+1]-y,dz=P[j+2]-z,ex=P[k]-x,ey=P[k+1]-y,ez=P[k+2]-z;
      const area=dx*ey-dy*ex;
      if(Math.abs(area)<.01)continue;
      const x0=Math.max(0,Math.ceil(x+Math.min(0,dx,ex))),x1=Math.min(w-1,x+Math.max(0,dx,ex));
      const y0=Math.max(0,Math.ceil(y+Math.min(0,dy,ey))),y1=Math.min(h-1,y+Math.max(0,dy,ey));
      if(x1<x0||y1<y0)continue;
      const nx=(dy*ez-dz*ey)/area,ny=(dz*ex-dx*ez)/area;
      const light=.60+.49*Math.max(0,(.66-.35*nx-.66*ny)/Math.hypot(nx,ny,1));
      const r=color[0]*light,g=color[1]*light,bl=color[2]*light;
      for(let Y=y0;Y<=y1;Y++)for(let X=x0;X<=x1;X++){
        const u=((X-x)*ey-(Y-y)*ex)/area,v=((Y-y)*dx-(X-x)*dy)/area;
        if(u<0||v<0||u+v>1)continue;
        const D=z+dz*u+ez*v, q=Y*w+X;
        if(D<=zbuf[q])continue;
        zbuf[q]=D;hit[q]=idx+1;
        rgb[4*q]=r;rgb[4*q+1]=g;rgb[4*q+2]=bl;rgb[4*q+3]=255;
      }
    }
  });
  for(let i=0;i<h*w;i++)if(hit[i]&&(hit[i]!==hit[i-1]||hit[i]!==hit[i-w]))
    for(let k=i*4;k<i*4+3;k++)rgb[k]*=.65;
  ctx.putImageData(im,0,0);
  if($('#labels').checked&&$('#labels').offsetWidth&&canvas.clientWidth>=760&&canvas.clientHeight>=280)annotate();
}

// Anchor leaders to a visible pixel of the named part. Occluded parts get no leader.
function annotate(){
  const tags=[
    [['left hip bracket web','Hip web'],['left thigh upper','Thigh shell'],
     ['left hip pitch motor','Hip pitch'],['left knee motor','Knee motor'],
     ['left tibia pos','Tibia plate'],['left tibia plate0','Tibia plate'],
     ['left metatarsus plate0','Metatarsus'],['left ankle motor b','Ankle motor']],
    [['left hip roll motor','Roll motor'],['left hip pitch motor','Pitch motor'],
     ['left hip yaw motor','Yaw motor'],['left hip bracket web','Roll web'],
     ['left hip bracket','Hip bracket'],['pelvis plate l rear','Slotted plate'],
     ['pelvis plate l','Pelvis plate'],['left thigh bracket','Thigh bracket']],
    [['left knee motor','Knee motor'],['left knee rod','Knee rod'],
     ['left knee output','Output'],['left yaw adapter','Yaw adapter'],
     ['left femur cap','Femur cap'],['left femur plate0','Femur plate'],
     ['left tibia pos','Tibia plate'],['left tibia plate0','Tibia plate'],
     ['left ankle motor b','Ankle motor']],
    [['left ankle crank a','Crank A'],['left ankle crank b','Crank B'],
     ['left ankle rod a','Rod A'],['left ankle rod b','Rod B'],
     ['left ankle horn a','Foot horn A'],['left ankle horn b','Foot horn B'],
     ['left ankle base a','Base A'],['left ankle base b','Base B'],
     ['left ankle motor a','Motor A'],['left ankle motor b','Motor B'],
     ['left ankle ujoint','Ankle joint']]
  ][view];
  const w=canvas.width,h=canvas.height,k=w/canvas.clientWidth;
  const lookup=[], entries=[];
  for(const [name,label] of tags){
    const i=active.findIndex(p=>p.name===name);
    if(i<0)continue;
    const ref={label,x:0,y:0,count:0,id:i+1};
    entries.push(ref);lookup[i+1]=ref;
  }
  // Two-pixel sampling is enough for selecting an annotation point.
  for(let y=0;y<h;y+=2)for(let x=0;x<w;x+=2){
    const r=lookup[hit[y*w+x]];
    if(r){r.x+=x;r.y+=y;r.count++}
  }
  const left=[],right=[];
  for(const r of entries){
    if(r.count<35)continue;
    const mx=r.x/r.count,my=r.y/r.count;
    let best=Infinity;
    for(let y=Math.max(0,Math.floor(my)-70);y<Math.min(h,my+70);y+=2){
      for(let x=Math.max(0,Math.floor(mx)-70);x<Math.min(w,mx+70);x+=2){
        const d=(x-mx)**2+(y-my)**2;
        if(hit[y*w+x]===r.id&&d<best){r.x=x;r.y=y;best=d}
      }
    }
    if(best===Infinity||r.x<k*175||r.x>w-k*175)continue;
    let side=r.x<w/2?left:right;
    if(!view&&Math.abs(r.x-w/2)<w*.09&&side.length>=2)side=side===left?right:left;
    if(side.length<(view?4:2))side.push(r);
  }
  ctx.save();ctx.font='600 '+Math.round(13*k)+'px system-ui';ctx.textBaseline='middle';
  for(const [side,s] of [[left,1],[right,-1]]){
    const tx=s===1 ? .055*w : .945*w;
    ctx.textAlign=s===1?'left':'right';
    side.sort((a,b)=>a.y-b.y);
    side.forEach(({x,y,label},i)=>{
      const ty=h*(.10+.76*(i+.5)/side.length);
      const start=tx+s*(ctx.measureText(label).width+8*k);
      if((x-start)*s<12*k)return;
      ctx.beginPath();ctx.moveTo(start,ty);ctx.lineTo(start+s*18*k,ty);ctx.lineTo(x,y);
      ctx.lineWidth=2.8*k;ctx.strokeStyle='#ffffffa8';ctx.stroke();
      ctx.lineWidth=.95*k;ctx.strokeStyle='#466665';ctx.stroke();
      ctx.beginPath();ctx.arc(x,y,3.4*k,0,Math.PI*2);
      ctx.fillStyle='#fff';ctx.fill();ctx.stroke();
      ctx.fillStyle='#153b3c';ctx.fillText(label,tx,ty);
    });
  }
  ctx.restore();
}
function render(){ $('#tip').hidden=true; if(!frame)frame=requestAnimationFrame(draw) }
function reset(){
  yaw=[.43,-1.1,.8,-1.22][view];pitch=[.2,.65,.23,.37][view];zoom=1;panX=panY=0;render();
}
[...$('#edition').children].forEach((b,i)=>b.onclick=()=>{edition=i;select('#edition',i);render()});
[...$('#views').children].forEach((b,i)=>b.onclick=()=>{view=i;select('#views',i);shells.checked=!i;reset()});
$('#reset').onclick=reset;shells.onchange=render;$('#labels').onchange=render;
$('#plus').onclick=()=>{zoom=Math.min(7,zoom*1.25);render()};
$('#minus').onclick=()=>{zoom=Math.max(.4,zoom/1.25);render()};
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);inspect(e);drag=e};
canvas.onpointerup=canvas.onpointercancel=()=>drag=null;
canvas.onpointerleave=()=>$('#tip').hidden=true;
canvas.onpointermove=e=>{
  if(drag){
    if(e.shiftKey){
      panX+=(e.clientX-drag.clientX)/canvas.clientWidth;
      panY+=(e.clientY-drag.clientY)/canvas.clientHeight;
      drag=e;render();return;
    }
    yaw+=(e.clientX-drag.clientX)*.009;
    pitch=Math.max(-1.57,Math.min(1.57,pitch+(e.clientY-drag.clientY)*.009));
    drag=e;render();return;
  }
  inspect(e);
};
function inspect(e){
  const x=Math.floor(e.offsetX*canvas.width/canvas.clientWidth),y=Math.floor(e.offsetY*canvas.height/canvas.clientHeight);
  const p=active?.[hit[y*canvas.width+x]-1];
  $('#tip').hidden=!p;if(p)$('#tip').textContent=p.name+(p.dimensions?' · '+p.dimensions:'');
};
canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.4,Math.min(7,zoom*Math.exp(-e.deltaY*.0015)));render()};
new ResizeObserver(()=>{
  const w=canvas.clientWidth,h=canvas.clientHeight,k=Math.min(2,Math.sqrt(2500000/(w*h)));
  canvas.width=Math.round(w*k);canvas.height=Math.round(h*k);render()
}).observe(canvas);
select('#edition',0);select('#views',0);reset();
</script></html>"""

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "input/archived.xml"
    refined = Path(sys.argv[2]) if len(sys.argv) > 2 else here / "rex75.xml"
    (here / "viewer.html").write_bytes(build(base, refined).encode())
