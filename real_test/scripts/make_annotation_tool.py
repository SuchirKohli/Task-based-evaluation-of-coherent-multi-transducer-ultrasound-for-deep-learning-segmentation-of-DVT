"""Build a self-contained HTML tracing tool for the real CFV frames (no model output shown).

Frames are the ones real_infer.py selected, already resampled onto the simulation grid
(256 x 256, depth 8-52 mm, +-26 mm), so traced polygons map 1:1 onto predictions.
40 frames: the first 20 are balanced (10 DVT / 10 no DVT) and form the minimum set.

    python make_annotation_tool.py --res ../results/baseline --out ../annotation
Then open ../annotation/trace_vessels.html in a browser, trace, press "Export JSON" and save
the file as ../annotation/traces.json. Convert with traces_to_masks.py.
"""
import argparse
import base64
import csv
import io
import json
import os

import numpy as np
from PIL import Image

W_PX, H_PX = 676, 572           # display size: 52 mm x 44 mm at 13 px/mm
SEED = 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(a.res, "real_per_video.csv"))))
    z = np.load(os.path.join(a.res, "real_preds.npz"))
    grey, inside = z["grey"].astype(np.float32), z["inside"]
    y = np.array([int(r["thrombosis"]) for r in rows])
    rng = np.random.default_rng(SEED)
    pos, neg = rng.permutation(np.where(y == 1)[0]), rng.permutation(np.where(y == 0)[0])
    half = a.n // 2
    first = rng.permutation(np.r_[pos[:10], neg[:10]])
    rest = rng.permutation(np.r_[pos[10:half], neg[10:half]])
    order = [int(i) for i in np.r_[first, rest]]

    items = []
    for k, i in enumerate(order):
        g = np.where(inside[i], grey[i], 0).clip(0, 255).astype(np.uint8)
        im = Image.fromarray(g).resize((W_PX, H_PX), Image.BICUBIC)
        buf = io.BytesIO(); im.save(buf, "PNG")
        items.append({"key": f"{k + 1:02d}", "idx": i, "subject": rows[i]["subject"],
                      "png": base64.b64encode(buf.getvalue()).decode()})
    manifest = [{"key": it["key"], "idx": it["idx"], "subject": it["subject"],
                 "thrombosis": int(rows[it["idx"]]["thrombosis"]), "limb": rows[it["idx"]]["limb"],
                 "in_minimum_set": k < 20} for k, it in enumerate(items)]
    json.dump({"grid": [256, 256], "display": [W_PX, H_PX], "frames": manifest},
              open(os.path.join(a.out, "annotation_manifest.json"), "w"), indent=1)
    data = json.dumps([{"key": it["key"], "png": it["png"]} for it in items])
    html = HTML.replace("__DATA__", data).replace("__W__", str(W_PX)).replace("__H__", str(H_PX))
    open(os.path.join(a.out, "trace_vessels.html"), "w").write(html)
    print("wrote", os.path.join(a.out, "trace_vessels.html"), len(items), "frames")


HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Trace femoral vessels</title>
<style>
 body{font-family:system-ui,sans-serif;margin:12px;background:#f4f4f2;color:#222}
 #wrap{display:flex;gap:16px;align-items:flex-start}
 canvas{background:#000;cursor:crosshair;border:1px solid #888}
 .panel{max-width:360px;font-size:14px;line-height:1.4}
 button{font-size:14px;margin:2px;padding:4px 8px}
 .cls{border:2px solid transparent}.cls.on{border-color:#111;font-weight:600}
 kbd{background:#ddd;border-radius:3px;padding:0 4px}
 #status{font-weight:600}
</style></head><body>
<div id="wrap">
<div><div id="status"></div><canvas id="c" width="__W__" height="__H__"></canvas>
<div>Brightness <input id="gain" type="range" min="0.5" max="2.5" step="0.05" value="1"> &nbsp;
<button id="prev">&larr; Prev (P)</button><button id="next">Next (N) &rarr;</button>
<button id="export">Export JSON</button></div></div>
<div class="panel">
<b>What to trace</b> (transverse groin view, 52 mm wide, 8&ndash;52 mm deep):<br>
&bull; <b>Vein</b>: the outer boundary of the common femoral vein lumen, <i>including any clot inside it</i>
 (and the great saphenous vein if it joins in this frame).<br>
&bull; <b>Artery</b>: the common femoral artery lumen (or both branches if it has already split).<br>
&bull; <b>Clot</b> (optional): only if you can clearly see echogenic material inside the vein.<br>
Trace what you would draw without knowing the diagnosis. Skip vessels you cannot see.<br><br>
<b>Class</b>:
<button class="cls" data-c="vein" style="background:#9cc3ff">Vein (V)</button>
<button class="cls" data-c="artery" style="background:#ff9c9c">Artery (A)</button>
<button class="cls" data-c="clot" style="background:#ffe27a">Clot (C)</button><br><br>
<b>Drawing</b>: click to add points; <kbd>Enter</kbd> or double-click closes the outline;
<kbd>Backspace</kbd> removes the last point; <kbd>Z</kbd> deletes the last outline on this frame.<br><br>
<label><input type="checkbox" id="f_none"> No vessel identifiable in this frame</label><br>
<label><input type="checkbox" id="f_av"> Unsure which vessel is the artery / vein</label><br>
<label><input type="checkbox" id="f_poor"> Poor image quality</label><br><br>
Frames 1&ndash;20 are the minimum set; 21&ndash;40 are used for the fine-tuning fix.
Work is saved in this browser automatically. When done, click <b>Export JSON</b> and save the file as
<code>traces.json</code> in the <code>annotation</code> folder.
<div id="prog" style="margin-top:10px"></div>
</div></div>
<script>
const DATA = __DATA__;
const KEY = "dlmi_traces_v1";
let S = JSON.parse(localStorage.getItem(KEY) || "{}");
let i = 0, cls = "vein", cur = [];
const COL = {vein:"#3a7bff", artery:"#ff3a3a", clot:"#ffd400"};
const cv = document.getElementById("c"), ctx = cv.getContext("2d");
const imgs = DATA.map(d => { const im = new Image(); im.src = "data:image/png;base64," + d.png; return im; });
function st(){ const k = DATA[i].key; S[k] = S[k] || {polys:[], flags:{}}; return S[k]; }
function save(){ localStorage.setItem(KEY, JSON.stringify(S)); prog(); }
function prog(){ let done = DATA.filter(d => S[d.key] && (S[d.key].polys.length || S[d.key].flags.none)).length;
  document.getElementById("prog").textContent = `Traced: ${done} / ${DATA.length} frames`; }
function draw(){
  const g = +document.getElementById("gain").value;
  ctx.filter = `brightness(${g})`; ctx.drawImage(imgs[i], 0, 0); ctx.filter = "none";
  for (const p of st().polys) poly(p.pts, COL[p.cls], true);
  if (cur.length) poly(cur, COL[cls], false);
  const s = st();
  document.getElementById("status").textContent = `Frame ${DATA[i].key} of ${DATA.length}` + (i < 20 ? "  (minimum set)" : "");
  for (const f of ["none","av","poor"]) document.getElementById("f_"+f).checked = !!s.flags[f];
}
function poly(pts, col, closed){
  ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
  pts.forEach((p,k) => k ? ctx.lineTo(p[0],p[1]) : ctx.moveTo(p[0],p[1]));
  if (closed) { ctx.closePath(); ctx.fillStyle = col + "33"; ctx.fill(); }
  ctx.stroke(); for (const p of pts) { ctx.fillStyle = col; ctx.fillRect(p[0]-2,p[1]-2,4,4); }
}
function close(){ if (cur.length >= 3) { st().polys.push({cls, pts:cur}); save(); } cur = []; draw(); }
function setCls(c){ cls = c; document.querySelectorAll(".cls").forEach(b => b.classList.toggle("on", b.dataset.c === c)); draw(); }
function go(d){ if (cur.length) close(); i = Math.max(0, Math.min(DATA.length-1, i+d)); draw(); }
cv.addEventListener("click", e => { const r = cv.getBoundingClientRect();
  cur.push([Math.round((e.clientX-r.left)*cv.width/r.width), Math.round((e.clientY-r.top)*cv.height/r.height)]); draw(); });
cv.addEventListener("dblclick", e => { cur.pop(); close(); });
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if (k === "enter") close(); else if (k === "backspace") { e.preventDefault(); cur.pop(); draw(); }
  else if (k === "z") { st().polys.pop(); save(); draw(); }
  else if (k === "v") setCls("vein"); else if (k === "a") setCls("artery"); else if (k === "c") setCls("clot");
  else if (k === "n") go(1); else if (k === "p") go(-1);
});
document.querySelectorAll(".cls").forEach(b => b.onclick = () => setCls(b.dataset.c));
for (const f of ["none","av","poor"]) document.getElementById("f_"+f).onchange = e => { st().flags[f] = e.target.checked; save(); };
document.getElementById("gain").oninput = draw;
document.getElementById("prev").onclick = () => go(-1); document.getElementById("next").onclick = () => go(1);
document.getElementById("export").onclick = () => {
  const blob = new Blob([JSON.stringify({display:[__W__, __H__], traces:S}, null, 1)], {type:"application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "traces.json"; a.click(); };
imgs[0].onload = draw; setCls("vein"); prog();
</script></body></html>
"""

if __name__ == "__main__":
    main()
