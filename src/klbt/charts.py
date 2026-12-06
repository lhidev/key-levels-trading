"""Stage 3 blind chart review page (Version A, build period 2015-2021, before the VIX/Mag 7 filter).

    python -m klbt.charts          # writes review/stage3_review.html and review/date_key.csv (gitignored)

Only information known at entry is embedded: daily bars completed before the confirmation's trade
date, 1H bars up to and including the confirmation bar, and the open of the entry minute (for the
entry, stop and 2R target lines). No later bars, no outcome, no dates. Prices are shown as points
relative to the zone top so the price level does not reveal the period.
"""
from __future__ import annotations

import csv
import json

import numpy as np
import pandas as pd

from klbt.config import ROOT, load_config, data_dir
from klbt.data.bars import point_in_time
from klbt.data.calendar import ET, nyse_schedule
from klbt.indicators import wilder_atr
from klbt.levels import ceil_tick, floor_tick, zone_table
from klbt.runlog import log_run, require_clean_tree
from klbt.signals import entry_window, prepare_hourly, run_version
from klbt.strategy import excluded_dates

OUT = ROOT / "review"
YEARS = range(2015, 2022)


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


def select(cands: pd.DataFrame, seed: int) -> list[int]:
    """2 per year 2015-2021, then 16 at random from the rest, then shuffled. Fixed seed."""
    rng = np.random.default_rng(seed)
    chosen = []
    for y in YEARS:
        pool = cands.index[cands["year"] == y].tolist()
        chosen += [pool[i] for i in sorted(rng.choice(len(pool), size=2, replace=False))]
    rest = [i for i in cands.index if i not in chosen]
    chosen += [rest[i] for i in sorted(rng.choice(len(rest), size=30 - len(chosen), replace=False))]
    return [chosen[i] for i in rng.permutation(len(chosen))]


def build_payload(cfg):
    cont = pd.read_parquet(data_dir(cfg) / "derived" / "nq_cont_1m.parquet")
    nyse = nyse_schedule("2012-06-01", "2024-12-31")
    _, h, d = point_in_time(cont, None)
    h = h.sort_values("end").reset_index(drop=True)          # same order run_version uses
    zones = zone_table(d, cfg["levels"])
    setups, _ = run_version("A", h, d, zones, cfg, excluded_dates(cfg))
    confirmed = [s for s in setups if s.status == "confirmed"]
    win = entry_window(confirmed, cfg, nyse)
    win["setup"] = confirmed
    win["trade_date"] = win["conf_end"].dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
    win["year"] = win["trade_date"].dt.year
    cands = win[win["in_window"] & win["year"].between(2015, 2021)].sort_values(["conf_end", "zone_bottom"])
    cands = cands.reset_index(drop=True)
    picks = select(cands, cfg["report"]["seed"])

    o, hi, lo, cl, atr1h, last_sl, last_sh = prepare_hourly(h, cfg["hourly"], cfg["version_a"]["swing_bars_each_side"])
    datr = wilder_atr(d["high_adj"].to_numpy(float), d["low_adj"].to_numpy(float), d["close_adj"].to_numpy(float),
                      cfg["levels"]["daily_atr_period"])
    d_dates = d["trade_date"].to_numpy("datetime64[ns]")
    mts = cont["ts"].to_numpy("datetime64[ns]")
    tick = cfg["contract"]["tick_size"]
    slip = cfg["costs"]["slippage_ticks_per_side"] * tick
    L = cfg["levels"]["pivot_lookback_sessions"]

    items, key, checks = [], [], []
    for n, ci in enumerate(picks, start=1):
        row = cands.loc[ci]
        s = row["setup"]
        z = s.zone
        dirn = s.direction
        ref = z.top
        # ---- daily: last 250 completed sessions before the confirmation's trade date
        t = int(np.searchsorted(d_dates, np.datetime64(row["trade_date"], "ns"), side="left")) - 1
        assert t == z.built_at, "zone must come from the last completed session"
        a = max(0, t - L + 1)
        dd = d.iloc[a:t + 1]
        dbars = [[r2(r.open_adj - ref), r2(r.high_adj - ref), r2(r.low_adj - ref), r2(r.close_adj - ref), "", False]
                 for r in dd.itertuples()]
        piv = []
        for p in z.pivot_idx:
            hp, lp = d["high_adj"].iloc[p], d["low_adj"].iloc[p]
            kind = "H" if z.bottom <= hp <= z.top else "L"
            piv.append(dict(i=p - a, y=r2((hp if kind == "H" else lp) - ref), kind=kind))
        # ---- 1H: ~60 bars ending at the confirmation bar
        ce = s.end_i
        h0 = max(0, ce - 59)
        hh = h.iloc[h0:ce + 1]
        hb = []
        prev_td = None
        for r in hh.itertuples():
            lab = r.hour_start.tz_convert(ET).strftime("%H:%M")
            hb.append([r2(r.open_adj - ref), r2(r.high_adj - ref), r2(r.low_adj - ref), r2(r.close_adj - ref), lab,
                       prev_td is not None and r.trade_date != prev_td])
            prev_td = r.trade_date
        swing_i = int(last_sl[s.sweep_i] if dirn == -1 else last_sh[s.sweep_i])
        # ---- entry (open of the first minute at/after the confirmation close), stop, 2R target
        j = int(np.searchsorted(mts, np.datetime64(s.conf_end.tz_convert("UTC").tz_localize(None), "ns"), side="left"))
        entry_open = float(cont["open_adj"].iloc[j])
        entry_gap_min = int((cont["ts"].iloc[j] - s.conf_end).total_seconds() // 60)
        fill = entry_open + dirn * slip
        skipped = dirn * (entry_open - s.stop) <= 0
        risk = dirn * (fill - s.stop)
        target = None if skipped else (ceil_tick(fill + 2 * risk, tick) if dirn == 1 else floor_tick(fill - 2 * risk, tick))
        items.append(dict(
            n=n, direction="long" if dirn == 1 else "short",
            daily=dict(bars=dbars, band=[r2(z.bottom - ref), 0.0], pivots=piv),
            hourly=dict(bars=hb, band=[r2(z.bottom - ref), 0.0],
                        sweep=s.sweep_i - h0, conf=ce - h0,
                        swing=swing_i - h0, swing_bars_before=max(0, h0 - swing_i),
                        swing_level=r2(s.swing_level - ref),
                        entry=r2(fill - ref), stop=r2(s.stop - ref), target=r2(target - ref) if target else None),
            info=dict(daily_atr=r2(datr[t]), hourly_atr=r2(atr1h[ce]), zone_width=r2(z.top - z.bottom),
                      n_pivots=z.n_pivots, entry_skipped=bool(skipped), entry_minute_delay=entry_gap_min,
                      risk_points=r2(risk)),
        ))
        key.append(dict(setup=n, confirmation_end_et=s.conf_end.tz_convert(ET).strftime("%Y-%m-%d %H:%M"),
                        trade_date=row["trade_date"].strftime("%Y-%m-%d"), direction=items[-1]["direction"],
                        zone_bottom_adj=z.bottom, zone_top_adj=z.top))
        checks.append(dict(n=n, s=s, h0=h0, ce=ce, t=t, a=a, j=j, ref=ref))
    return items, key, checks, dict(cont=cont, h=h, d=d, n_candidates=len(cands))


def main():
    require_clean_tree()
    cfg = load_config()
    items, key, checks, ctx = build_payload(cfg)
    OUT.mkdir(exist_ok=True)
    html = TEMPLATE.replace("__DATA__", json.dumps(items, separators=(",", ":")))
    (OUT / "stage3_review.html").write_text(html)
    with open(OUT / "date_key.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    log_run("charts-stage3-A", "2015-01-01..2021-12-31",
            dict(candidates=ctx["n_candidates"], selected=len(items), seed=cfg["report"]["seed"],
                 note="blind review page; filter not applied; no outcomes computed"))
    print(f"wrote review/stage3_review.html ({len(items)} setups from {ctx['n_candidates']} candidates)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stage 3 blind review: Version A</title>
<style>
:root{--bg:#fff;--fg:#1d1d1f;--muted:#666;--line:#ddd;--up:#2a7d4f;--down:#c0392b;--zone:rgba(255,170,0,.22);
--entry:#1f6feb;--stop:#c0392b;--target:#2a7d4f;--swing:#7b3fbf;--card:#f6f7f9}
@media (prefers-color-scheme:dark){:root{--bg:#121214;--fg:#eee;--muted:#aaa;--line:#333;--card:#1c1c20;--zone:rgba(255,170,0,.25)}}
*{box-sizing:border-box}body{margin:0;font:15px/1.4 -apple-system,system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--fg)}
header{padding:10px 14px;border-bottom:1px solid var(--line)}h1{font-size:17px;margin:0 0 4px}
.warn{background:#fff3cd;color:#5c4400;border-radius:8px;padding:8px 10px;font-size:13px;margin-top:6px}
main{padding:10px 12px 120px;max-width:820px;margin:0 auto}
.card{background:var(--card);border-radius:12px;padding:10px;margin-bottom:12px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.muted{color:var(--muted);font-size:13px}
canvas{width:100%;height:260px;display:block;touch-action:none;background:var(--bg);border-radius:8px}
.zb{display:flex;gap:6px;margin-top:6px}.zb button{flex:1}
button{font:inherit;padding:9px 10px;border-radius:9px;border:1px solid var(--line);background:var(--bg);color:var(--fg)}
.q{margin:10px 0;padding-top:8px;border-top:1px solid var(--line)}.q b{display:block;margin-bottom:6px}
.yn button{min-width:84px}.yn button.on.yes{background:#2a7d4f;color:#fff;border-color:#2a7d4f}
.yn button.on.no{background:#c0392b;color:#fff;border-color:#c0392b}
textarea{width:100%;font:inherit;margin-top:6px;border-radius:8px;border:1px solid var(--line);padding:6px;background:var(--bg);color:var(--fg)}
nav{position:fixed;left:0;right:0;bottom:0;background:var(--bg);border-top:1px solid var(--line);padding:8px 12px;display:flex;gap:8px;align-items:center}
nav button{flex:1;padding:12px}#pos{min-width:70px;text-align:center}
.legend span{display:inline-block;margin-right:10px;font-size:12px}.sw{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:4px}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid var(--line);padding:6px;text-align:left}
</style>
</head>
<body>
<header>
<h1>Stage 3 blind review: Version A (reversal)</h1>
<div class="muted">30 confirmed setups from the build period, chosen with a fixed random seed and shuffled. Dates are hidden.</div>
<div class="warn"><b>The VIX/Mag 7 filter is NOT applied.</b> These are confirmed setups in the entry window before the filter,
the position limit and the daily loss limit. Charts show only what was known at entry: the last bar is the confirmation bar.
No outcome is shown or included in this page.</div>
</header>
<main id="app"></main>
<nav><button id="back">&#8592; Back</button><span id="pos"></span><button id="next">Next &#8594;</button></nav>
<script>
const DATA=__DATA__;
const KEY="klbt_stage3_review_v1";
const QS=[["A","Would I have drawn this level?"],["B","Is this a real sweep of the level?"],["C","Is this a real structure shift?"]];
let store={idx:0,ans:{}},canStore=true;
try{const s=localStorage.getItem(KEY);if(s)store=JSON.parse(s);localStorage.setItem(KEY+"_t","1");}catch(e){canStore=false;}
function save(){if(!canStore)return;try{localStorage.setItem(KEY,JSON.stringify(store));}catch(e){canStore=false;}}
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt=v=>(v>0?"+":"")+(Math.round(v*100)/100);

function Chart(cv,spec){
  const st={i0:0,i1:spec.bars.length};const ptrs=new Map();let pinch=null;
  function draw(){
    const dpr=window.devicePixelRatio||1,W=cv.clientWidth,H=cv.clientHeight;cv.width=W*dpr;cv.height=H*dpr;
    const g=cv.getContext("2d");g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,W,H);
    const R=52,T=8,B=20,pw=W-R-4,ph=H-T-B,n=st.i1-st.i0;
    let ys=[spec.band[0],spec.band[1]];
    for(let i=st.i0;i<st.i1;i++){ys.push(spec.bars[i][1],spec.bars[i][2]);}
    (spec.lines||[]).forEach(l=>{if(l.y!=null)ys.push(l.y)});
    let y0=Math.min(...ys),y1=Math.max(...ys);const pad=(y1-y0)*.06||1;y0-=pad;y1+=pad;
    const Y=v=>T+(y1-v)/(y1-y0)*ph,bw=pw/n,X=i=>4+(i-st.i0+.5)*bw;
    g.fillStyle=css("--zone");g.fillRect(4,Y(spec.band[1]),pw,Math.max(1,Y(spec.band[0])-Y(spec.band[1])));
    g.save();g.strokeStyle="rgba(230,140,0,.9)";g.lineWidth=1;g.strokeRect(4,Y(spec.band[1]),pw,Math.max(1,Y(spec.band[0])-Y(spec.band[1])));g.restore();
    g.font="11px system-ui";g.fillStyle=css("--muted");g.strokeStyle=css("--line");g.lineWidth=1;
    const step=(y1-y0)/5;for(let k=0;k<=5;k++){const v=y0+k*step;g.beginPath();g.moveTo(4,Y(v));g.lineTo(4+pw,Y(v));g.stroke();g.fillText(fmt(v),pw+8,Y(v)+4);}
    const every=Math.max(1,Math.ceil(n/6));
    for(let i=st.i0;i<st.i1;i++){const b=spec.bars[i];
      if(b[5]){g.save();g.setLineDash([3,3]);g.strokeStyle=css("--muted");g.beginPath();g.moveTo(X(i)-bw/2,T);g.lineTo(X(i)-bw/2,T+ph);g.stroke();g.restore();}
      if(b[4]&&(i-st.i0)%every===0&&X(i)-14>=0&&X(i)+16<=W-R+20){g.fillStyle=css("--muted");g.fillText(b[4],X(i)-14,H-5);}
      const up=b[3]>=b[0],col=up?css("--up"):css("--down");g.strokeStyle=col;g.fillStyle=col;
      g.beginPath();g.moveTo(X(i),Y(b[1]));g.lineTo(X(i),Y(b[2]));g.stroke();
      const top=Y(Math.max(b[0],b[3])),h=Math.max(1,Math.abs(Y(b[0])-Y(b[3]))),w=Math.max(1,bw*.65);
      if(up){g.strokeRect(X(i)-w/2,top,w,h);}else{g.fillRect(X(i)-w/2,top,w,h);}
    }
    const ls=(spec.lines||[]).filter(l=>l.y!=null).sort((p,q)=>Y(p.y)-Y(q.y));let lastY=-1e9;
    ls.forEach(l=>{g.save();g.strokeStyle=l.color;g.lineWidth=1.5;if(l.dash)g.setLineDash(l.dash);
      g.beginPath();g.moveTo(4,Y(l.y));g.lineTo(4+pw,Y(l.y));g.stroke();g.restore();
      let ty=Y(l.y)-3;if(ty-lastY<12)ty=lastY+12;lastY=ty;g.fillStyle=l.color;g.font="bold 11px system-ui";g.fillText(l.label,6,ty);g.font="11px system-ui";});
    (spec.marks||[]).forEach(m=>{if(m.i<st.i0||m.i>=st.i1)return;const x=X(m.i),y=Y(m.y);g.fillStyle=m.color;g.beginPath();
      const s=6,dn=m.above;if(dn){g.moveTo(x,y-3);g.lineTo(x-s,y-3-s*1.6);g.lineTo(x+s,y-3-s*1.6);}else{g.moveTo(x,y+3);g.lineTo(x-s,y+3+s*1.6);g.lineTo(x+s,y+3+s*1.6);}
      g.fill();if(m.label){g.font="bold 11px system-ui";g.fillText(m.label,x-4,dn?y-14-s:y+16+s);g.font="11px system-ui";}});
  }
  function clamp(){const n=spec.bars.length;let w=Math.max(10,Math.min(n,st.i1-st.i0));if(st.i0<0)st.i0=0;st.i1=st.i0+w;if(st.i1>n){st.i1=n;st.i0=n-w;}}
  function zoom(f,cx){if(cx==null)cx=1;const w=st.i1-st.i0,c=st.i0+cx*w,nw=Math.round(w*f);st.i0=Math.round(c-cx*nw);st.i1=st.i0+nw;clamp();draw();}
  function pan(k){st.i0+=k;st.i1+=k;clamp();draw();}
  cv.addEventListener("pointerdown",e=>{cv.setPointerCapture(e.pointerId);ptrs.set(e.pointerId,{x:e.clientX});if(ptrs.size===2){const p=[...ptrs.values()];pinch={d:Math.abs(p[0].x-p[1].x),i0:st.i0,i1:st.i1};}});
  cv.addEventListener("pointermove",e=>{if(!ptrs.has(e.pointerId))return;const prev=ptrs.get(e.pointerId);
    if(ptrs.size===1){const bw=(cv.clientWidth-56)/(st.i1-st.i0);const k=Math.round((prev.x-e.clientX)/bw);if(k){pan(k);ptrs.set(e.pointerId,{x:e.clientX});}}
    else{ptrs.set(e.pointerId,{x:e.clientX});const p=[...ptrs.values()],dd=Math.abs(p[0].x-p[1].x);if(pinch&&dd>10){const w0=pinch.i1-pinch.i0,nw=Math.round(w0*pinch.d/dd),c=(pinch.i0+pinch.i1)/2;st.i0=Math.round(c-nw/2);st.i1=st.i0+nw;clamp();draw();}}});
  const up=e=>{ptrs.delete(e.pointerId);if(ptrs.size<2)pinch=null;};cv.addEventListener("pointerup",up);cv.addEventListener("pointercancel",up);
  cv.addEventListener("wheel",e=>{e.preventDefault();const r=cv.getBoundingClientRect();zoom(e.deltaY>0?1.2:1/1.2,(e.clientX-r.left)/r.width);},{passive:false});
  window.addEventListener("resize",draw);
  return {draw,zoom,pan,reset:()=>{st.i0=0;st.i1=spec.bars.length;draw();}};
}
function zoomBar(ch){const d=document.createElement("div");d.className="zb";
  [["−",()=>ch.zoom(1.4)],["+",()=>ch.zoom(1/1.4)],["◀",()=>ch.pan(-10)],["▶",()=>ch.pan(10)],["Reset",()=>ch.reset()]].forEach(([t,f])=>{const b=document.createElement("button");b.textContent=t;b.onclick=f;d.appendChild(b);});return d;}

function renderSetup(k){
  const it=DATA[k],app=document.getElementById("app");app.innerHTML="";
  const short=it.direction==="short",hrs=it.hourly,inf=it.info;
  const head=document.createElement("div");head.className="card";
  head.innerHTML=`<div class="row"><b style="font-size:18px">Setup ${it.n} of ${DATA.length}</b><span>· ${it.direction.toUpperCase()} reversal</span></div>
  <div class="muted">Prices are points relative to the zone top (0). Zone width ${inf.zone_width} pts from ${inf.n_pivots} pivots · daily ATR(14) ${inf.daily_atr} · 1H ATR(14) ${inf.hourly_atr}
  ${inf.entry_skipped?"<br><b>Entry open was at/beyond the stop: this setup would be skipped at entry.</b>":""}</div>`;
  app.appendChild(head);
  const c1=document.createElement("div");c1.className="card";c1.innerHTML=`<b>Daily: last ${it.daily.bars.length} completed sessions</b>
  <div class="legend muted"><span><i class="sw" style="background:var(--zone);height:8px"></i>zone</span><span>▲▼ pivots that formed the zone</span></div>`;
  const cv1=document.createElement("canvas");c1.appendChild(cv1);app.appendChild(c1);
  const pm=it.daily.pivots.map(p=>({i:p.i,y:p.y,color:css("--swing"),above:p.kind==="H",label:""}));
  const ch1=Chart(cv1,{bars:it.daily.bars,band:it.daily.band,marks:pm});c1.appendChild(zoomBar(ch1));
  const c2=document.createElement("div");c2.className="card";
  c2.innerHTML=`<b>1H: ${hrs.bars.length} bars ending at the confirmation bar</b>
  <div class="legend muted"><span>S = sweep bar</span><span>C = confirmation bar</span><span>W = swing bar</span>
  <span><i class="sw" style="background:var(--swing)"></i>swing level</span><span><i class="sw" style="background:var(--entry)"></i>entry</span>
  <span><i class="sw" style="background:var(--stop)"></i>stop</span><span><i class="sw" style="background:var(--target)"></i>2R target</span>
  <span>dashed verticals = new trade date (18:00 ET)</span><span>+/− zoom toward the latest bar; drag or pinch the chart</span></div>
  ${hrs.swing_bars_before>0?`<div class="muted">Swing bar is ${hrs.swing_bars_before} bars before this window (its level is drawn).</div>`:""}
  <div class="muted">Entry = next 1-minute open after the confirmation close${inf.entry_minute_delay>0?` (${inf.entry_minute_delay} min later)`:""}, incl. 2 ticks slippage. Risk ${inf.risk_points} pts.</div>`;
  const cv2=document.createElement("canvas");cv2.style.height="300px";c2.appendChild(cv2);app.appendChild(c2);
  const b=hrs.bars,mk=[{i:hrs.sweep,y:short?b[hrs.sweep][1]:b[hrs.sweep][2],color:"#e67e22",above:short,label:"S"},
    {i:hrs.conf,y:short?b[hrs.conf][2]:b[hrs.conf][1],color:css("--entry"),above:!short,label:"C"}];
  if(hrs.swing>=0)mk.push({i:hrs.swing,y:short?b[hrs.swing][2]:b[hrs.swing][1],color:css("--swing"),above:!short,label:"W"});
  const ch2=Chart(cv2,{bars:b,band:hrs.band,marks:mk,lines:[
    {y:hrs.swing_level,color:css("--swing"),label:"swing level",dash:[5,4]},{y:hrs.entry,color:css("--entry"),label:"entry"},
    {y:hrs.stop,color:css("--stop"),label:"stop"},{y:hrs.target,color:css("--target"),label:"2R target"}]});
  c2.appendChild(zoomBar(ch2));
  const qa=document.createElement("div");qa.className="card";const a=store.ans[it.n]||(store.ans[it.n]={});
  QS.forEach(([q,txt])=>{const d=document.createElement("div");d.className="q";d.innerHTML=`<b>${q}. ${txt}</b>`;
    const yn=document.createElement("div");yn.className="yn row";
    [["yes","Yes"],["no","No"]].forEach(([v,l])=>{const bt=document.createElement("button");bt.textContent=l;bt.className=v+(a[q]===v?" on":"");
      bt.onclick=()=>{a[q]=a[q]===v?undefined:v;save();renderSetup(k);};yn.appendChild(bt);});
    d.appendChild(yn);const ta=document.createElement("textarea");ta.rows=2;ta.placeholder="Optional note";ta.value=a["n"+q]||"";
    ta.oninput=()=>{a["n"+q]=ta.value;save();};d.appendChild(ta);qa.appendChild(d);});
  if(!canStore){const w=document.createElement("div");w.className="warn";w.textContent="This browser is not saving answers. Use Copy results before closing.";qa.appendChild(w);}
  app.appendChild(qa);
  requestAnimationFrame(()=>{ch1.draw();ch2.draw();});
}
function resultsText(){
  const L=["Stage 3 blind review, Version A (VIX/Mag 7 filter NOT applied)",""];const tot={};QS.forEach(([q])=>tot[q]={yes:0,no:0,blank:0});
  DATA.forEach(it=>{const a=store.ans[it.n]||{};const parts=QS.map(([q])=>{const v=a[q]||"blank";tot[q][v]++;return `${q}=${v==="blank"?"-":v}`;});
    let line=`Setup ${it.n} (${it.direction}): ${parts.join(" ")}`;QS.forEach(([q])=>{if(a["n"+q])line+=` | ${q} note: ${a["n"+q].replace(/\s+/g," ")}`;});L.push(line);});
  L.push("","Totals:");QS.forEach(([q,t])=>L.push(`${q} (${t}) Yes ${tot[q].yes} / No ${tot[q].no} / unanswered ${tot[q].blank}`));
  L.push("Review rule: A needs at least 24 of 30 Yes. B and C are for finding bugs or rule mismatches.");
  return {text:L.join("\n"),tot};
}
function renderSummary(){
  const app=document.getElementById("app"),r=resultsText();
  app.innerHTML=`<div class="card"><b style="font-size:18px">Results</b><table><tr><th></th><th>Yes</th><th>No</th><th>Unanswered</th></tr>
  ${QS.map(([q,t])=>`<tr><td>${q}. ${t}</td><td>${r.tot[q].yes}</td><td>${r.tot[q].no}</td><td>${r.tot[q].blank}</td></tr>`).join("")}</table>
  <p class="muted">Review rule (fixed): A needs at least 24 of 30 Yes. B and C are for finding bugs or rule mismatches.</p>
  <button id="copy" style="width:100%">Copy results</button><textarea id="rt" rows="12" readonly></textarea></div>`;
  const ta=document.getElementById("rt");ta.value=r.text;
  document.getElementById("copy").onclick=async()=>{try{await navigator.clipboard.writeText(r.text);}catch(e){ta.select();document.execCommand("copy");}
    document.getElementById("copy").textContent="Copied";};
}
function go(i){store.idx=Math.max(0,Math.min(DATA.length,i));save();
  document.getElementById("pos").textContent=store.idx<DATA.length?`${store.idx+1} / ${DATA.length}`:"Results";
  document.getElementById("back").disabled=store.idx===0;document.getElementById("next").disabled=store.idx===DATA.length;
  document.getElementById("next").innerHTML=store.idx===DATA.length-1?"Results &#8594;":"Next &#8594;";
  store.idx<DATA.length?renderSetup(store.idx):renderSummary();window.scrollTo(0,0);}
document.getElementById("back").onclick=()=>go(store.idx-1);document.getElementById("next").onclick=()=>go(store.idx+1);
go(store.idx||0);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
