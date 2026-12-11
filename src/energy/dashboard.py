"""Build a single-file interactive dashboard: reports/dashboard.html (works on GitHub Pages)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .data import TARGETS, load_panel

REPORT_DIR = Path("reports")
LABELS = {"electricity_generation": "Electricity generation", "co2": "CO₂ emissions",
          "renewables_share_elec": "Renewables share of electricity"}

TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Africa Energy & CO₂ Forecasts to 2030</title>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>
<style>
 body{margin:0;font-family:system-ui,-apple-system,Segoe UI,sans-serif;background:#f7f5f0;color:#1b263b}
 header{padding:28px 32px 8px} h1{margin:0;font-size:1.7rem} p.sub{color:#5c677d;margin:6px 0 0}
 .controls{display:flex;gap:12px;flex-wrap:wrap;padding:16px 32px}
 select{font:inherit;padding:8px 10px;border-radius:8px;border:1px solid #c9c3b5;background:#fff}
 .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;padding:0 32px}
 .card{background:#fff;border-radius:12px;padding:14px 16px;box-shadow:0 1px 2px #0001}
 .card .k{font-size:.8rem;color:#5c677d;text-transform:uppercase;letter-spacing:.04em}
 .card .v{font-size:1.5rem;font-weight:700;margin-top:4px}
 #chart{height:470px;margin:12px 32px;background:#fff;border-radius:12px}
 footer{padding:8px 32px 28px;color:#5c677d;font-size:.85rem}
</style></head><body>
<header><h1>Africa Energy & CO₂ Forecasts to 2030</h1>
<p class="sub">54 countries · Our World in Data · forecasts chosen by rolling-origin backtest ·
shaded band = 80% interval from historical forecast errors</p></header>
<div class="controls"><select id="country"></select><select id="target"></select></div>
<div class="cards" id="cards"></div>
<div id="chart"></div>
<footer>Built with Python, statsmodels, LightGBM & Plotly ·
<a href="https://github.com/Calvin-Gacheru/africa-energy-forecast">source code</a></footer>
<script>
const DATA = __DATA__;
const cSel = document.getElementById("country"), tSel = document.getElementById("target");
Object.entries(DATA.countries).sort((a,b)=>a[1].localeCompare(b[1]))
  .forEach(([iso,name]) => cSel.add(new Option(name, iso)));
Object.entries(DATA.targets).forEach(([k,v]) => tSel.add(new Option(v.label, k)));
cSel.value = "KEN";
const fmt = (x) => x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2);
function draw(){
  const iso = cSel.value, t = tSel.value, meta = DATA.targets[t];
  const h = DATA.history[t][iso] || {year:[],value:[]}, f = DATA.forecast[t][iso];
  const traces = [{x:h.year, y:h.value, name:"history", mode:"lines+markers",
                   line:{color:"#1b263b"}, marker:{size:5}}];
  if (f){
    const ly = h.year[h.year.length-1], lv = h.value[h.value.length-1];
    traces.push({x:[ly,...f.year,...f.year.slice().reverse(),ly], y:[lv,...f.upper,...f.lower.slice().reverse(),lv],
                 mode:"lines", fill:"toself", fillcolor:"rgba(231,111,81,.18)", line:{width:0}, name:"80% interval", hoverinfo:"skip"});
    traces.push({x:[ly,...f.year], y:[lv,...f.forecast], name:"forecast ("+meta.model+")",
                 mode:"lines+markers", line:{color:"#e76f51", dash:"dash"}, marker:{size:5}});
  }
  Plotly.react("chart", traces, {margin:{t:30,r:20,l:60,b:40}, yaxis:{title:meta.unit, rangemode:"tozero"},
    legend:{orientation:"h", y:1.08}, paper_bgcolor:"#fff", plot_bgcolor:"#fff", hovermode:"x unified"},
    {displayModeBar:false, responsive:true});
  const last = h.value[h.value.length-1], end = f ? f.forecast[f.forecast.length-1] : null;
  const cards = [["Latest ("+h.year[h.year.length-1]+")", fmt(last)+" "+meta.unit],
                 ["Forecast 2030", end===null ? "–" : fmt(end)+" "+meta.unit],
                 ["Change to 2030", end===null ? "–" : (t==="renewables_share_elec"
                   ? ((end-last)>=0?"+":"")+(end-last).toFixed(1)+" pts" : ((end/last-1)*100).toFixed(0)+"%")],
                 ["Model (backtest winner)", meta.model]];
  document.getElementById("cards").innerHTML = cards.map(([k,v]) =>
    `<div class="card"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");
}
cSel.onchange = tSel.onchange = draw; draw();
</script></body></html>
"""


def main() -> None:
    panel = load_panel()
    fc = pd.read_csv(REPORT_DIR / "forecasts_2030.csv")
    best = json.loads((REPORT_DIR / "backtest.json").read_text())["best_model"]
    data = {
        "countries": panel.drop_duplicates("iso_code").set_index("iso_code").country.to_dict(),
        "targets": {t: {"label": LABELS[t], "unit": unit, "model": best[t]}
                    for t, (_, _, unit, _) in TARGETS.items()},
        "history": {t: {iso: {"year": g.year.tolist(), "value": g.value.round(3).tolist()}
                        for iso, g in panel[panel.target == t].groupby("iso_code")}
                    for t in TARGETS},
        "forecast": {t: {iso: {k: g[k].round(3).tolist() if k != "year" else g[k].tolist()
                               for k in ("year", "forecast", "lower", "upper")}
                         for iso, g in fc[fc.target == t].groupby("iso_code")}
                     for t in TARGETS},
    }
    html = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "dashboard.html").write_text(html, encoding="utf-8")
    print(f"wrote {REPORT_DIR / 'dashboard.html'} ({len(html) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
