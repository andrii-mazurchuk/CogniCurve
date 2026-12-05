"""
CogniCurve — HTML Presentation Generator
Reads real CSVs, embeds computed data, outputs presentation.html
"""
import pandas as pd
import numpy as np
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

BASE = Path(__file__).parent.parent / 'data'
OUT  = Path(__file__).parent.parent / 'presentation.html'

# ═══════════════════════════════════════════════════════════════════
#  DATA COMPUTATION
# ═══════════════════════════════════════════════════════════════════

print("Loading CSVs...")
A = pd.read_csv(BASE / 'cognitive_load_analytical.csv')
P = pd.read_csv(BASE / 'cognitive_load_predicted.csv')
print(f"  analytical: {len(A):,} rows | predicted: {len(P):,} rows")

# ── Band distribution ──────────────────────────────────────────────
lec_band = A.groupby(['lecture_id','band']).size().reset_index(name='n')
band_lec_counts = lec_band.groupby('band').size().to_dict()
band_row_counts  = A.groupby('band').size().to_dict()

band_order = ['LOW','MEDIUM','HIGH']
band_lec  = [band_lec_counts.get(b, 0) for b in band_order]
band_rows = [int(band_row_counts.get(b, 0)) for b in band_order]

total_lectures = int(A['lecture_id'].nunique())
total_rows     = len(A)

print(f"  Lectures: LOW={band_lec[0]}, MED={band_lec[1]}, HIGH={band_lec[2]} → total={total_lectures}")

# ── Pearson correlations (actual data) ────────────────────────────
corr_features = {
    'insula_activation_z':  'Insula',
    'broca_activation_z':   'Broca',
    'dlPFC_activation_z':   'dlPFC',
    'mPFC_z':               'mPFC',
    'dmn_activation_z':     'DMN',
    'nlp_windowed':         'NLP (FK grade)',
    'global_activation_z':  'Global',
    'stg_activation_z':     'STG',
    'second_normalized':    'Pozycja',
}
corrs = {}
for col, label in corr_features.items():
    if col in A.columns:
        corrs[label] = round(float(A[col].corr(A['multimodal_label'])), 4)
sorted_corrs = dict(sorted(corrs.items(), key=lambda x: x[1]))
print(f"  Correlations: {sorted_corrs}")

# ── Arc demo — pick 3 lectures (1 per band) ───────────────────────
lec_stats = A.groupby(['lecture_id','band']).agg(
    n=('second','count'),
    dur=('duration_s','first')
).reset_index()

def pick(band, target_minutes=25):
    cands = lec_stats[lec_stats['band'] == band].copy()
    cands['score'] = (cands['dur'] / 60 - target_minutes).abs()
    return cands.nsmallest(1, 'score').iloc[0]['lecture_id']

lec_high = pick('HIGH', 50)
lec_med  = pick('MEDIUM', 25)
lec_low  = pick('LOW', 14)
print(f"  Arc lectures: HIGH={lec_high}, MED={lec_med}, LOW={lec_low}")

def arc_series(lec_id, smooth_sec=90):
    df = A[A['lecture_id'] == lec_id].sort_values('second').copy()
    df['smooth'] = df['multimodal_label'].rolling(smooth_sec, center=True, min_periods=1).mean()
    df['minute'] = df['second'] / 60
    step = max(1, len(df) // 150)
    sub = df.iloc[::step]
    return {
        'x': [round(float(v), 2) for v in sub['minute']],
        'y': [round(float(v), 4) for v in sub['smooth']],
        'band': df['band'].iloc[0],
        'dur_min': round(float(df['minute'].max()), 1),
    }

arc_h = arc_series(lec_high)
arc_m = arc_series(lec_med)
arc_l = arc_series(lec_low)
print(f"  Arc durations: HIGH={arc_h['dur_min']} min, MED={arc_m['dur_min']} min, LOW={arc_l['dur_min']} min")

# ── Scatter (actual vs predicted, sampled) ────────────────────────
sp = P[['multimodal_label','prediction']].dropna()
sp = sp.sample(min(1200, len(sp)), random_state=42)
scatter = [
    {'x': round(float(r['multimodal_label']), 4),
     'y': round(float(r['prediction']), 4)}
    for _, r in sp.iterrows()
]
print(f"  Scatter: {len(scatter)} points")

# ── SHAP importance (from model, documented) ───────────────────────
shap_labels  = ['Insula','Broca','dlPFC','mPFC','Pozycja','DMN','NLP (FK)','Global','STG']
shap_values  = [16, 13, 12, 12, 12, 11, 10, 8, 7]
# Two clusters
shap_cluster = ['effort','lang','lang','effort','meta','effort','lang','effort','lang']
# effort = salience network; lang = language/processing; meta = temporal

# ── Session R² history ────────────────────────────────────────────
sessions = {
    'labels': ['SESSION1','SESSION2','SESSION3','SESSION4','SESSION5'],
    'rf':     [1.000, 0.371, 0.818, -0.15, 0.285],
    'gbt':    [None,  None,  0.644, -0.08, 0.192],
    'ridge':  [0.371, 0.013, 0.013, -0.02, 0.004],
    'problems': [
        'Przeciek danych\n(wiersze → wykłady)',
        'Podział\nniedoskonały',
        'duration_s\nproxy pasma',
        'Za mały\nzbiór testowy',
        '✓ Wynik finalny'
    ]
}

# ── Final data package ────────────────────────────────────────────
DATA = {
    'band_lec':      band_lec,
    'band_rows':     band_rows,
    'total_lectures': total_lectures,
    'total_rows':    total_rows,
    'sorted_corrs':  sorted_corrs,
    'arc_high':      arc_h,
    'arc_med':       arc_m,
    'arc_low':       arc_l,
    'scatter':       scatter,
    'shap_labels':   shap_labels,
    'shap_values':   shap_values,
    'shap_cluster':  shap_cluster,
    'sessions':      sessions,
}

DATA_JSON = json.dumps(DATA, ensure_ascii=False)
print("Data computation complete.\n")


# ═══════════════════════════════════════════════════════════════════
#  HTML GENERATION
# ═══════════════════════════════════════════════════════════════════

HTML = f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CogniCurve — Predykcja złożoności poznawczej wykładów</title>
<style>
/* ── Reset & base ─────────────────────────────────────────────── */
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
:root {{
  --bg:     #0F1624;
  --card:   #1A2235;
  --card2:  #111827;
  --accent: #4FC3F7;
  --green:  #6CCB7C;
  --red:    #E57373;
  --orange: #FFA726;
  --gray:   #8fa3b1;
  --white:  #F0F4F8;
  --effort: #4FC3F7;
  --lang:   #FFA726;
  --meta:   #CE93D8;
  --font:   'Inter', 'Segoe UI', system-ui, sans-serif;
}}
html, body {{ width: 100%; height: 100%; overflow: hidden;
              background: var(--bg); font-family: var(--font);
              color: var(--white); }}

/* ── Slide deck ───────────────────────────────────────────────── */
.deck {{ position: relative; width: 100vw; height: 100vh; overflow: hidden; }}

.slide {{
  position: absolute; inset: 0;
  display: flex; flex-direction: column;
  padding: 40px 60px 32px;
  opacity: 0; pointer-events: none;
  transform: translateX(60px);
  transition: opacity .4s ease, transform .4s ease;
}}
.slide.active  {{ opacity: 1; pointer-events: all; transform: translateX(0); }}
.slide.was-active {{ opacity: 0; transform: translateX(-60px); transition: opacity .3s ease, transform .3s ease; }}

/* ── Typography ───────────────────────────────────────────────── */
.slide-title {{
  font-size: 2.1rem; font-weight: 700; letter-spacing: -.5px;
  margin-bottom: 6px; line-height: 1.2;
}}
.slide-title span {{ color: var(--accent); }}
.slide-sub {{
  font-size: .95rem; color: var(--gray); font-style: italic;
  margin-bottom: 0;
}}
.accent-line {{
  height: 2px; background: var(--accent);
  margin: 12px 0 20px; border-radius: 2px;
}}

/* ── Cards ────────────────────────────────────────────────────── */
.card {{
  background: var(--card); border-radius: 12px;
  padding: 18px 22px;
}}
.card.bordered {{ border: 1px solid rgba(79,195,247,.25); }}
.card-label {{ font-size: .75rem; text-transform: uppercase;
               letter-spacing: 1px; color: var(--accent); margin-bottom: 6px; }}

/* ── Stat chips ───────────────────────────────────────────────── */
.stat-row {{ display: flex; gap: 16px; }}
.stat {{
  flex: 1; background: var(--card); border-radius: 10px;
  padding: 14px 18px; border-left: 3px solid var(--accent);
}}
.stat .big {{ font-size: 2rem; font-weight: 800; color: var(--accent); line-height: 1; }}
.stat .lbl {{ font-size: .78rem; color: var(--gray); margin-top: 3px; }}

/* ── Canvas containers ────────────────────────────────────────── */
.chart-wrap {{
  flex: 1; position: relative; min-height: 0;
}}

/* ── Two-column layout ────────────────────────────────────────── */
.cols {{ display: flex; gap: 24px; flex: 1; min-height: 0; }}
.col   {{ display: flex; flex-direction: column; gap: 16px; }}
.col-4 {{ flex: 4; }}
.col-6 {{ flex: 6; }}
.col-5 {{ flex: 5; }}

/* ── SLIDE 1: Hook ────────────────────────────────────────────── */
#s1 {{
  justify-content: center; align-items: flex-start;
  background: radial-gradient(ellipse at 70% 30%, #1a2d48 0%, var(--bg) 65%);
  padding-left: 80px;
}}
#s1 .kicker {{
  font-size: .85rem; letter-spacing: 3px; text-transform: uppercase;
  color: var(--accent); margin-bottom: 20px;
  border-left: 3px solid var(--accent); padding-left: 12px;
}}
#s1 h1 {{
  font-size: 3.6rem; font-weight: 800; line-height: 1.1;
  letter-spacing: -1px; max-width: 70%; margin-bottom: 28px;
}}
#s1 h1 em {{ color: var(--accent); font-style: normal; }}
#s1 .question {{
  font-size: 1.25rem; color: var(--gray);
  max-width: 55%; line-height: 1.6; margin-bottom: 48px;
}}
#s1 .authors {{
  font-size: .9rem; color: var(--gray);
  border-top: 1px solid rgba(255,255,255,.1); padding-top: 16px;
}}
#s1 .authors strong {{ color: var(--white); }}
.pulse-dot {{
  display: inline-block; width: 8px; height: 8px; border-radius: 50%;
  background: var(--accent); margin-right: 8px;
  animation: pulse 2s infinite;
}}
@keyframes pulse {{
  0%,100% {{ opacity: 1; transform: scale(1); }}
  50%      {{ opacity: .5; transform: scale(1.4); }}
}}

/* ── SLIDE 2: TRIBE ───────────────────────────────────────────── */
.pipeline {{
  display: flex; align-items: center; gap: 0;
  flex: 1; padding: 10px 0;
}}
.pipe-node {{
  flex: 1; display: flex; flex-direction: column;
  align-items: center; justify-content: center;
  background: var(--card); border-radius: 12px; padding: 20px 14px;
  position: relative; min-height: 120px;
}}
.pipe-node.hi {{ border: 1.5px solid var(--accent); }}
.pipe-node .ico {{ font-size: 2rem; margin-bottom: 8px; }}
.pipe-node .lbl {{ font-size: .82rem; font-weight: 600;
                    text-align: center; color: var(--white); }}
.pipe-node .sub {{ font-size: .7rem; color: var(--gray); text-align: center;
                    margin-top: 4px; line-height: 1.4; }}
.pipe-arrow {{
  font-size: 1.4rem; color: var(--accent); padding: 0 8px;
  flex-shrink: 0;
}}
.roi-grid {{
  display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px;
  margin-top: 16px;
}}
.roi-chip {{
  background: rgba(79,195,247,.12); border: 1px solid rgba(79,195,247,.3);
  border-radius: 6px; padding: 6px 10px; font-size: .75rem;
  text-align: center; color: var(--accent);
}}
.roi-chip.lang {{ background: rgba(255,167,38,.1); border-color: rgba(255,167,38,.3);
                   color: var(--orange); }}
.roi-chip.eff  {{ background: rgba(79,195,247,.12); border-color: rgba(79,195,247,.3);
                   color: var(--accent); }}

/* ── SLIDE 3: Data ────────────────────────────────────────────── */
.funnel {{
  display: flex; flex-direction: column; gap: 10px;
  justify-content: center; flex: 1;
}}
.funnel-row {{
  display: flex; align-items: center; gap: 14px;
}}
.funnel-bar {{
  height: 44px; border-radius: 6px; display: flex;
  align-items: center; padding: 0 14px;
  font-weight: 700; font-size: .95rem; white-space: nowrap;
  transition: width .6s ease;
}}
.funnel-label {{
  font-size: .82rem; color: var(--gray); min-width: 160px;
}}
.funnel-arrow {{ color: var(--gray); font-size: 1.2rem; margin-left: 10px; }}
.formula-vis {{
  flex: 1; display: flex; flex-direction: column;
  align-items: center; justify-content: center; gap: 0;
}}
.formula-stream {{
  display: flex; align-items: center; gap: 10px; width: 100%;
  margin-bottom: 4px;
}}
.fbox {{
  background: var(--card); border-radius: 8px; padding: 10px 14px;
  font-size: .82rem; font-weight: 600; border-left: 3px solid var(--accent);
  min-width: 155px;
}}
.fbox.vis {{ border-color: var(--orange); }}
.fweight {{
  background: rgba(255,255,255,.07); border-radius: 6px;
  padding: 6px 10px; font-size: .78rem; color: var(--gray);
  white-space: nowrap;
}}
.fconnect {{ flex: 1; height: 2px; background: rgba(255,255,255,.15); }}
.fmerge {{
  display: flex; flex-direction: column; align-items: center;
  margin: 6px 0;
}}
.fmerge-icon {{
  font-size: 1.5rem; color: var(--gray);
}}
.fout {{
  background: linear-gradient(90deg, rgba(79,195,247,.15), rgba(79,195,247,.05));
  border: 1.5px solid var(--accent); border-radius: 10px;
  padding: 12px 20px; font-size: 1rem; font-weight: 700;
  color: var(--accent); text-align: center; width: 100%;
  margin-top: 8px;
}}
.fnote {{
  font-size: .72rem; color: var(--gray); text-align: center;
  margin-top: 8px; line-height: 1.5;
}}

/* ── SLIDE 4: Sessions ────────────────────────────────────────── */
.session-grid {{
  display: flex; gap: 12px; flex: 1; align-items: stretch;
}}
.sess-card {{
  flex: 1; background: var(--card); border-radius: 10px;
  padding: 14px; border-top: 3px solid var(--red);
  display: flex; flex-direction: column; gap: 8px;
}}
.sess-card.ok {{ border-color: var(--green); }}
.sess-name {{ font-size: .75rem; font-weight: 700; text-transform: uppercase;
               letter-spacing: 1px; color: var(--gray); }}
.sess-r2 {{ font-size: 1.9rem; font-weight: 800; color: var(--red); line-height: 1; }}
.sess-card.ok .sess-r2 {{ color: var(--green); }}
.sess-problem {{
  font-size: .73rem; color: var(--gray); line-height: 1.4;
  border-top: 1px solid rgba(255,255,255,.07); padding-top: 8px;
  margin-top: auto;
}}
.sess-card.ok .sess-problem {{ color: rgba(108,203,124,.8); }}

/* ── SLIDE 5: Results ─────────────────────────────────────────── */
.model-bars {{
  flex: 1; display: flex; flex-direction: column;
  justify-content: center; gap: 20px;
}}
.model-row {{ display: flex; align-items: center; gap: 14px; }}
.model-name {{ font-size: .88rem; font-weight: 600; min-width: 105px; }}
.model-bar-wrap {{ flex: 1; height: 36px; background: rgba(255,255,255,.05);
                    border-radius: 6px; overflow: hidden; }}
.model-bar {{ height: 100%; border-radius: 6px; display: flex;
               align-items: center; padding-left: 12px;
               font-weight: 700; font-size: .92rem;
               transition: width .8s cubic-bezier(.4,0,.2,1); }}
.model-bar.rf    {{ background: linear-gradient(90deg, #4FC3F7, #29b6f6); color: #0F1624; }}
.model-bar.gbt   {{ background: linear-gradient(90deg, #4FC3F7aa, #29b6f666); color: var(--white); }}
.model-bar.ridge {{ background: rgba(255,255,255,.08); color: var(--gray); }}
.insight-box {{
  background: var(--card); border-radius: 10px; padding: 14px 18px;
  border-left: 3px solid var(--accent); font-size: .84rem;
  line-height: 1.6; color: var(--gray);
}}
.insight-box strong {{ color: var(--white); }}

/* ── SLIDE 6: SHAP ────────────────────────────────────────────── */
.shap-row {{
  display: flex; align-items: center; gap: 12px;
  padding: 5px 0;
}}
.shap-feat {{ font-size: .82rem; font-weight: 600;
               min-width: 130px; text-align: right; }}
.shap-bar-wrap {{ flex: 1; height: 28px; background: rgba(255,255,255,.05);
                   border-radius: 5px; overflow: hidden; }}
.shap-bar {{ height: 100%; border-radius: 5px;
              transition: width 1s cubic-bezier(.4,0,.2,1); }}
.shap-bar.effort {{ background: linear-gradient(90deg, rgba(79,195,247,.9), rgba(79,195,247,.4)); }}
.shap-bar.lang   {{ background: linear-gradient(90deg, rgba(255,167,38,.9), rgba(255,167,38,.4)); }}
.shap-bar.meta   {{ background: linear-gradient(90deg, rgba(206,147,216,.9), rgba(206,147,216,.4)); }}
.shap-pct {{ font-size: .82rem; font-weight: 700; min-width: 36px; text-align: right; }}
.shap-legend {{
  display: flex; gap: 20px; margin-bottom: 14px;
}}
.shap-legend-item {{
  display: flex; align-items: center; gap: 6px;
  font-size: .78rem; color: var(--gray);
}}
.leg-dot {{ width: 10px; height: 10px; border-radius: 50%; }}

/* ── SLIDE 7: Arc ─────────────────────────────────────────────── */
.arc-legend {{
  display: flex; gap: 24px; margin-bottom: 10px;
}}
.arc-leg-item {{
  display: flex; align-items: center; gap: 8px;
  font-size: .8rem;
}}
.arc-leg-line {{ width: 28px; height: 3px; border-radius: 2px; }}

/* ── SLIDE 8: Conclusion ──────────────────────────────────────── */
.conclusion-row {{
  display: flex; align-items: flex-start; gap: 20px;
  padding: 16px 0; border-bottom: 1px solid rgba(255,255,255,.07);
}}
.conclusion-row:last-child {{ border-bottom: none; }}
.conclusion-num {{
  font-size: 2.5rem; font-weight: 900; line-height: 1;
  min-width: 48px; color: rgba(79,195,247,.2);
}}
.conclusion-body .title {{ font-size: 1.05rem; font-weight: 700;
                            margin-bottom: 4px; }}
.conclusion-body .desc {{ font-size: .88rem; color: var(--gray);
                           line-height: 1.6; }}

/* ── Navigation ───────────────────────────────────────────────── */
.nav-dots {{
  position: fixed; bottom: 20px; left: 50%; transform: translateX(-50%);
  display: flex; gap: 8px; z-index: 100;
}}
.dot {{
  width: 7px; height: 7px; border-radius: 50%;
  background: rgba(255,255,255,.25); cursor: pointer;
  transition: background .3s, transform .3s;
}}
.dot.active {{ background: var(--accent); transform: scale(1.3); }}
.nav-arrows {{
  position: fixed; bottom: 14px; right: 32px; z-index: 100;
  display: flex; gap: 8px;
}}
.nav-btn {{
  background: rgba(255,255,255,.08); border: none; color: var(--white);
  width: 34px; height: 34px; border-radius: 8px; cursor: pointer;
  font-size: 1rem; display: flex; align-items: center; justify-content: center;
  transition: background .2s;
}}
.nav-btn:hover {{ background: rgba(79,195,247,.2); }}
.slide-counter {{
  position: fixed; bottom: 20px; left: 32px; z-index: 100;
  font-size: .72rem; color: var(--gray);
}}
</style>
</head>
<body>
<div class="deck">

<!-- ── SLIDE 1: Hook ─────────────────────────────────────────── -->
<section class="slide active" id="s1">
  <div class="kicker"><span class="pulse-dot"></span>Podstawy Uczenia Maszynowego · PJATK 2026</div>
  <h1>Predykcja<br><em>złożoności poznawczej</em><br>wykładów</h1>
  <p class="question">
    Czy AI może zmierzyć, kiedy wykład staje się za trudny —
    sekunda po sekundzie, bez skanera mózgu?
  </p>
  <div class="authors">
    <strong>Andrii Mazurchuk · Hubert Żukowski</strong><br>
    ML · Neuronauka obliczeniowa · EdTech
  </div>
</section>

<!-- ── SLIDE 2: TRIBE v2 ──────────────────────────────────────── -->
<section class="slide" id="s2">
  <div class="slide-title">Fundament — <span>TRIBE v2</span> (Meta AI)</div>
  <div class="slide-sub">Foundation model trenowany na 500+ godzin realnych skanów fMRI od 700+ uczestników</div>
  <div class="accent-line"></div>

  <div class="pipeline">
    <div class="pipe-node hi">
      <div class="ico">🎬</div>
      <div class="lbl">Wideo wykład</div>
      <div class="sub">YouTube MP4<br>audio + obraz</div>
    </div>
    <div class="pipe-arrow">→</div>
    <div class="pipe-node hi" style="border-color:var(--accent);background:rgba(79,195,247,.07)">
      <div class="ico">🧠</div>
      <div class="lbl" style="color:var(--accent)">TRIBE v2</div>
      <div class="sub">GPU Tesla T4<br>Google Colab</div>
    </div>
    <div class="pipe-arrow">→</div>
    <div class="pipe-node">
      <div class="ico">📊</div>
      <div class="lbl">[T × 20 484]</div>
      <div class="sub">Aktywacja kory<br>per sekunda</div>
    </div>
    <div class="pipe-arrow">→</div>
    <div class="pipe-node" style="border:1.5px solid var(--green)">
      <div class="ico">📍</div>
      <div class="lbl" style="color:var(--green)">7 ROI</div>
      <div class="sub">Atlas Destrieux<br>śr. aktywacja</div>
    </div>
    <div class="pipe-arrow">→</div>
    <div class="pipe-node hi" style="border-color:var(--green)">
      <div class="ico">📈</div>
      <div class="lbl">Model GBT</div>
      <div class="sub">Gradient Boosted<br>Trees</div>
    </div>
    <div class="pipe-arrow">→</div>
    <div class="pipe-node" style="border:1.5px solid var(--orange);background:rgba(255,167,38,.05)">
      <div class="ico">🌡️</div>
      <div class="lbl" style="color:var(--orange)">Krzywa trudności</div>
      <div class="sub">min-po-minucie</div>
    </div>
  </div>

  <div class="roi-grid" style="margin-top:16px">
    <div class="roi-chip eff">Insula<br><small>wysiłek · salience</small></div>
    <div class="roi-chip eff">mPFC<br><small>kontrola poznawcza</small></div>
    <div class="roi-chip eff">DMN<br><small>sieć domyślna ↓</small></div>
    <div class="roi-chip eff">Global<br><small>całość kory</small></div>
    <div class="roi-chip lang">Broca<br><small>przetwarzanie języka</small></div>
    <div class="roi-chip lang">dlPFC<br><small>pamięć robocza</small></div>
    <div class="roi-chip lang">STG<br><small>rozumienie mowy</small></div>
    <div class="roi-chip" style="color:var(--meta);background:rgba(206,147,216,.1);border-color:rgba(206,147,216,.3)">
      + NLP<br><small>Flesch-Kincaid</small></div>
  </div>
</section>

<!-- ── SLIDE 3: Data ──────────────────────────────────────────── -->
<section class="slide" id="s3">
  <div class="slide-title">Dane — <span>zbudowane od zera</span></div>
  <div class="slide-sub">Żadnego gotowego datasetu — 324 wykłady, 3 pasma trudności, 4 równoległe potoki</div>
  <div class="accent-line"></div>

  <div class="cols" style="align-items:stretch">
    <div class="col col-5">
      <div class="funnel" id="funnel-vis"></div>
    </div>
    <div class="col col-5" style="justify-content:center">
      <div class="card bordered" style="margin-bottom:12px">
        <div class="card-label">Zmienna celu — multimodal_label</div>
        <div class="formula-vis" id="formula-vis">
          <div class="formula-stream">
            <div class="fbox">
              📝 GPT-2 perplexity<br>
              <small style="color:var(--gray)">Nowość semantyczna tekstu</small>
            </div>
            <div class="fconnect"></div>
            <div class="fweight">× 0.5</div>
          </div>
          <div style="display:flex;align-items:center;gap:6px;padding:4px 0 4px 155px">
            <div style="width:2px;height:28px;background:rgba(255,255,255,.15)"></div>
            <div style="font-size:.72rem;color:var(--gray)">z-score<br>wewnątrz wykładu</div>
          </div>
          <div class="formula-stream">
            <div class="fbox vis">
              🎞️ Visual complexity<br>
              <small style="color:var(--gray)">Entropia · krawędzie · przepływ</small>
            </div>
            <div class="fconnect"></div>
            <div class="fweight">× 0.5</div>
          </div>
          <div style="text-align:center;font-size:1.3rem;color:var(--gray);padding:6px 0">+</div>
          <div class="fout">multimodal_label</div>
          <div class="fnote">
            "Kiedy wykład jest trudniejszy niż jego własna średnia?"<br>
            Nie absolutna trudność — relatywna do siebie.
          </div>
        </div>
      </div>
    </div>
    <div class="col col-4" style="justify-content:center">
      <div class="card bordered" style="margin-bottom:12px">
        <div class="card-label">Pasma trudności</div>
        <canvas id="bandChart" height="160"></canvas>
      </div>
      <div class="stat-row" style="flex-direction:column;gap:10px">
        <div class="stat"><div class="big">{total_lectures}</div><div class="lbl">wykładów po TRIBE</div></div>
        <div class="stat"><div class="big">{total_rows // 1000}k</div><div class="lbl">wierszy (1 wiersz = 1 sekunda)</div></div>
      </div>
    </div>
  </div>
</section>

<!-- ── SLIDE 4: Sessions ──────────────────────────────────────── -->
<section class="slide" id="s4">
  <div class="slide-title"><span>5 sesji treningowych</span> — co poszło nie tak</div>
  <div class="slide-sub">Każda sesja ujawniła inny problem z danymi lub konfiguracją — nie z modelem</div>
  <div class="accent-line"></div>

  <div class="session-grid">
    <div class="sess-card">
      <div class="sess-name">SESSION 1</div>
      <div class="sess-r2">RF ≈ 1.0</div>
      <div style="font-size:.78rem;color:var(--red)">⚠ Podejrzany wynik</div>
      <div class="sess-problem">Przeciek danych — wiersze z tego samego wykładu w train i test. Model zapamiętał, nie nauczył się.</div>
    </div>
    <div class="sess-card">
      <div class="sess-name">SESSION 2</div>
      <div class="sess-r2">RF = 0.371</div>
      <div style="font-size:.78rem;color:var(--orange)">⚠ Podział niedoskonały</div>
      <div class="sess-problem">Poprawiony podział, ale nadal bliski 50/50 wierszy zamiast czystego podziału na wykłady.</div>
    </div>
    <div class="sess-card">
      <div class="sess-name">SESSION 3</div>
      <div class="sess-r2">RF = 0.818</div>
      <div style="font-size:.78rem;color:var(--orange)">⚠ Fałszywy wynik</div>
      <div class="sess-problem">duration_s = proxy pasma (długi wykład = MIT = trudny). Model nauczył się długości, nie trudności.</div>
    </div>
    <div class="sess-card">
      <div class="sess-name">SESSION 4</div>
      <div class="sess-r2" style="color:var(--red)">R² < 0</div>
      <div style="font-size:.78rem;color:var(--red)">⚠ Przekorekcja</div>
      <div class="sess-problem">Usunięto duration_s — ale zbiór testowy to tylko 2-3 wykłady. Za mała próba do oceny.</div>
    </div>
    <div class="sess-card ok">
      <div class="sess-name">SESSION 5 ✓</div>
      <div class="sess-r2">RF = 0.285</div>
      <div style="font-size:.78rem;color:var(--green)">Wynik finalny</div>
      <div class="sess-problem">200 / 38 wykładów. GroupShuffleSplit + stratyfikacja pasm. Czysty holdout na poziomie wykładów.</div>
    </div>
  </div>

  <div style="margin-top:18px">
    <canvas id="sessionChart" height="90"></canvas>
  </div>
</section>

<!-- ── SLIDE 5: Results ───────────────────────────────────────── -->
<section class="slide" id="s5">
  <div class="slide-title">Wyniki — <span>SESSION5</span></div>
  <div class="slide-sub">Rygorystyczny podział na poziomie wykładów — test set nigdy nie widział wykładów z treningu</div>
  <div class="accent-line"></div>

  <div class="cols">
    <div class="col col-5">
      <div class="model-bars">
        <div class="model-row">
          <div class="model-name" style="color:var(--green)">Random Forest</div>
          <div class="model-bar-wrap">
            <div class="model-bar rf" id="bar-rf" style="width:0%">0.285</div>
          </div>
        </div>
        <div class="model-row">
          <div class="model-name" style="color:var(--accent)">GBT</div>
          <div class="model-bar-wrap">
            <div class="model-bar gbt" id="bar-gbt" style="width:0%">0.192</div>
          </div>
        </div>
        <div class="model-row">
          <div class="model-name" style="color:var(--gray)">Ridge L2</div>
          <div class="model-bar-wrap">
            <div class="model-bar ridge" id="bar-ridge" style="width:0%">0.004</div>
          </div>
        </div>
      </div>
      <div style="display:flex;flex-direction:column;gap:10px;margin-top:8px">
        <div class="insight-box">
          <strong>Ridge R²≈0</strong> → relacja jest nieliniowa.<br>
          Prosta linia nie wychwytuje sygnału mózgowego.
        </div>
        <div class="insight-box" style="border-color:var(--green)">
          <strong>R²=0.285</strong> bije jedyną alternatywę:<br>
          brak jakiegokolwiek automatycznego narzędzia.
        </div>
      </div>
    </div>
    <div class="col col-7">
      <div class="card-label" style="margin-bottom:8px">Predykcja vs rzeczywistość — {len(scatter)} próbek z zbioru testowego</div>
      <div class="chart-wrap">
        <canvas id="scatterChart"></canvas>
      </div>
    </div>
  </div>
</section>

<!-- ── SLIDE 6: SHAP ──────────────────────────────────────────── -->
<section class="slide" id="s6">
  <div class="slide-title">Co model <span>odkrył</span> — bez zakodowanej wiedzy</div>
  <div class="slide-sub">SHAP SESSION5 · GBT · model nie widział żadnej literatury neuronaukowej</div>
  <div class="accent-line"></div>

  <div class="shap-legend">
    <div class="shap-legend-item">
      <div class="leg-dot" style="background:var(--accent)"></div>
      Sieć wysiłku / salience
    </div>
    <div class="shap-legend-item">
      <div class="leg-dot" style="background:var(--orange)"></div>
      Sieć językowa
    </div>
    <div class="shap-legend-item">
      <div class="leg-dot" style="background:var(--meta)"></div>
      Kontekst czasowy / NLP
    </div>
  </div>

  <div id="shap-bars" style="flex:1;display:flex;flex-direction:column;justify-content:center;gap:6px"></div>

  <div style="display:flex;gap:16px;margin-top:16px">
    <div class="insight-box" style="flex:1;font-size:.8rem">
      <strong style="color:var(--accent)">Insula + mPFC + DMN + Global = 47%</strong><br>
      Jeden sygnał wysiłku poznawczego — sieć salience aktywuje się jako jednostka.
    </div>
    <div class="insight-box" style="flex:1;font-size:.8rem">
      <strong style="color:var(--orange)">Broca + dlPFC + STG = 32%</strong><br>
      Sieć językowa — gęsty tekst naukowy, złożona składnia, nowe terminy.
    </div>
    <div class="insight-box" style="flex:1;font-size:.8rem">
      <strong style="color:var(--gray)">Niska korelacja Pearsona ≠ niska ważność SHAP</strong><br>
      Relacja nieliniowa. GBT wychwytuje interakcje, Ridge nie może.
    </div>
  </div>
</section>

<!-- ── SLIDE 7: Arc ───────────────────────────────────────────── -->
<section class="slide" id="s7">
  <div class="slide-title">Krzywa obciążenia poznawczego — <span>demo</span></div>
  <div class="slide-sub">Trzy wykłady — jeden model — zupełnie różne kształty złożoności</div>
  <div class="accent-line"></div>

  <div class="arc-legend">
    <div class="arc-leg-item">
      <div class="arc-leg-line" style="background:#E57373"></div>
      <span style="color:#E57373">HIGH</span> (MIT/Yale, ~{arc_h['dur_min']} min)
    </div>
    <div class="arc-leg-item">
      <div class="arc-leg-line" style="background:#4FC3F7"></div>
      <span style="color:#4FC3F7">MEDIUM</span> (3Blue1Brown/Veritasium, ~{arc_m['dur_min']} min)
    </div>
    <div class="arc-leg-item">
      <div class="arc-leg-line" style="background:#6CCB7C"></div>
      <span style="color:#6CCB7C">LOW</span> (TED-Ed/Kurzgesagt, ~{arc_l['dur_min']} min)
    </div>
  </div>

  <div class="chart-wrap">
    <canvas id="arcChart"></canvas>
  </div>

  <div style="display:flex;gap:12px;margin-top:12px">
    <div class="insight-box" style="flex:1;font-size:.8rem">
      <strong style="color:var(--red)">HIGH (MIT)</strong> — plateau wysokiej złożoności przez cały czas.
      Małe odchylenia od własnej średniej → spłaszczona krzywa.
    </div>
    <div class="insight-box" style="flex:1;font-size:.8rem">
      <strong style="color:var(--green)">LOW (TED-Ed)</strong> — prosta baza, ale momenty z animacją
      lub gęstym ekranem tworzą duże skoki względem niskiej średniej.
    </div>
  </div>
</section>

<!-- ── SLIDE 8: Conclusion ────────────────────────────────────── -->
<section class="slide" id="s8">
  <div class="slide-title">Co z tego <span>wynika</span></div>
  <div class="accent-line"></div>

  <div style="flex:1;display:flex;flex-direction:column;justify-content:center;gap:0">
    <div class="conclusion-row">
      <div class="conclusion-num">01</div>
      <div class="conclusion-body">
        <div class="title" style="color:var(--accent)">Sygnał jest realny</div>
        <div class="desc">
          Model samodzielnie odkrył hierarchię regionów mózgu potwierdzoną przez 40 lat badań neuronaukowych
          — Insula, Broca, dlPFC. Bez zakodowanej wiedzy. To walidacja podejścia, nie zbieżność przypadkowa.
        </div>
      </div>
    </div>
    <div class="conclusion-row">
      <div class="conclusion-num">02</div>
      <div class="conclusion-body">
        <div class="title" style="color:var(--green)">R²=0.285 bije jedyną alternatywę</div>
        <div class="desc">
          Żadne automatyczne narzędzie nie mierzy dziś obciążenia poznawczego w wideo.
          Porównanie nie brzmi „nasz model vs lepszy model" — brzmi „nasz model vs brak czegokolwiek".
        </div>
      </div>
    </div>
    <div class="conclusion-row">
      <div class="conclusion-num">03</div>
      <div class="conclusion-body">
        <div class="title" style="color:var(--orange)">Co dalej</div>
        <div class="desc">
          Trimodalne TRIBE (+LLaMA 3.2 dla tekstu) · Walidacja na realnych skanach fMRI ·
          Pipeline → narzędzie dla twórców kursów i platform e-learningowych
        </div>
      </div>
    </div>
  </div>

  <div style="text-align:center;font-size:.85rem;color:var(--gray);
              border-top:1px solid rgba(255,255,255,.08);padding-top:14px;
              font-style:italic">
    Każde wideo. Bez czujników. Bez skanera. — CogniCurve
  </div>
</section>

<!-- ── Navigation ─────────────────────────────────────────────── -->
<div class="nav-dots" id="dots"></div>
<div class="nav-arrows">
  <button class="nav-btn" onclick="go(-1)">←</button>
  <button class="nav-btn" onclick="go(+1)">→</button>
</div>
<div class="slide-counter" id="counter">1 / 8</div>
</div><!-- /deck -->

<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<script>
/* ── Data ────────────────────────────────────────────────────── */
const DATA = {DATA_JSON};

/* ── Navigation ──────────────────────────────────────────────── */
const slides = Array.from(document.querySelectorAll('.slide'));
const dotsEl = document.getElementById('dots');
let cur = 0;
let chartsBuilt = {{}};

slides.forEach((_, i) => {{
  const d = document.createElement('div');
  d.className = 'dot' + (i === 0 ? ' active' : '');
  d.onclick = () => goTo(i);
  dotsEl.appendChild(d);
}});

function goTo(n) {{
  if (n < 0 || n >= slides.length) return;
  slides[cur].classList.remove('active');
  slides[cur].classList.add('was-active');
  setTimeout(() => slides[cur].classList.remove('was-active'), 350);
  cur = n;
  slides[cur].classList.add('active');
  dotsEl.querySelectorAll('.dot').forEach((d, i) =>
    d.classList.toggle('active', i === cur));
  document.getElementById('counter').textContent = (cur+1) + ' / ' + slides.length;
  buildCharts(cur);
  triggerAnimations(cur);
}}

function go(d) {{ goTo(cur + d); }}

document.addEventListener('keydown', e => {{
  if (e.key === 'ArrowRight' || e.key === 'ArrowDown') go(+1);
  if (e.key === 'ArrowLeft'  || e.key === 'ArrowUp')   go(-1);
}});

/* ── Chart defaults ──────────────────────────────────────────── */
Chart.defaults.color = '#8fa3b1';
Chart.defaults.font.family = "'Inter', 'Segoe UI', system-ui";

const GRID = {{ color: 'rgba(255,255,255,.06)' }};

/* ── Build charts lazily ─────────────────────────────────────── */
function buildCharts(slideIdx) {{
  if (chartsBuilt[slideIdx]) return;
  chartsBuilt[slideIdx] = true;

  if (slideIdx === 2) buildSlide3();
  if (slideIdx === 3) buildSlide4();
  if (slideIdx === 4) buildSlide5();
  if (slideIdx === 5) buildSlide6();
  if (slideIdx === 6) buildSlide7();
}}

/* ── Slide 3: Band donut ─────────────────────────────────────── */
function buildSlide3() {{
  new Chart(document.getElementById('bandChart'), {{
    type: 'doughnut',
    data: {{
      labels: ['LOW', 'MEDIUM', 'HIGH'],
      datasets: [{{
        data: DATA.band_lec,
        backgroundColor: ['#6CCB7C', '#4FC3F7', '#E57373'],
        borderWidth: 0,
        hoverOffset: 6,
      }}]
    }},
    options: {{
      plugins: {{
        legend: {{ position: 'bottom', labels: {{ boxWidth: 10, padding: 10, font: {{ size: 11 }} }} }},
        tooltip: {{ callbacks: {{
          label: ctx => ` ${{ctx.label}}: ${{ctx.parsed}} wykładów`
        }} }}
      }},
      cutout: '60%',
      animation: {{ duration: 800 }}
    }}
  }});

  // Build funnel
  const funnel = document.getElementById('funnel-vis');
  const funnelData = [
    {{ n: 324, label: 'Pobranych z YouTube', w: 100, col: '#4FC3F7' }},
    {{ n: DATA.total_lectures, label: 'Przetworzonych przez TRIBE', w: DATA.total_lectures/324*100, col: '#6CCB7C' }},
    {{ n: 200, label: 'Treningowych', w: 200/324*100, col: '#9C64FB' }},
    {{ n: 38,  label: 'Testowych (holdout)', w: 38/324*100, col: '#FFA726' }},
  ];
  funnel.innerHTML = funnelData.map((row, i) => `
    <div class="funnel-row">
      <div class="funnel-bar"
           style="width:calc(${{row.w}}% - 10px); background:${{row.col}}22;
                  border-left:3px solid ${{row.col}}; color:${{row.col}}">
        <strong>${{row.n}}</strong>
      </div>
      <div class="funnel-label">${{row.label}}</div>
      ${{i < funnelData.length-1 ? '<div class="funnel-arrow">↓</div>' : ''}}
    </div>
  `).join('');
}}

/* ── Slide 4: Sessions line chart ────────────────────────────── */
function buildSlide4() {{
  const s = DATA.sessions;
  const rfPoints  = s.rf.map((v, i) => ({{x: i, y: v}}));
  const gbtPoints = s.gbt.map((v, i) => v !== null ? ({{x: i, y: v}}) : null).filter(Boolean);
  const ridgePoints = s.ridge.map((v, i) => ({{x: i, y: v}}));

  new Chart(document.getElementById('sessionChart'), {{
    type: 'line',
    data: {{
      labels: s.labels,
      datasets: [
        {{ label: 'Random Forest', data: s.rf, borderColor: '#6CCB7C',
           backgroundColor: 'rgba(108,203,124,.08)', tension: .35,
           pointRadius: 5, pointBackgroundColor: '#6CCB7C', fill: false }},
        {{ label: 'GBT', data: s.gbt, borderColor: '#4FC3F7',
           backgroundColor: 'rgba(79,195,247,.08)', tension: .35,
           pointRadius: 5, pointBackgroundColor: '#4FC3F7', fill: false,
           spanGaps: false }},
        {{ label: 'Ridge L2', data: s.ridge, borderColor: '#8fa3b1',
           borderDash: [4,4], tension: .35,
           pointRadius: 3, fill: false }},
      ]
    }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      scales: {{
        x: {{ grid: GRID }},
        y: {{ grid: GRID, title: {{ display: true, text: 'R² (test set)' }},
               ticks: {{ callback: v => v.toFixed(2) }} }}
      }},
      plugins: {{ legend: {{ labels: {{ boxWidth: 10 }} }} }},
      animation: {{ duration: 800 }}
    }}
  }});
}}

/* ── Slide 5: Bar + scatter ──────────────────────────────────── */
function buildSlide5() {{
  new Chart(document.getElementById('scatterChart'), {{
    type: 'scatter',
    data: {{
      datasets: [{{
        label: 'Predykcja vs Rzeczywistość',
        data: DATA.scatter,
        backgroundColor: 'rgba(79,195,247,.35)',
        pointRadius: 2.5,
        pointHoverRadius: 5,
      }}]
    }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      scales: {{
        x: {{ grid: GRID, title: {{ display: true, text: 'multimodal_label (rzeczywistość)' }} }},
        y: {{ grid: GRID, title: {{ display: true, text: 'Predykcja' }} }}
      }},
      plugins: {{ legend: {{ display: false }},
        annotation: {{ annotations: {{
          line1: {{
            type: 'line',
            scaleID: 'x',
            value: 0, borderColor: 'rgba(255,255,255,.2)',
            borderWidth: 1, borderDash: [4,4]
          }}
        }} }}
      }},
      animation: {{ duration: 600 }}
    }}
  }});
}}

/* ── Slide 6: SHAP bars ──────────────────────────────────────── */
function buildSlide6() {{
  const container = document.getElementById('shap-bars');
  const maxVal = Math.max(...DATA.shap_values);
  const clusterCol = {{
    'effort': 'var(--effort)',
    'lang':   'var(--lang)',
    'meta':   'var(--meta)',
  }};
  container.innerHTML = DATA.shap_labels.map((label, i) => {{
    const pct = DATA.shap_values[i];
    const cluster = DATA.shap_cluster[i];
    const col = clusterCol[cluster] || 'var(--accent)';
    const barW = (pct / maxVal * 100).toFixed(1);
    return `
      <div class="shap-row">
        <div class="shap-feat" style="color:${{col}}">${{label}}</div>
        <div class="shap-bar-wrap">
          <div class="shap-bar ${{cluster}}" style="width:0%;transition:width .9s ease ${{i*0.08}}s"
               data-target="${{barW}}%"></div>
        </div>
        <div class="shap-pct" style="color:${{col}}">${{pct}}%</div>
      </div>`;
  }}).join('');
}}

/* ── Slide 7: Arc chart ──────────────────────────────────────── */
function buildSlide7() {{
  new Chart(document.getElementById('arcChart'), {{
    type: 'line',
    data: {{
      datasets: [
        {{ label: 'HIGH', data: DATA.arc_high.x.map((x, i) => ({{x, y: DATA.arc_high.y[i]}})),
           borderColor: '#E57373', backgroundColor: 'rgba(229,115,115,.06)',
           borderWidth: 2.5, pointRadius: 0, tension: .4, fill: true }},
        {{ label: 'MEDIUM', data: DATA.arc_med.x.map((x, i) => ({{x, y: DATA.arc_med.y[i]}})),
           borderColor: '#4FC3F7', backgroundColor: 'rgba(79,195,247,.04)',
           borderWidth: 2.5, pointRadius: 0, tension: .4, fill: true }},
        {{ label: 'LOW', data: DATA.arc_low.x.map((x, i) => ({{x, y: DATA.arc_low.y[i]}})),
           borderColor: '#6CCB7C', backgroundColor: 'rgba(108,203,124,.04)',
           borderWidth: 2.5, pointRadius: 0, tension: .4, fill: true }},
      ]
    }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      scales: {{
        x: {{ type: 'linear', grid: GRID,
               title: {{ display: true, text: 'Minuta wykładu' }},
               ticks: {{ callback: v => v + ' min' }} }},
        y: {{ grid: GRID,
               title: {{ display: true, text: 'multimodal_label (z-score)' }},
               ticks: {{ callback: v => v.toFixed(1) }} }}
      }},
      plugins: {{
        legend: {{ labels: {{ boxWidth: 12 }} }},
        tooltip: {{ callbacks: {{
          title: ctx => 'Minuta ' + ctx[0].parsed.x.toFixed(1),
          label: ctx => ` ${{ctx.dataset.label}}: ${{ctx.parsed.y.toFixed(3)}}`
        }} }}
      }},
      animation: {{ duration: 900 }}
    }}
  }});
}}

/* ── Animations on slide entry ───────────────────────────────── */
function triggerAnimations(slideIdx) {{
  if (slideIdx === 4) {{
    // Animate model bars
    setTimeout(() => {{
      document.getElementById('bar-rf').style.width    = '95%';
      document.getElementById('bar-gbt').style.width   = '64%';
      document.getElementById('bar-ridge').style.width = '2%';
    }}, 200);
  }}
  if (slideIdx === 5) {{
    // Animate SHAP bars
    setTimeout(() => {{
      document.querySelectorAll('#shap-bars .shap-bar').forEach(bar => {{
        bar.style.width = bar.dataset.target;
      }});
    }}, 200);
  }}
}}

// Init charts for slide 0 (none needed)
// Trigger arc legend annotation on load
buildCharts(0);
</script>
</body>
</html>"""

OUT.write_text(HTML, encoding='utf-8')
print(f"Saved: {{OUT}}")
print(f"Size: {{OUT.stat().st_size // 1024}} KB")
