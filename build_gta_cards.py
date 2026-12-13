#!/usr/bin/env python3
"""Render GTA Vice City style README hero poster and benchmark infographic cards for baremetal."""
import base64
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"

def img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"

HERO_URI = img_data_uri(ASSETS / "art_hero_bg.jpg")
CARD_URI = img_data_uri(ASSETS / "art_card_bg.jpg")

COMMON_CSS = """
  @import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:ital,wght@0,700;0,800;1,800;1,900&family=JetBrains+Mono:wght@500;700;800&family=Inter:wght@500;600;700&display=swap');
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #090612;
    color: #f6f3ff;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
    overflow: hidden;
  }
  .mono { font-family: 'JetBrains Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }
  .gta { font-family: 'Barlow Condensed', Impact, sans-serif; font-style: italic; text-transform: uppercase; letter-spacing: 0.02em; }
"""

HERO_HTML = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
{COMMON_CSS}
  .poster {{
    width: 1600px; height: 740px; position: relative; overflow: hidden;
    background: #0b0718;
    border: 2px solid rgba(255, 63, 164, 0.45);
    border-radius: 18px;
  }}
  .bg {{
    position: absolute; inset: 0;
    background: url('{HERO_URI}') center center / cover no-repeat;
    filter: saturate(1.12) contrast(1.06);
  }}
  .scrim {{
    position: absolute; inset: 0;
    background:
      linear-gradient(90deg, rgba(11,7,24,0.12) 0%, rgba(11,7,24,0.38) 46%, rgba(11,7,24,0.92) 72%, rgba(9,6,18,0.98) 100%),
      linear-gradient(180deg, rgba(11,7,24,0.68) 0%, transparent 24%, transparent 74%, rgba(9,6,18,0.94) 100%);
  }}
  .topbar {{
    position: relative; z-index: 2;
    display: flex; justify-content: space-between; align-items: center;
    padding: 22px 36px;
    border-bottom: 1px solid rgba(255,255,255,0.12);
  }}
  .brand-mark {{
    display: flex; align-items: center; gap: 12px;
    font-family: 'JetBrains Mono', monospace; font-weight: 800; font-size: 20px; letter-spacing: 0.04em;
  }}
  .slashes {{
    background: linear-gradient(135deg, #ff3fa4, #ffb648, #28e8ff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-size: 24px; font-weight: 900;
  }}
  .top-right {{
    display: flex; gap: 16px; align-items: center;
    font-family: 'JetBrains Mono', monospace; font-size: 13px; font-weight: 700; letter-spacing: 0.1em;
  }}
  .pill-cyan {{ color: #28e8ff; border: 1px solid rgba(40,232,255,0.45); background: rgba(40,232,255,0.10); padding: 5px 12px; border-radius: 99px; }}
  .pill-pink {{ color: #ff5cb3; border: 1px solid rgba(255,63,164,0.45); background: rgba(255,63,164,0.12); padding: 5px 12px; border-radius: 99px; }}

  .content {{
    position: relative; z-index: 2;
    display: grid; grid-template-columns: 1.05fr 0.95fr;
    height: calc(740px - 75px);
    padding: 34px 44px 36px;
    align-items: end;
  }}
  .left-tag {{
    display: inline-flex; flex-direction: column; gap: 6px;
    background: rgba(11, 7, 24, 0.72);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 182, 72, 0.45);
    border-left: 5px solid #ff8c32;
    padding: 14px 20px;
    border-radius: 10px;
    width: fit-content;
    margin-bottom: 6px;
  }}
  .left-tag .k {{ font-size: 11px; color: #ffb648; letter-spacing: 0.14em; font-weight: 800; }}
  .left-tag .v {{ font-size: 16px; color: #fff; font-weight: 700; }}

  .right-panel {{
    display: flex; flex-direction: column; justify-content: center; height: 100%;
    padding-left: 20px;
  }}
  .eyebrow {{
    font-family: 'JetBrains Mono', monospace; font-size: 13px; font-weight: 800;
    color: #ff4fa8; letter-spacing: 0.18em; margin-bottom: 6px;
  }}
  .title {{
    font-size: 108px; font-weight: 900; line-height: 0.88;
    background: linear-gradient(180deg, #ffffff 10%, #ffd59e 58%, #ff7a33 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 6px 24px rgba(255, 92, 51, 0.42));
    margin-bottom: 10px;
  }}
  .subtitle {{
    font-size: 20px; font-weight: 600; color: #d8d0ec; line-height: 1.38;
    margin-bottom: 26px; max-width: 580px;
  }}
  .hero-num-row {{
    display: flex; align-items: baseline; gap: 16px; margin-bottom: 14px;
  }}
  .hero-num {{
    font-size: 88px; font-weight: 900; line-height: 0.92;
    background: linear-gradient(180deg, #fff5dc 0%, #ffb648 52%, #ff4fa8 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 4px 20px rgba(255, 79, 168, 0.38));
  }}
  .hero-unit {{
    font-size: 38px; font-weight: 800; color: #28e8ff;
    text-shadow: 0 0 18px rgba(40,232,255,0.45);
  }}
  .stats-strip {{
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px;
    margin-top: 10px;
  }}
  .stat-box {{
    background: rgba(18, 12, 36, 0.82);
    border: 1px solid rgba(255,255,255,0.14);
    border-top: 2px solid #28e8ff;
    border-radius: 10px;
    padding: 12px 14px;
  }}
  .stat-box.pink {{ border-top-color: #ff4fa8; }}
  .stat-box.gold {{ border-top-color: #ffb648; }}
  .stat-box .sv {{ font-size: 24px; font-weight: 800; color: #fff; }}
  .stat-box .sl {{ font-size: 11px; color: #a79ec4; margin-top: 2px; letter-spacing: 0.05em; }}
</style></head>
<body>
<div class="poster">
  <div class="bg"></div>
  <div class="scrim"></div>
  <div class="topbar">
    <div class="brand-mark"><span class="slashes">///</span> baremetal</div>
    <div class="top-right">
      <span class="pill-pink">QWEN4-35B-A3B · QWEN3.8-FLASH-NEXT</span>
      <span class="pill-cyan">APPLE M1 ULTRA · 128 GB</span>
    </div>
  </div>
  <div class="content">
    <div>
      <div class="left-tag mono">
        <span class="k">ZERO-DEPENDENCY METAL 3.0 ENGINE</span>
        <span class="v">Zero-Smem AMX · Fused GDN · MTLResidencySet · BaremetalMenu.app</span>
      </div>
    </div>
    <div class="right-panel">
      <div class="eyebrow">V2 · VICE METAL EDITION</div>
      <div class="title gta">BAREMETAL</div>
      <div class="subtitle">One native C++20 / Metal 3.0 binary for Apple M1 Ultra. Auto-detects Qwen4-35B-A3B &amp; Qwen3.8-Flash-Next with zero Python, zero MLX overhead, and +14.2% faster v2 kernels.</div>
      <div class="hero-num-row">
        <span class="hero-num gta">210.5</span>
        <span class="hero-unit gta">tok/s</span>
      </div>
      <div class="stats-strip mono">
        <div class="stat-box gold">
          <div class="sv">140.7 t/s</div>
          <div class="sl">oQ4e CHAT (+11.9%)</div>
        </div>
        <div class="stat-box pink">
          <div class="sv">133.8 t/s</div>
          <div class="sl">8-BIT CHAT (+7.5%)</div>
        </div>
        <div class="stat-box">
          <div class="sv">68.0 t/s</div>
          <div class="sl">FLASH-NEXT 74GB</div>
        </div>
      </div>
    </div>
  </div>
</div>
</body></html>
"""

SOLO_HTML = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
{COMMON_CSS}
  .card {{
    width: 1440px; height: 640px;
    background: linear-gradient(135deg, #130b24 0%, #0d081a 55%, #160c28 100%);
    border: 2px solid rgba(40, 232, 255, 0.35);
    border-radius: 18px;
    padding: 26px 34px;
    display: grid; grid-template-rows: auto 1fr auto; gap: 18px;
    position: relative; overflow: hidden;
  }}
  .hdr {{
    display: flex; justify-content: space-between; align-items: center;
    padding-bottom: 14px; border-bottom: 1px solid rgba(255,255,255,0.12);
    font-family: 'JetBrains Mono', monospace; font-size: 14px; font-weight: 800; letter-spacing: 0.12em;
  }}
  .hdr-l {{ color: #fff; display: flex; align-items: center; gap: 10px; }}
  .slashes {{ color: #ff4fa8; font-size: 18px; }}
  .hdr-r {{ display: flex; gap: 18px; }}
  .hdr-r .m {{ color: #ff5cb3; }}
  .hdr-r .c {{ color: #28e8ff; }}

  .body {{
    display: grid; grid-template-columns: 1.04fr 1fr; gap: 34px; align-items: stretch;
  }}
  .art-pane {{
    position: relative; border-radius: 14px; overflow: hidden;
    border: 1px solid rgba(255,182,72,0.4);
    background: url('{HERO_URI}') 35% center / cover no-repeat;
    display: flex; flex-direction: column; justify-content: flex-end;
    padding: 28px;
  }}
  .art-pane::after {{
    content: ""; position: absolute; inset: 0;
    background: linear-gradient(180deg, rgba(13,8,26,0.08) 0%, rgba(13,8,26,0.45) 55%, rgba(9,6,18,0.92) 100%);
  }}
  .art-text {{ position: relative; z-index: 2; }}
  .big-val {{
    font-size: 104px; font-weight: 900; line-height: 0.88;
    background: linear-gradient(180deg, #fff6e0 0%, #ffb648 56%, #ff5c8a 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 6px 18px rgba(0,0,0,0.8));
  }}
  .big-unit {{
    font-size: 46px; font-weight: 800; color: #28e8ff; margin-left: 8px;
    text-shadow: 0 2px 16px rgba(40,232,255,0.6);
  }}
  .big-cap {{
    margin-top: 10px; font-family: 'JetBrains Mono', monospace;
    font-size: 15px; font-weight: 700; letter-spacing: 0.14em; color: #ffb648;
  }}
  .big-cap span {{ color: #d8d0ec; font-weight: 600; }}

  .chart-pane {{
    display: flex; flex-direction: column; justify-content: space-between;
    padding: 8px 4px;
  }}
  .chart-title {{
    font-size: 46px; font-weight: 900; letter-spacing: 0.04em;
    color: #fff; line-height: 1;
    border-bottom: 3px solid;
    border-image: linear-gradient(90deg, #ff3fa4, #ffb648, #28e8ff) 1;
    padding-bottom: 10px; margin-bottom: 14px;
  }}
  .chart-sub {{
    font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #9c92bc;
    letter-spacing: 0.12em; margin-bottom: 14px;
  }}
  .cols {{
    display: grid; grid-template-columns: repeat(7, 1fr); gap: 12px;
    align-items: end; height: 290px; padding: 10px 4px 0;
  }}
  .col-item {{
    display: flex; flex-direction: column; align-items: center; justify-content: flex-end; height: 100%;
    gap: 8px;
  }}
  .col-val {{
    font-family: 'JetBrains Mono', monospace; font-size: 14px; font-weight: 800; color: #e2daf5;
  }}
  .col-item.peak .col-val {{ color: #ffb648; font-size: 16px; }}
  .col-bar {{
    width: 100%; border-radius: 7px 7px 3px 3px;
    background: linear-gradient(180deg, #ff3fa4 0%, #5b3df5 48%, #28e8ff 100%);
    box-shadow: 0 0 18px rgba(40, 232, 255, 0.25);
  }}
  .col-item.peak .col-bar {{
    background: linear-gradient(180deg, #fff1c2 0%, #ffb648 38%, #ff3fa4 100%);
    box-shadow: 0 0 24px rgba(255, 140, 50, 0.55);
  }}
  .col-lbl {{
    font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 700;
    color: #b4aad0; text-align: center; line-height: 1.25; height: 30px;
  }}
  .ftr {{
    display: flex; justify-content: space-between; align-items: center;
    padding-top: 12px; border-top: 1px solid rgba(255,255,255,0.1);
    font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #9c92bc;
  }}
  .ftr .idx {{ color: #ff4fa8; font-weight: 800; font-size: 15px; letter-spacing: 0.1em; }}
</style></head>
<body>
<div class="card">
  <div class="hdr">
    <div class="hdr-l"><span class="slashes">///</span> baremetal</div>
    <div class="hdr-r"><span class="m">QWEN4-35B-A3B &amp; FLASH-NEXT</span><span class="c">M1 ULTRA · 48 GPU CORES</span></div>
  </div>
  <div class="body">
    <div class="art-pane">
      <div class="art-text">
        <div><span class="big-val gta">210.5</span><span class="big-unit gta">tok/s</span></div>
        <div class="big-cap">8-BIT <span>/ SINGLE-USER DECODE · DFLASH 2</span></div>
      </div>
    </div>
    <div class="chart-pane">
      <div>
        <div class="chart-title gta">THE SOLO RUN</div>
        <div class="chart-sub">PEAK SINGLE-USER DECODE (TOK/S) · GREEDY T=0 · --PLE-IO RAM</div>
      </div>
      <div class="cols">
        <div class="col-item peak">
          <div class="col-val">210.5</div>
          <div class="col-bar" style="height: 220px;"></div>
          <div class="col-lbl">oQ8e<br>Code</div>
        </div>
        <div class="col-item">
          <div class="col-val">189.3</div>
          <div class="col-bar" style="height: 198px;"></div>
          <div class="col-lbl">oQ4e<br>Gen</div>
        </div>
        <div class="col-item">
          <div class="col-val">153.3</div>
          <div class="col-bar" style="height: 160px;"></div>
          <div class="col-lbl">oQ4e<br>HTTP</div>
        </div>
        <div class="col-item peak">
          <div class="col-val">140.7</div>
          <div class="col-bar" style="height: 147px;"></div>
          <div class="col-lbl">oQ4e<br>Chat</div>
        </div>
        <div class="col-item">
          <div class="col-val">133.8</div>
          <div class="col-bar" style="height: 140px;"></div>
          <div class="col-lbl">oQ8e<br>Chat</div>
        </div>
        <div class="col-item">
          <div class="col-val">123.5</div>
          <div class="col-bar" style="height: 129px;"></div>
          <div class="col-lbl">oQ8e<br>Oracle</div>
        </div>
        <div class="col-item">
          <div class="col-val">68.0</div>
          <div class="col-bar" style="height: 74px;"></div>
          <div class="col-lbl">Flash<br>74GB</div>
        </div>
      </div>
    </div>
  </div>
  <div class="ftr">
    <div>Interleaved A-B-B-A runs · Apple M1 Ultra 128 GB · DFlash 2 (block=8) &amp; MTP K=3 · 17/17 kernel parity pass</div>
    <div class="idx">01 / 02</div>
  </div>
</div>
</body></html>
"""

UPGRADE_HTML = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
{COMMON_CSS}
  .card {{
    width: 1440px; height: 640px;
    background: linear-gradient(135deg, #150b26 0%, #0d081a 55%, #170c28 100%);
    border: 2px solid rgba(255, 63, 164, 0.38);
    border-radius: 18px;
    padding: 26px 34px;
    display: grid; grid-template-rows: auto 1fr auto; gap: 18px;
    position: relative; overflow: hidden;
  }}
  .hdr {{
    display: flex; justify-content: space-between; align-items: center;
    padding-bottom: 14px; border-bottom: 1px solid rgba(255,255,255,0.12);
    font-family: 'JetBrains Mono', monospace; font-size: 14px; font-weight: 800; letter-spacing: 0.12em;
  }}
  .hdr-l {{ color: #fff; display: flex; align-items: center; gap: 10px; }}
  .slashes {{ color: #28e8ff; font-size: 18px; }}
  .hdr-r {{ display: flex; gap: 18px; }}
  .hdr-r .m {{ color: #ff5cb3; }}
  .hdr-r .c {{ color: #28e8ff; }}

  .body {{
    display: grid; grid-template-columns: 1.02fr 1fr; gap: 34px; align-items: stretch;
  }}
  .art-pane {{
    position: relative; border-radius: 14px; overflow: hidden;
    border: 1px solid rgba(255,63,164,0.45);
    background: url('{CARD_URI}') center center / cover no-repeat;
    display: flex; flex-direction: column; justify-content: flex-end;
    padding: 28px;
  }}
  .art-pane::after {{
    content: ""; position: absolute; inset: 0;
    background: linear-gradient(180deg, rgba(13,8,26,0.05) 0%, rgba(13,8,26,0.42) 55%, rgba(9,6,18,0.92) 100%);
  }}
  .art-text {{ position: relative; z-index: 2; }}
  .big-val {{
    font-size: 98px; font-weight: 900; line-height: 0.88;
    background: linear-gradient(180deg, #fff6e0 0%, #ffb648 52%, #ff3fa4 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 6px 18px rgba(0,0,0,0.85));
  }}
  .big-unit {{
    font-size: 46px; font-weight: 800; color: #28e8ff; margin-left: 10px;
    text-shadow: 0 2px 16px rgba(40,232,255,0.65);
  }}
  .big-cap {{
    margin-top: 10px; font-family: 'JetBrains Mono', monospace;
    font-size: 14px; font-weight: 700; letter-spacing: 0.12em; color: #ff5cb3;
  }}
  .big-cap span {{ color: #d8d0ec; font-weight: 600; }}

  .right-pane {{
    display: flex; flex-direction: column; justify-content: space-between;
    padding: 6px 4px;
  }}
  .chart-title {{
    font-size: 46px; font-weight: 900; letter-spacing: 0.04em;
    color: #fff; line-height: 1;
    border-bottom: 3px solid;
    border-image: linear-gradient(90deg, #28e8ff, #ff3fa4, #ffb648) 1;
    padding-bottom: 10px; margin-bottom: 12px;
  }}
  .rows {{ display: flex; flex-direction: column; gap: 14px; }}
  .row {{ display: flex; flex-direction: column; gap: 5px; }}
  .row-hdr {{
    display: flex; justify-content: space-between; align-items: baseline;
    font-family: 'JetBrains Mono', monospace; font-size: 13px;
  }}
  .row-name {{ color: #e9e3fa; font-weight: 700; }}
  .row-nums {{ display: flex; gap: 12px; align-items: baseline; }}
  .r-base {{ color: #8c82ad; font-size: 12px; }}
  .r-new {{ color: #fff; font-weight: 800; font-size: 15px; }}
  .r-gain {{
    color: #0b0718; background: linear-gradient(90deg, #ffb648, #ff5cb3);
    padding: 1px 8px; border-radius: 99px; font-size: 12px; font-weight: 800;
  }}
  .rail {{
    height: 14px; background: rgba(255,255,255,0.07); border-radius: 99px; overflow: hidden;
    position: relative;
  }}
  .fill-base {{
    position: absolute; left: 0; top: 0; bottom: 0; border-radius: 99px;
    background: rgba(164, 152, 204, 0.32);
  }}
  .fill-v2 {{
    position: absolute; left: 0; top: 0; bottom: 0; border-radius: 99px;
    background: linear-gradient(90deg, #28e8ff 0%, #ff3fa4 62%, #ffb648 100%);
    box-shadow: 0 0 14px rgba(255, 63, 164, 0.45);
  }}
  .ftr {{
    display: flex; justify-content: space-between; align-items: center;
    padding-top: 12px; border-top: 1px solid rgba(255,255,255,0.1);
    font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #9c92bc;
  }}
  .ftr .idx {{ color: #28e8ff; font-weight: 800; font-size: 15px; letter-spacing: 0.1em; }}
</style></head>
<body>
<div class="card">
  <div class="hdr">
    <div class="hdr-l"><span class="slashes">///</span> baremetal</div>
    <div class="hdr-r"><span class="m">V2 METAL KERNELS</span><span class="c">INSPIRED BY SPLASH-M1</span></div>
  </div>
  <div class="body">
    <div class="art-pane">
      <div class="art-text">
        <div><span class="big-val gta">+14.2%</span><span class="big-unit gta">faster</span></div>
        <div class="big-cap">0x6400 REGISTER AMX <span>+ FUSED GDN VERIFY</span></div>
      </div>
    </div>
    <div class="right-pane">
      <div class="chart-title gta">THE V2 SPEEDUP</div>
      <div class="rows">
        <div class="row">
          <div class="row-hdr">
            <span class="row-name">oQ8e · Raw Oracle #1 (64t)</span>
            <div class="row-nums"><span class="r-base">107.7</span><span class="r-new">123.0 t/s</span><span class="r-gain">+14.2%</span></div>
          </div>
          <div class="rail"><div class="fill-v2" style="width: 58.4%;"></div><div class="fill-base" style="width: 51.2%;"></div></div>
        </div>
        <div class="row">
          <div class="row-hdr">
            <span class="row-name">oQ4e · Chat 256-Tok (warm)</span>
            <div class="row-nums"><span class="r-base">125.6</span><span class="r-new">140.5 t/s</span><span class="r-gain">+11.9%</span></div>
          </div>
          <div class="rail"><div class="fill-v2" style="width: 66.8%;"></div><div class="fill-base" style="width: 59.7%;"></div></div>
        </div>
        <div class="row">
          <div class="row-hdr">
            <span class="row-name">oQ4e · Long Prefill Gen (64t)</span>
            <div class="row-nums"><span class="r-base">174.8</span><span class="r-new">188.9 t/s</span><span class="r-gain">+8.1%</span></div>
          </div>
          <div class="rail"><div class="fill-v2" style="width: 89.7%;"></div><div class="fill-base" style="width: 83.0%;"></div></div>
        </div>
        <div class="row">
          <div class="row-hdr">
            <span class="row-name">oQ8e · Chat 256-Tok (warm)</span>
            <div class="row-nums"><span class="r-base">124.2</span><span class="r-new">133.5 t/s</span><span class="r-gain">+7.5%</span></div>
          </div>
          <div class="rail"><div class="fill-v2" style="width: 63.4%;"></div><div class="fill-base" style="width: 59.0%;"></div></div>
        </div>
        <div class="row">
          <div class="row-hdr">
            <span class="row-name">oQ8e · Code quicksort (128t)</span>
            <div class="row-nums"><span class="r-base">196.8</span><span class="r-new">209.8 t/s</span><span class="r-gain">+6.6%</span></div>
          </div>
          <div class="rail"><div class="fill-v2" style="width: 99.6%;"></div><div class="fill-base" style="width: 93.5%;"></div></div>
        </div>
      </div>
    </div>
  </div>
  <div class="ftr">
    <div>Zero threadgroup smem in Q8 verify · 90 → 30 GDN dispatches/round · 1.6x lower FP32 error · MTLResidencySet</div>
    <div class="idx">02 / 02</div>
  </div>
</div>
</body></html>
"""

def main():
    jobs = [
        ("gta-hero.png", HERO_HTML, 1600, 740),
        ("gta-solo-run.png", SOLO_HTML, 1440, 640),
        ("gta-upgrade.png", UPGRADE_HTML, 1440, 640),
    ]
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for name, html, w, h in jobs:
            page = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=1)
            page.set_content(html, wait_until="networkidle")
            page.wait_for_timeout(300)
            out = ASSETS / name
            page.screenshot(path=str(out), omit_background=True)
            print(f"Rendered {out} ({out.stat().st_size / 1024:.0f} KB)")
            page.close()
        browser.close()

if __name__ == "__main__":
    main()
