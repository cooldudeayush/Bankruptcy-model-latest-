"""Look and feel of the Streamlit app: styles and small HTML blocks. No model logic lives here.

Every string passed into these helpers comes from the app or the model metadata, never from user input.
"""
import streamlit as st

CSS = """
<style>
:root {
  --ink: #101a33; --muted: #5d6882; --line: #e3e8f3; --card: #ffffff;
  --brand: #4f5bd5; --brand-2: #1fa2d6;
  --low: #12a678; --medium: #e69a17; --high: #e0454c;
  --shadow: 0 1px 2px rgba(16,26,51,.05), 0 10px 28px -14px rgba(16,26,51,.18);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { max-width: 1180px; padding-top: 3.2rem; padding-bottom: 4rem; }

@keyframes rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes drift { 0%, 100% { transform: translate(0, 0); } 50% { transform: translate(-30px, 18px); } }
@keyframes slide { from { left: 0; } }
@keyframes grow { from { width: 0; } }

/* ---------- hero ---------- */
.hero {
  position: relative; overflow: hidden; border-radius: 22px; padding: 2rem 2.2rem; color: #fff; margin-bottom: .9rem;
  background: linear-gradient(120deg, #151f4a 0%, #31399a 55%, #146c9c 100%);
  box-shadow: 0 18px 40px -18px rgba(31,41,110,.6); animation: rise .5s ease both;
}
.hero::after {
  content: ""; position: absolute; width: 340px; height: 340px; right: -80px; top: -150px; border-radius: 50%;
  background: radial-gradient(circle, rgba(94,231,255,.38), transparent 68%); animation: drift 11s ease-in-out infinite;
}
.hero h1 { color: #fff; margin: 0 0 .5rem; padding: 0; font-size: clamp(1.7rem, 3.4vw, 2.5rem); letter-spacing: -.02em; }
.hero p { color: #dbe3ff; margin: 0; max-width: 760px; line-height: 1.6; }
.hero p b { color: #fff; }
.chips { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1.2rem; }
.chip {
  padding: .34rem .8rem; border-radius: 999px; font-size: .82rem; color: #fff;
  background: rgba(255,255,255,.11); border: 1px solid rgba(255,255,255,.2); transition: background .2s, transform .2s;
}
.chip:hover { background: rgba(255,255,255,.22); transform: translateY(-2px); }

/* ---------- tabs ---------- */
[data-testid="stTabs"] [role="tablist"] { gap: .4rem; }
[data-testid="stTabs"] [role="tab"] { padding: .4rem 1rem; border-radius: 10px 10px 0 0; transition: background .2s; }
[data-testid="stTabs"] [role="tab"]:hover { background: #e9edfb; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { background: #e4e8fd; }

/* ---------- cards ---------- */
[class*="st-key-card_"] {
  background: var(--card); border: 1px solid var(--line); border-radius: 18px; padding: 1.3rem 1.4rem;
  box-shadow: var(--shadow); animation: rise .45s ease both;
}
[data-testid="stMain"] [data-testid="stMetric"] {
  background: #f6f8fe; border: 1px solid var(--line); border-radius: 14px; padding: .85rem 1rem;
  transition: transform .2s, box-shadow .2s;
}
[data-testid="stMain"] [data-testid="stMetric"]:hover { transform: translateY(-3px); box-shadow: var(--shadow); }

/* ---------- buttons ---------- */
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button { transition: transform .18s, box-shadow .18s, filter .18s; }
[data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover { transform: translateY(-2px); }
[data-testid="stMain"] button[kind="primary"] {
  background: linear-gradient(100deg, var(--brand), var(--brand-2)); border: 0; min-height: 3.1rem;
  box-shadow: 0 10px 22px -10px rgba(79,91,213,.75);
}
[data-testid="stMain"] button[kind="primary"]:hover { filter: brightness(1.08); box-shadow: 0 16px 28px -12px rgba(79,91,213,.85); }
[data-testid="stMain"] button[kind="primary"] p { font-size: 1.04rem; font-weight: 600; }

/* ---------- form ---------- */
[data-testid="stMain"] [data-testid="stNumberInput"] [data-testid="stWidgetLabel"] { min-height: 2.9rem; align-items: flex-end; }
.filled { display: flex; align-items: center; gap: .8rem; color: var(--muted); font-size: .86rem; margin: .2rem 0 .4rem; }
.track { flex: 1; height: 8px; border-radius: 99px; background: #e8ecf7; overflow: hidden; }
.track span { display: block; height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--brand), var(--brand-2)); animation: grow .6s ease both; }

/* ---------- risk meter ---------- */
.meter { --accent: var(--low); padding: .4rem 0 .2rem; }
.meter.medium { --accent: var(--medium); }
.meter.high { --accent: var(--high); }
.meter-top { display: flex; align-items: baseline; justify-content: space-between; flex-wrap: wrap; gap: .5rem; }
.meter-value { font-size: 3rem; font-weight: 700; line-height: 1.1; color: var(--accent); letter-spacing: -.03em; }
.badge { padding: .35rem .9rem; border-radius: 999px; font-weight: 600; color: #fff; background: var(--accent); }
.scale { position: relative; margin: 1.1rem 0 .55rem; }
.zones { display: flex; height: 16px; border-radius: 99px; overflow: hidden; }
.zones span { height: 100%; transition: filter .2s; }
.zones span:hover { filter: brightness(1.1) saturate(1.3); }
.marker {
  position: absolute; top: -6px; width: 6px; height: 28px; margin-left: -3px; border-radius: 6px;
  background: var(--ink); box-shadow: 0 0 0 3px #fff; animation: slide 1s cubic-bezier(.2,.8,.2,1) both;
}
.legend { display: flex; flex-wrap: wrap; gap: 1.1rem; font-size: .82rem; color: var(--muted); }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: .4rem; }

/* ---------- step cards ---------- */
.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: .8rem; margin: .3rem 0 1rem; }
.step { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.1rem; box-shadow: var(--shadow); transition: transform .2s, border-color .2s; }
.step:hover { transform: translateY(-4px); border-color: var(--brand); }
.step em { display: inline-grid; place-items: center; width: 28px; height: 28px; border-radius: 9px; font-style: normal; font-weight: 700; color: #fff; background: linear-gradient(135deg, var(--brand), var(--brand-2)); }
.step strong { display: block; margin: .6rem 0 .25rem; color: var(--ink); }
.step span { font-size: .86rem; color: var(--muted); line-height: 1.5; display: block; }

/* ---------- sidebar ---------- */
.st-key-horizon [role="radiogroup"], .st-key-missing [role="radiogroup"] { gap: .4rem; width: 100%; }
.st-key-horizon [role="radiogroup"] label, .st-key-missing [role="radiogroup"] label {
  width: 100%; margin: 0; padding: .55rem .75rem; border-radius: 11px;
  background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.1); transition: background .2s, transform .2s, border-color .2s;
}
.st-key-horizon [role="radiogroup"] label:hover, .st-key-missing [role="radiogroup"] label:hover { background: rgba(255,255,255,.12); transform: translateX(3px); }
.st-key-horizon [role="radiogroup"] label:has(input:checked), .st-key-missing [role="radiogroup"] label:has(input:checked) {
  background: rgba(125,140,255,.28); border-color: #8c9bff;
}
[data-testid="stSidebar"] [data-testid="stMetric"] { background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.1); border-radius: 12px; padding: .6rem .75rem; }
[data-testid="stSidebar"] [data-testid="stMetricValue"] { font-size: 1.55rem; }
[data-testid="stSidebar"] [data-testid="stMetricLabel"] * { white-space: normal; overflow: visible; text-overflow: clip; font-size: .78rem; }
[data-testid="stSidebar"] [data-testid="stMetricLabel"] { min-height: 2.5rem; }
.st-key-horizon *:has([role="radiogroup"]), .st-key-missing *:has([role="radiogroup"]),
.st-key-horizon [data-testid="stElementContainer"], .st-key-missing [data-testid="stElementContainer"] { width: 100% !important; }
.st-key-horizon [role="radiogroup"] > *, .st-key-missing [role="radiogroup"] > * { width: 100%; }

@media (max-width: 640px) { .hero { padding: 1.4rem 1.3rem; } .meter-value { font-size: 2.3rem; } }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }
</style>
"""


def inject_styles():
    st.markdown(CSS, unsafe_allow_html=True)


def _html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def hero(title, text_html, chips):
    chip_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
    _html(f'<div class="hero"><h1>{title}</h1><p>{text_html}</p><div class="chips">{chip_html}</div></div>')


def filled_bar(filled, total):
    _html(f'<div class="filled"><span>{filled} of {total} ratios filled in</span>'
          f'<div class="track"><span style="width:{100 * filled / total:.0f}%"></span></div></div>')


def risk_meter(p, probability_text, level, medium, high):
    """A Low / Medium / High scale with a marker at the company's probability."""
    position = min(max(float(p), 0.0), 1.0) * 100
    _html(
        f'<div class="meter {level.lower()}">'
        f'<div class="meter-top"><span class="meter-value">{probability_text.replace("<", "&lt;")}</span>'
        f'<span class="badge">{level} risk</span></div>'
        f'<div class="scale"><div class="zones">'
        f'<span style="width:{medium * 100:.1f}%;background:#a9e3cf" title="Low: under {medium:.0%}"></span>'
        f'<span style="width:{(high - medium) * 100:.1f}%;background:#fbdc9c" title="Medium: {medium:.0%} to {high:.0%}"></span>'
        f'<span style="width:{(1 - high) * 100:.1f}%;background:#f5b5b8" title="High: {high:.0%} and above"></span>'
        f'</div><div class="marker" style="left:{position:.2f}%"></div></div>'
        f'<div class="legend"><span><i style="background:#a9e3cf"></i>Low: under {medium:.0%}</span>'
        f'<span><i style="background:#fbdc9c"></i>Medium: {medium:.0%} to {high:.0%}</span>'
        f'<span><i style="background:#f5b5b8"></i>High: {high:.0%} and above</span></div></div>'
    )


def steps(items):
    """Numbered cards. `items` is a list of (title, description)."""
    cards = "".join(f'<div class="step"><em>{i}</em><strong>{title}</strong><span>{text}</span></div>'
                    for i, (title, text) in enumerate(items, 1))
    _html(f'<div class="steps">{cards}</div>')
