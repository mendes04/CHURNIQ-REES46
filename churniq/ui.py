"""Presentation-only elements for CHURNIQ's business-first Streamlit interface.

Keep these helpers independent of the research pipeline. All dynamic values
are HTML-escaped, and no metric is fabricated or silently computed here.
"""
from __future__ import annotations

from html import escape
from churniq.language import translate as tr


CSS = """

<style>
:root{--ink:#f2f5f5;--sub:#acb8bb;--line:#30383c;--panel:#191f22;--mint:#54dfc2}
[data-testid=stApp]{background:#101416;color:var(--ink);font-variant-numeric:tabular-nums}
[data-testid=stSidebar]{background:#14191c;border-right:1px solid #2b3235}
[data-testid=stHeader]{background:#101416}
.block-container{max-width:1440px;padding-top:4rem;padding-bottom:2rem}
.cq-brand-title{font-size:1.32rem;font-weight:750;letter-spacing:-.04em;display:flex;align-items:center}
.cq-brand-title:before{content:"";width:24px;height:24px;background:conic-gradient(var(--mint) 70%,transparent 70% 76%,#ffab69 76%);mask:radial-gradient(circle,transparent 39%,black 41%);border-radius:50%;margin-right:10px}
.cq-brand-title span{color:var(--mint)}
.cq-brand-caption,.cq-eyebrow{font-size:.7rem;letter-spacing:.13em;font-weight:600;color:var(--sub)}
.cq-brand-caption{margin:6px 0 22px}
[data-testid=stSidebar] [role=radiogroup]{gap:4px;width:100%}
[data-testid=stSidebar] [role=radiogroup] label{padding:9px 12px;border-radius:7px;min-width:100%;align-self:stretch;color:#ced7da}
[data-testid=stSidebar] [role=radiogroup] label>span+div>div:first-child{display:none}
[data-testid=stSidebar] [role=radiogroup] label:hover{background:#22292c}
[data-testid=stSidebar] [role=radiogroup] label:has(input:checked){background:#203937;color:#83f7df;box-shadow:inset 3px 0 var(--mint)}
[data-testid=stSidebar] label:focus-within,.stButton button:focus-visible{outline:2px solid var(--mint)}
.stButton button{border-radius:8px;min-height:40px;border:1px solid #3b474b;background:#20272b}
.stButton button[kind=primary]{background:#60e3c6;color:#0d2522;border-color:#60e3c6;font-weight:650}
.stButton button:hover:enabled{border-color:var(--mint);color:var(--mint)}
.stButton button[kind=primary]:hover:enabled{background:#95f5de;color:#09261f}
.cq-hero h1{padding:0;margin:3px 0;font-size:clamp(1.65rem,3vw,2.25rem);font-weight:620;letter-spacing:-.04em;line-height:1.2}
.cq-hero p,.cq-section-description,.cq-card-description,.cq-inline-guide{font-size:.9rem;line-height:1.5;color:var(--sub);margin:4px 0}
.cq-section-title,.cq-card-title,.cq-chart-title{font-size:1rem;font-weight:600;letter-spacing:-.01em}
.cq-grid,.cq-charts{display:grid;gap:12px;container-type:inline-size}
.cq-grid-4{grid-template-columns:repeat(4,1fr)}.cq-grid-3{grid-template-columns:repeat(3,1fr)}.cq-grid-2{grid-template-columns:repeat(2,1fr)}
.cq-card,.cq-chart,[data-testid=stMetric]{background:var(--panel);border:1px solid #2b3438;border-radius:13px;padding:17px;min-width:0}
.cq-card-icon{display:none}
.cq-card-label,.cq-chart small,.cq-axis{font-size:.82rem;color:#bdc7cb}
.cq-card-value{font-size:clamp(1.6rem,2.4vw,2.1rem);letter-spacing:-.045em;font-weight:560;margin:3px 0}
.cq-card[data-tone=rose] .cq-card-value{color:#ffac78}
.cq-card[data-tone=teal] .cq-card-value{color:var(--mint)}
.cq-card-description{font-size:.82rem;margin:0}
.cq-charts{grid-template-columns:1.4fr 1fr}
.cq-hist{height:123px;display:flex;align-items:end;gap:1%;margin:18px 0 6px;background:repeating-linear-gradient(to top,#30383b 0 1px,transparent 1px 25%)}
.cq-bin{flex:1;position:relative;height:100%;display:flex;align-items:end}
.cq-bin i{width:100%;background:linear-gradient(to top,color-mix(in srgb,var(--bar) 40%,transparent),var(--bar));border-radius:3px 3px 0 0;transform-origin:bottom}
.cq-bin:hover,.cq-bin:focus{background:#ffffff13}
.cq-bin span{display:none;position:absolute;top:0;left:50%;transform:translateX(-50%);background:#060a0c;padding:6px 9px;white-space:nowrap;border-radius:6px;z-index:2;font-size:.78rem}
.cq-bin:hover span,.cq-bin:focus span{display:block}
.cq-bin:nth-child(-n+5) span{left:0;transform:none}.cq-bin:nth-last-child(-n+5) span{left:auto;right:0;transform:none}
.cq-axis,.cq-key div{display:flex;justify-content:space-between}
.cq-share{display:flex;align-items:center;gap:20px;min-height:166px}
.cq-donut{display:grid;place-items:center;width:38%;max-width:146px;aspect-ratio:1;border-radius:50%}
.cq-donut div{display:grid;place-content:center;text-align:center;width:77%;aspect-ratio:1;border-radius:50%;background:var(--panel);font-size:1.4rem;font-weight:600}
.cq-key{flex:1;font-size:.85rem}
.cq-key div{align-items:center;gap:6px;padding:8px 0;border-bottom:1px solid var(--line)}
.cq-key b{margin-left:auto}.cq-key i{width:8px;height:8px;border-radius:2px}
.cq-table{width:100%;border-collapse:collapse;font-size:.88rem}
.cq-table td,.cq-table th{text-align:left;padding:10px 8px;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
.cq-table th{font-weight:500;color:var(--sub);font-size:.79rem}
.cq-table td:last-child,.cq-table th:last-child{text-align:right}
.cq-table tr:hover td{background:#1e272a}
.cq-track{display:inline-block;height:5px;border-radius:4px;width:52%;background:#323b40;margin-right:10px;vertical-align:middle}
.cq-track i{display:block;height:100%;border-radius:inherit}
@media(max-width:1110px){.cq-charts{grid-template-columns:1fr}.cq-grid-4{grid-template-columns:1fr 1fr}.cq-share{min-height:125px}.cq-donut{max-width:112px}.cq-grid-3{grid-template-columns:1fr}}
@media(max-width:620px){.cq-grid-2{grid-template-columns:1fr}.cq-card,.cq-chart{padding:12px}.cq-track{display:none}.cq-table td,.cq-table th{padding:8px 3px;font-size:.78rem}.cq-share{gap:12px}}
.cq-grid{margin-bottom:13px}
[data-testid=stSidebar] [role=radiogroup]>div{width:100%}
@media(min-width:768px) and (max-width:1110px){
    [data-testid=stSidebar][aria-expanded=true]{min-width:218px!important;max-width:218px!important}
    [data-testid=stSidebar] [role=radiogroup] label{padding:8px}
    .cq-grid-4{grid-template-columns:repeat(4,minmax(0,1fr));gap:7px}
    .cq-grid-4 .cq-card{padding:12px 9px}
    .cq-card-description,.cq-card-label{font-size:.76rem}
    .cq-charts{grid-template-columns:1.2fr 1fr;gap:8px}
    .cq-chart{padding:13px}
    .cq-share{gap:10px;min-height:142px}
    .cq-key{font-size:.76rem}
    .cq-donut{width:35%}
    .cq-donut div{font-size:1.1rem}
    .cq-chart small{font-size:.75rem}
    .cq-hist{height:108px}
}
@media(prefers-reduced-motion:no-preference){
.cq-bin i{animation:rise .55s ease-out}.cq-hero,.cq-charts{animation:appear .32s ease-out}
.stButton button,[data-testid=stSidebar] label{transition:background .18s,color .18s}
@keyframes rise{from{transform:scaleY(0)}}@keyframes appear{from{opacity:.4;transform:translateY(4px)}}}

/* Frosted panels over a fixed, low-contrast blue background. */
[data-testid=stApp]{
 background:radial-gradient(ellipse at 38% 5%,#1a485b 0,transparent 46%),
 radial-gradient(ellipse at 96% 35%,#273754,transparent 51%),#090f17;
 background-attachment:fixed;--sub:#c2d2db;--line:#aaccdd24;--panel:#142330}
[data-testid=stHeader]{background:linear-gradient(#080e17c9,transparent)}
[data-testid=stSidebar]{background:linear-gradient(165deg,#0c1623f5,#0b111ae8);
 border-right:1px solid #bad9ff24;backdrop-filter:blur(24px)}
[data-testid=stSidebar] [data-testid=stSidebarUserContent]{padding:1rem 1rem 2rem}
[data-testid=stSidebar] [role=radiogroup]{
 padding:7px;border-radius:20px;background:#050d1866;border:1px solid #c0deff16;
 box-shadow:0 12px 45px #030b151f;gap:4px}
[data-testid=stSidebar] [role=radiogroup] label{
 width:100%!important;min-width:100%;border:1px solid transparent;
 padding:10px 12px;border-radius:13px;color:#c0d2de}
[data-testid=stSidebar] [role=radiogroup] label p{font-weight:540;font-size:.92rem;display:flex;align-items:center;gap:9px}
[data-testid=stSidebar] [role=radiogroup] label span[data-testid=stIconMaterial]{font-size:20px;color:#8dd4dc}
[data-testid=stSidebar] [role=radiogroup] label:has(input:checked){
 background:linear-gradient(105deg,#51eac338,#5092c22b);color:#ccfff6;
 border-color:#71efd347;box-shadow:inset 0 1px #fff2,0 5px 18px #06141c55}
[data-testid=stSidebar] [role=radiogroup] label:hover{background-color:#98c6ed17}
.cq-card,.cq-chart,[data-testid=stMetric],.cq-signals,.cq-table{
 background:linear-gradient(132deg,#bddeff16,#7098bb08),#101e2b88;
 border:1px solid #c7e9ff26;border-radius:18px;backdrop-filter:blur(24px) saturate(135%);
 box-shadow:inset 0 1px #ffffff0e,0 10px 28px #0002}
.cq-table{border-collapse:separate;border-spacing:0;overflow:hidden}
.cq-card-label,.cq-chart small,.cq-axis{color:#cbdce5}
.cq-card-label{font-weight:600}
.cq-card-value{font-weight:660;font-size:clamp(1.55rem,2.4vw,2.25rem)}
.cq-eyebrow{color:#93eddf}.cq-section-title{font-size:1.18rem;letter-spacing:-.02em}
.cq-section{margin-top:6px}
.stButton button{background:#b4d7ff12;border:1px solid #abd5ef40;border-radius:12px;min-height:44px}
.stButton button:hover:enabled{background:#6be5d627}
.st-key-home_explain_button button,.st-key-home_global button{min-height:56px;font-weight:700}
.st-key-home_global button{background:linear-gradient(115deg,#5183b950,#447bb924);color:#d5efff;border-color:#9ed5ff88}
.cq-signals{padding:14px 18px}
.cq-signal{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(70px,1fr) 76px;align-items:center;gap:10px;
 font-size:.87rem;padding:10px 0;border-bottom:1px solid var(--line)}
.cq-signal:last-child{border:none}.cq-signal b{text-align:right;font-weight:600}
.cq-impact{position:relative;height:10px;background:#080f184d;border-radius:4px}
.cq-impact:after{content:"";position:absolute;border-left:1px solid #fff9;height:16px;left:50%;top:-3px}
.cq-impact i{position:absolute;height:100%;border-radius:3px}
@media(max-width:1110px) and (min-width:768px){
 [data-testid=stSidebar]:not([aria-expanded=false]){max-width:236px!important;min-width:236px!important}
 [data-testid=stSidebar] [role=radiogroup] label{padding:9px 6px}}
@media(prefers-reduced-motion:no-preference){
 [data-testid=stSidebar] [role=radiogroup] label:hover{transform:translateX(2px)}
 [data-testid=stSidebar] [role=radiogroup] label{transition:transform .18s ease,background .2s ease}
 .cq-signals{animation:appear .3s ease-out}}
.st-key-profile_view [role=radiogroup]{display:flex;gap:5px;padding:5px;background:#0915249c;
 border-radius:14px;border:1px solid #c7e9ff26;flex-wrap:wrap}
.st-key-profile_view label{flex:1;justify-content:center;margin:0;padding:9px 7px;border-radius:10px;white-space:nowrap}
.st-key-profile_view label>span+div>div:first-child{display:none}
.st-key-profile_view label:has(input:checked){background:#61dfca27;box-shadow:inset 0 0 0 1px #6beadc69;color:#96f5df}
.st-key-profile_view label:hover{background:#b4d7ff18}
.st-key-profile_view label:focus-within{outline:2px solid var(--mint)}
</style>

"""


def _safe(value: object) -> str:
    return escape(str(value), quote=True)


def hero(eyebrow: str, title: str, description: str) -> str:
    return (
        '<section class="cq-hero">'
        f'<div class="cq-eyebrow">{_safe(eyebrow)}</div>'
        f'<h1>{_safe(title)}</h1><p>{_safe(description)}</p>'
        '</section>'
    )


def section(title: str, description: str = "") -> str:
    return (
        '<div class="cq-section">'
        f'<div class="cq-section-title">{_safe(title)}</div>'
        + (f'<div class="cq-section-description">{_safe(description)}</div>'
           if description else "")
        + '</div>'
    )


def cards(items: list[dict], columns: int = 3, *, metric: bool = False) -> str:
    if columns not in (2, 3, 4):
        raise ValueError("Card columns must be 2, 3, or 4.")
    tiles = []
    for item in items:
        tone = item.get("tone", "purple")
        if tone not in {"purple", "rose", "teal", "amber"}:
            tone = "purple"
        icon = _safe(item.get("icon", "◆"))
        label = _safe(item["label"])
        desc = _safe(item.get("description", ""))
        if metric:
            contents = (
                f'<div class="cq-card-label">{label}</div>'
                f'<div class="cq-card-value">{_safe(item["value"])}</div>'
            )
        else:
            contents = f'<div class="cq-card-title">{label}</div>'
        tiles.append(
            f'<article class="cq-card" data-tone="{tone}">'
            f'<div class="cq-card-icon" aria-hidden="true">{icon}</div>'
            + contents
            + f'<div class="cq-card-description">{desc}</div>'
            + '</article>'
        )
    return f'<div class="cq-grid cq-grid-{columns}">' + "".join(tiles) + '</div>'


def guide(title: str, description: str) -> str:
    return (
        '<div class="cq-inline-guide">'
        f'<strong>{_safe(title)}</strong> {_safe(description)}'
        '</div>'
    )

COLORS = {"High": "#ffa36c", "Moderate": "#e4cc82", "Low": "#54dfc2"}


def distribution(result, summary):
    """Plot equal-width score intervals with the same boundaries as the model."""
    counts = [0] * 20
    for risk in result["predicted_no_purchase_risk"]:
        counts[min(19, int(risk * 20))] += 1
    bars = []
    for i, count in enumerate(counts):
        color = COLORS["Low" if i < 8 else "Moderate" if i < 14 else "High"]
        end = "100" if i == 19 else f"&lt;{5*i+5}"
        label = f"{5*i}–{end} · {count:,} {tr('records')}"
        bars.append(
            f'<div class="cq-bin" tabindex="0" aria-label="{label}">'
            f'<i style="height:{count/max(counts)*100:.4f}%;--bar:{color}"></i>'
            f'<span>{label}</span></div>'
        )
    total = summary["records"]
    high = summary["high"] / total * 100
    mid = high + summary["moderate"] / total * 100
    key = "".join(
        f'<div><i style="background:{COLORS[group]}"></i>{tr(label)}<b>{summary[group.lower()]:,}</b></div>'
        for group, label in [("High", "Needs attention"), ("Moderate", "Monitor"), ("Low", "Lower priority")]
    )
    return (
        '<div class="cq-charts"><section class="cq-chart">'
        f'<div class="cq-chart-title">{tr("Risk score distribution")}</div>'
        f'<small>{tr("Records per 5 points · Peak")} {max(counts):,}</small>'
        f'<div class="cq-hist">{"".join(bars)}</div>'
        '<div class="cq-axis"><span>0</span><span>25</span><span>50</span><span>75</span><span>100</span></div>'
        f'</section><section class="cq-chart"><div class="cq-chart-title">{tr("Review priority")}</div>'
        f'<small>{tr("Monitor from 40 · Needs attention from 70")}</small><div class="cq-share">'
        f'<div class="cq-donut" style="background:conic-gradient({COLORS["High"]} {high}%,'
        f'{COLORS["Moderate"]} {high}% {mid}%,{COLORS["Low"]} {mid}%)">'
        f'<div>{total:,}<small>{tr("records")}</small></div></div><div class="cq-key">{key}</div></div></section></div>'
    )


def review_table(view):
    rows = []
    for customer, priority, score, flag in view.iloc[:5].itertuples(index=False, name=None):
        color = {"Needs attention": COLORS["High"], "Keep an eye on": COLORS["Moderate"]}.get(priority, COLORS["Low"])
        rows.append(
            f'<tr><td>{_safe(customer)}</td><td style="color:{color}">{_safe(tr(priority))}</td>'
            f'<td>{_safe(tr(flag))}</td><td><span class="cq-track"><i style="width:{float(score)}%;'
            f'background:{color}"></i></span>{float(score):.1f}</td></tr>'
        )
    return (
        f'<table class="cq-table"><thead><tr><th>{tr("Customer ID")}</th><th>{tr("Priority")}</th>'
        f'<th>{tr("Churn flag")}</th><th>{tr("Score / 100")}</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>"
    )

def signal_bars(frame):
    """Draw signed local SHAP bars around zero, using a common absolute scale."""
    scale = max(float(frame["contribution_log_odds"].abs().max()), 1e-12)
    rows = []
    for _, row in frame.iterrows():
        value = float(row["contribution_log_odds"])
        color = "#ffa36c" if value > 0 else "#54dfc2"
        edge = "left" if value > 0 else "right"
        direction = "Raises" if value > 0 else "Lowers" if value < 0 else "Neutral"
        rows.append(
            f'<div class="cq-signal"><span>{_safe(row["Shopping signal"])}</span>'
            f'<div class="cq-impact" title="{value:+.4f} log-odds"><i style="{edge}:50%;'
            f'width:{abs(value)/scale*50:.3f}%;background:{color}"></i></div>'
            f'<b style="color:{color}">{tr(direction)}</b></div>'
        )
    return '<div class="cq-signals">' + "".join(rows) + '</div>'
