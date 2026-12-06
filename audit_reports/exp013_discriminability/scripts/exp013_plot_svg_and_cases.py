import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

OUT13 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp013_discriminability")
FIG_DIR = OUT13 / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

pairs = json.loads((OUT13 / "exp013_labeled_pairs_with_sim.json").read_text(encoding="utf-8-sig"))
metrics = json.loads((OUT13 / "exp013_metrics.json").read_text(encoding="utf-8-sig"))

SLICES = [
    ("webshop/task", "WebShop Task (thr=0.35)", 0.35),
    ("webshop/step", "WebShop Step (thr=0.35)", 0.35),
    ("alfworld/task", "ALFWorld Task (thr=0.35)", 0.35),
    ("alfworld/step", "ALFWorld Step (thr=0.35)", 0.35),
    ("search_qa/task", "Search-QA Task (thr=0.35)", 0.35),
    ("search_qa/step", "Search-QA Step (thr=0.25)", 0.25),
]

def qval(s, p):
    idx = p * (len(s) - 1)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return s[lo] if lo == hi else s[lo] + (idx - lo) * (s[hi] - s[lo])

# 1. Generate exp013_sim_distributions.svg (2x3 grid of box+strip plots)
W, H = 1260, 760
pw, ph = 370, 290
pad_l, pad_t = 65, 75
gx, gy = 45, 75
colors = {2: "#2ca02c", 1: "#ff7f0e", 0: "#d62728"}
lbl_short = {2: "App(2)", 1: "Part(1)", 0: "Inapp(0)"}

svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#ffffff;font-family:Arial,sans-serif">']
svg.append(f'<text x="{W/2}" y="32" text-anchor="middle" font-size="18" font-weight="bold" fill="#111">EXP-013: Cosine Similarity Distributions by Blind Applicability Label (Active A)</text>')

y_min, y_max = 0.0, 0.78
for idx, (sname, title, thr) in enumerate(SLICES):
    r, c = divmod(idx, 3)
    x0 = pad_l + c * (pw + gx)
    y0 = pad_t + r * (ph + gy)
    dom, pool = sname.split("/")
    sub = [p for p in pairs if p["domain"] == dom and p["pool"] == pool]
    auc_v = metrics["slices"][sname]["roc_auc_2_vs_0"]
    auc_txt = f"AUC(2v0)={auc_v:.3f}" if auc_v is not None else "AUC(2v0)=N/A"

    # Frame
    svg.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#ccc" stroke-width="1"/>')
    svg.append(f'<text x="{x0+pw/2}" y="{y0-22}" text-anchor="middle" font-size="13" font-weight="bold" fill="#222">{escape(title)}</text>')
    svg.append(f'<text x="{x0+pw/2}" y="{y0-7}" text-anchor="middle" font-size="11" fill="#555">{escape(auc_txt)}</text>')

    def sy(v):
        return y0 + ph - ((v - y_min) / (y_max - y_min)) * ph

    # Y grid & ticks
    for tick in [0.0, 0.2, 0.4, 0.6, 0.75]:
        yt = sy(tick)
        svg.append(f'<line x1="{x0}" y1="{yt:.1f}" x2="{x0+pw}" y2="{yt:.1f}" stroke="#e5e5e5" stroke-width="1"/>')
        svg.append(f'<text x="{x0-6}" y="{yt+4:.1f}" text-anchor="end" font-size="10" fill="#555">{tick:.2f}</text>')

    # Threshold line
    yth = sy(thr)
    svg.append(f'<line x1="{x0}" y1="{yth:.1f}" x2="{x0+pw}" y2="{yth:.1f}" stroke="#1f77b4" stroke-width="1.5" stroke-dasharray="5,4"/>')
    svg.append(f'<text x="{x0+pw-4}" y="{yth-4:.1f}" text-anchor="end" font-size="9.5" fill="#1f77b4">thr={thr}</text>')

    # 3 label columns
    for li, lbl in enumerate([2, 1, 0]):
        cx = x0 + (li + 0.5) * (pw / 3.0)
        vals = sorted([p["sim"] for p in sub if p["label"] == lbl])
        svg.append(f'<text x="{cx:.1f}" y="{y0+ph+15}" text-anchor="middle" font-size="10.5" fill="#222">{lbl_short[lbl]}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{y0+ph+28}" text-anchor="middle" font-size="9.5" fill="#666">(n={len(vals)})</text>')
        if not vals:
            continue
        col = colors[lbl]
        p10, p25, med, p75, p90 = qval(vals, 0.10), qval(vals, 0.25), qval(vals, 0.50), qval(vals, 0.75), qval(vals, 0.90)
        bw = 44
        # Whiskers p10-p90
        svg.append(f'<line x1="{cx:.1f}" y1="{sy(p90):.1f}" x2="{cx:.1f}" y2="{sy(p10):.1f}" stroke="{col}" stroke-width="1.5"/>')
        # Box p25-p75
        top_b, bot_b = sy(p75), sy(p25)
        svg.append(f'<rect x="{cx-bw/2:.1f}" y="{top_b:.1f}" width="{bw}" height="{max(1.5, bot_b-top_b):.1f}" fill="{col}" fill-opacity="0.30" stroke="{col}" stroke-width="1.5"/>')
        # Median line
        svg.append(f'<line x1="{cx-bw/2:.1f}" y1="{sy(med):.1f}" x2="{cx+bw/2:.1f}" y2="{sy(med):.1f}" stroke="#111" stroke-width="2.2"/>')
        # Jittered points (deterministic)
        step_show = max(1, len(vals) // 80)
        for j, v in enumerate(vals[::step_show]):
            jx = cx + (((j * 37) % 29) - 14) * 1.1
            svg.append(f'<circle cx="{jx:.1f}" cy="{sy(v):.1f}" r="2.2" fill="{col}" fill-opacity="0.55"/>')

svg.append("</svg>")
(FIG_DIR / "exp013_sim_distributions.svg").write_text("\n".join(svg), encoding="utf-8")

# 2. Generate exp013_pr_curves.svg (2x3 diagnostic PR curves)
svg2 = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#ffffff;font-family:Arial,sans-serif">']
svg2.append(f'<text x="{W/2}" y="32" text-anchor="middle" font-size="18" font-weight="bold" fill="#111">EXP-013: Diagnostic Precision-Recall Curves (Active A, Strictly Over Labeled Pairs)</text>')

for idx, (sname, title, thr) in enumerate(SLICES):
    r, c = divmod(idx, 3)
    x0 = pad_l + c * (pw + gx)
    y0 = pad_t + r * (ph + gy)
    s = metrics["slices"][sname]
    pts = s["pr_curve_pts"]
    base_rate = s["pos_rate_in_labeled_pct"] / 100.0
    ap = s["pr_auc_2_vs_rest"]
    ct = s["cur_thresh"]

    svg2.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#ccc" stroke-width="1"/>')
    ap_str = f"PR-AUC={ap:.3f}, base={base_rate*100:.1f}%" if ap is not None else "N/A"
    svg2.append(f'<text x="{x0+pw/2}" y="{y0-22}" text-anchor="middle" font-size="13" font-weight="bold" fill="#222">{escape(title)}</text>')
    svg2.append(f'<text x="{x0+pw/2}" y="{y0-7}" text-anchor="middle" font-size="11" fill="#555">{escape(ap_str)}</text>')

    def px(v): return x0 + v * pw
    def py(v): return y0 + ph - v * ph

    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        svg2.append(f'<line x1="{x0}" y1="{py(t):.1f}" x2="{x0+pw}" y2="{py(t):.1f}" stroke="#e5e5e5" stroke-width="1"/>')
        svg2.append(f'<line x1="{px(t):.1f}" y1="{y0}" x2="{px(t):.1f}" y2="{y0+ph}" stroke="#e5e5e5" stroke-width="1"/>')
        svg2.append(f'<text x="{x0-6}" y="{py(t)+4:.1f}" text-anchor="end" font-size="10" fill="#555">{t:.2f}</text>')
        svg2.append(f'<text x="{px(t):.1f}" y="{y0+ph+14}" text-anchor="middle" font-size="10" fill="#555">{t:.2f}</text>')

    # Base rate line
    svg2.append(f'<line x1="{x0}" y1="{py(base_rate):.1f}" x2="{x0+pw}" y2="{py(base_rate):.1f}" stroke="#888" stroke-width="1.2" stroke-dasharray="4,4"/>')

    # PR polyline
    if pts:
        step = max(1, len(pts) // 200)
        sampled = pts[::step]
        if sampled[-1] != pts[-1]:
            sampled.append(pts[-1])
        poly = " ".join(f"{px(p['rec']):.1f},{py(p['prec']):.1f}" for p in sampled)
        svg2.append(f'<polyline fill="none" stroke="#1f77b4" stroke-width="2.2" points="{poly}"/>')

    # Operating point at active threshold
    if ct["precision_pct"] is not None and ct["recall_pct"] is not None:
        rx, ry = px(ct["recall_pct"] / 100.0), py(ct["precision_pct"] / 100.0)
        svg2.append(f'<circle cx="{rx:.1f}" cy="{ry:.1f}" r="5.5" fill="#d62728" stroke="#fff" stroke-width="1.2"/>')
        svg2.append(f'<text x="{min(x0+pw-5, rx+8):.1f}" y="{max(y0+14, ry-6):.1f}" font-size="9.5" fill="#d62728" font-weight="bold">thr={thr} (P={ct["precision_pct"]}%, R={ct["recall_pct"]}%)</text>')

    svg2.append(f'<text x="{x0+pw/2}" y="{y0+ph+30}" text-anchor="middle" font-size="10.5" fill="#333">Recall (labeled 2)</text>')

svg2.append("</svg>")
(FIG_DIR / "exp013_pr_curves.svg").write_text("\n".join(svg2), encoding="utf-8")
print("Saved both SVG figures to", FIG_DIR)

# Print Section 5 error cases cleanly
print("\n=== SECTION 5 ERROR CASES ===")
for sname, _, _ in SLICES:
    ec = metrics["error_cases"][sname]
    print(f"\n[{sname}]")
    print("  -- High-sim Inapplicable (0) --")
    for c in ec["high_sim_inapplicable_0"][:2]:
        qt = c["query_text"].replace("\n", " | ")[:145]
        print(f"    {c['pair_key']} sim={c['sim']:.3f} rank={c['rank']} obs_full_len={c['obs_full_len']} | reason={c['reason']}")
        print(f"      Q: {qt}")
        print(f"      A: {c['a_text'][:135]}")
    print("  -- Low-sim Applicable (2) --")
    for c in ec["low_sim_applicable_2"][:2]:
        qt = c["query_text"].replace("\n", " | ")[:145]
        print(f"    {c['pair_key']} sim={c['sim']:.3f} rank={c['rank']} obs_full_len={c['obs_full_len']} | reason={c['reason']}")
        print(f"      Q: {qt}")
        print(f"      A: {c['a_text'][:135]}")
