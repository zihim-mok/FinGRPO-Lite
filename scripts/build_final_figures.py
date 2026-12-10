"""Phase 6: generate docs/assets/*.svg from verified numbers only.

Every value plotted here comes from results/final/audit_detail.json or the
training summaries - no planned/expected values are drawn.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

# palette (fixed light theme for repo assets)
INK = "#1f2937"; MUT = "#6b7280"; LINE = "#e5e7eb"
BLUE = "#2563eb"; GREEN = "#059669"; AMBER = "#d97706"; RED = "#dc2626"; PURPLE = "#7c3aed"
BG = "#ffffff"; SOFT = "#f3f4f6"; SOFTB = "#eff6ff"; SOFTG = "#ecfdf5"; SOFTA = "#fffbeb"; SOFTP = "#f5f3ff"

FONT = "font-family='-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif'"

def esc(t):
    s = str(t).replace("&", "&amp;")
    s = s.replace("<", "\x00LT\x00").replace(">", "\x00GT\x00")
    return s.replace("\x00LT\x00", "&lt;").replace("\x00GT\x00", "&gt;")

def head(w, h, title=None):
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" {FONT}>',
         f'<rect width="{w}" height="{h}" fill="{BG}"/>']
    if title:
        s.append(f'<text x="24" y="34" font-size="19" font-weight="700" fill="{INK}">{esc(title)}</text>')
    return s

def box(x, y, w, h, lines, fill=SOFT, stroke=LINE, tcolor=INK, fs=12.5, bold_first=True, rx=10):
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}"/>']
    n = len(lines)
    y0 = y + h / 2 - (n - 1) * 8 + 4
    for i, t in enumerate(lines):
        fw = ' font-weight="600"' if (i == 0 and bold_first and n > 1) else ''
        out.append(f'<text x="{x + w / 2}" y="{y0 + i * 16}" text-anchor="middle" font-size="{fs}" fill="{tcolor}"{fw}>{esc(t)}</text>')
    return out

def arrow(x1, y1, x2, y2, color=MUT):
    return [f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.6" marker-end="url(#ah)"/>']

DEFS = (f'<defs><marker id="ah" markerWidth="9" markerHeight="7" refX="8" refY="3.5" orient="auto">'
        f'<polygon points="0 0, 9 3.5, 0 7" fill="{MUT}"/></marker></defs>')

def save(name, parts):
    svg = "\n".join(head_parts + DEFS + parts + ["</svg>"]) if False else None

def write(name, w, h, title, parts):
    s = head(w, h, title) + [DEFS] + parts + ["</svg>"]
    (OUT / name).write_text("\n".join(s), encoding="utf-8")
    print("wrote", name)

# ---------------------------------------------------------------- 1. architecture
p = []
p += box(30, 70, 150, 76, ["FinQA (pinned 0f16e286)", "6,251 train / 883 val", "unit-explicit subset only"], SOFT)
p += box(30, 200, 150, 76, ["grounded_scan.py", "annotate C-refs, build", "CF variants (CPU)"], SOFTG)
p += arrow(105, 146, 105, 200)
p += box(240, 70, 170, 76, ["Route A: direct answer", "strict accuracy 4.0%", "E0-E4 all arms"], SOFTA)
p += box(240, 200, 170, 76, ["Route B: grounded program", "0% to 53.4% (P1 SFT)", "P2/P3 GRPO undiff."], SOFTB)
p += arrow(180, 108, 240, 108); p += arrow(180, 238, 240, 238)
p += box(470, 70, 170, 76, ["Rewards: Binary / UAR", "/ FCAR on <answer>", "signal up, acc flat"], SOFTA)
p += box(470, 200, 170, 76, ["Rewards: Binary-Exec", "/ CGER on program", "execution-verified"], SOFTB)
p += arrow(410, 108, 470, 108); p += arrow(410, 238, 470, 238)
p += box(360, 310, 230, 60, ["TwinFinQA counterfactual eval", "CF-R / CF-D / CF-U, re-verified"], SOFTP)
p += arrow(555, 276, 500, 310)
p += [f'<text x="30" y="392" font-size="11" fill="{MUT}">Single RTX 4090, Qwen2.5-1.5B-Instruct + LoRA r16/a32, BF16, seed 42. Total GPU 178.6 / 180 min.</text>']
write("fig01_architecture.svg", 700, 410, "FinGRPO-Lite - project architecture", p)

# ------------------------------------------------- 2. two routes
p = []
p += box(40, 70, 150, 90, ["Qwen2.5-1.5B", "free-form numeric", "answer in <answer>"], SOFTA)
p += box(40, 250, 150, 90, ["Qwen2.5-1.5B", "PROGRAM: op(C3,#0)", "evidence-cited only"], SOFTB)
p += box(280, 70, 160, 90, ["Parse 87.5%", "execute: nothing to", "check grounding"], SOFTA)
p += box(280, 250, 160, 90, ["Parse 100%", "restricted interpreter", "anti-cheat guards"], SOFTB)
p += box(510, 70, 150, 90, ["strict acc 4.0%", "CF-D/CF-U fail", "(context-insensitive)"], SOFTA, stroke="#fca5a5")
p += box(510, 250, 150, 90, ["exec acc 53.4%", "Mode A CF 54.7%", "(grounded transfer)"], SOFTG, stroke="#6ee7b7")
p += arrow(190, 115, 280, 115); p += arrow(190, 295, 280, 295)
p += arrow(440, 115, 510, 115); p += arrow(440, 295, 510, 295)
p += [f'<text x="40" y="380" font-size="11" fill="{MUT}">Route A: dev n=100 direct answering. Route B: grounded dev n=88 (filtered subset); descriptive comparison, not one benchmark.</text>']
write("fig02_two_routes.svg", 700, 395, "Direct answer vs grounded program", p)

# --------------------------------------------- 3. training pipeline
p = []
p += box(30, 90, 130, 70, ["Base model", "Qwen2.5-1.5B-Inst"], SOFT)
p += box(200, 90, 140, 70, ["P1 SFT 489 ex", "2 ep, 3.6 min", "LoRA adapter"], SOFTG)
p += box(380, 90, 130, 70, ["P2 GRPO 30 st", "binary_exec"], SOFTB)
p += box(380, 220, 130, 70, ["P3 GRPO 30 st", "cger"], SOFTP)
p += box(560, 155, 110, 70, ["greedy eval", "88 grounded dev"], SOFT)
p += arrow(160, 125, 200, 125)
p += arrow(340, 115, 380, 115); p += arrow(340, 150, 380, 250)
p += arrow(510, 125, 570, 175); p += arrow(510, 255, 570, 205)
p += [f'<text x="380" y="205" font-size="11" fill="{MUT}">same pool 451 / seed / lr 5e-6</text>',
      f'<text x="380" y="335" font-size="11" fill="{MUT}">only reward_mode differs</text>',
      f'<text x="30" y="380" font-size="11" fill="{MUT}">P0 = base model, no adapter. E1-E4 arms (Phase 3-4) use the same base + LoRA with direct-answer rewards.</text>']
write("fig03_training_pipeline.svg", 700, 400, "Qwen + LoRA + SFT + GRPO training flow", p)

# --------------------------------------------- 4. reward computation
p = []
p += box(30, 80, 190, 100, ["UAR (direct answer)", "rel err: 0.1%/1%/20%", "grade 1.0/0.5/0.2/0", "absolute cutoffs near 0"], SOFTA)
p += box(30, 230, 190, 120, ["FCAR (direct answer)", "strict ok = 1.0", "hit verified hard negative", "(M1-M5) = 0.0", "else fall back to UAR"], SOFTA)
p += box(430, 80, 240, 130, ["Binary-Exec (program)", "parse -> validate refs", "-> no bare literals", "-> execute orig env", "-> numeric match = 1.0"], SOFTB)
p += box(430, 250, 240, 130, ["CGER (program)", "R = 0.5*orig + 0.5*meanCF", "same program re-executed", "in every CF environment", "orig fail -> R = 0 (no CF runs)"], SOFTP)
p += [f'<line x1="220" y1="130" x2="430" y2="130" stroke="{LINE}" stroke-dasharray="4 4"/>',
      f'<line x1="220" y1="300" x2="430" y2="300" stroke="{LINE}" stroke-dasharray="4 4"/>',
      f'<text x="325" y="120" text-anchor="middle" font-size="11" fill="{MUT}">Phase 1-4</text>',
      f'<text x="325" y="145" text-anchor="middle" font-size="11" fill="{MUT}">answer text</text>',
      f'<text x="325" y="290" text-anchor="middle" font-size="11" fill="{MUT}">Phase 5</text>',
      f'<text x="325" y="315" text-anchor="middle" font-size="11" fill="{MUT}">program text</text>',
      f'<text x="30" y="405" font-size="11" fill="{MUT}">CGER never exceeds Binary; divergence only when original correct but some CF wrong (observed 3/480 training, 1/88 dev).</text>']
write("fig04_reward_flow.svg", 700, 420, "Reward computation: UAR / FCAR / Binary-Exec / CGER", p)

# --------------------------------- 5. one rollout, many executions
p = []
p += box(30, 110, 170, 80, ["one rollout", "PROGRAM: divide(C2,C20),", "multiply(#0, CONST_100)"], SOFT)
p += box(280, 60, 170, 62, ["execute: original env", "target 63.6%  -> 1.0"], SOFTG)
p += box(280, 140, 170, 62, ["execute: CF-R env", "target 95.5%  -> 1.0"], SOFTG)
p += box(280, 220, 170, 62, ["execute: CF-D env", "target 63.6%  -> 1.0"], SOFTG)
p += box(510, 140, 150, 62, ["Binary-Exec: 1.0", "CGER: 1.0"], SOFTB)
p += arrow(200, 150, 280, 91); p += arrow(200, 150, 280, 171); p += arrow(200, 150, 280, 251)
p += arrow(450, 91, 510, 165); p += arrow(450, 171, 510, 171); p += arrow(450, 251, 510, 178)
p += [f'<text x="280" y="320" font-size="12" fill="{INK}">Zero extra model calls: variants share the same evidence IDs, so the SAME program</text>',
      f'<text x="280" y="338" font-size="12" fill="{INK}">runs in every environment. Interpreter cost ~0.08 s for 220 executions (88 samples).</text>',
      f'<text x="280" y="362" font-size="11" fill="{MUT}">Divergence case (real, MRO/2015): orig correct but 2 CF wrong -> Binary 1.0 vs CGER 0.5.</text>']
write("fig05_one_rollout_many_exec.svg", 700, 385, "One rollout, multiple counterfactual executions", p)

# ----------------------------- 6. data filtering + evidence binding
p = []
p += box(30, 80, 180, 96, ["official train 6,251", "scanned 3,762 (cap)", "kept 512 (8.2% / 13.6%)", "472 with verified CF"], SOFT)
p += box(280, 80, 180, 96, ["skip ledger", "nonnumeric/bare 1,639", "binding/verify fail 1,312", "program inexecutable 299"], SOFTA)
p += box(30, 240, 180, 96, ["evidence binding", "table/text -> C1..Cn", "positional IDs, unique", "ambiguity -> reject"], SOFTG)
p += box(280, 240, 180, 96, ["CF verification", "re-execute gold program", "layout must match", "exec mismatch -> drop"], SOFTG)
p += box(510, 160, 160, 96, ["GPU packs", "SFT 489 / GRPO 451", "eval 88 (12 dropped", "for context length)"], SOFTB)
p += arrow(210, 128, 280, 128); p += arrow(120, 176, 120, 240); p += arrow(210, 288, 280, 288)
p += arrow(370, 240, 480, 220); p += arrow(460, 128, 510, 190)
p += [f'<text x="30" y="385" font-size="11" fill="{MUT}">gold program/answer used only for offline construction + scoring; never in prompts. Test split never accessed.</text>']
write("fig06_data_pipeline.svg", 700, 405, "Data filtering and evidence binding", p)

# ------------------------------------------------------- bar chart helper
def barchart(name, title, cats, series, ymax, ylabel, note, w=700, h=400):
    """series: list of (label, color, [values])"""
    p = []
    left, top, bw, bh = 70, 60, w - 210, h - 140
    p.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+bh}" stroke="{INK}" stroke-width="1.2"/>')
    p.append(f'<line x1="{left}" y1="{top+bh}" x2="{left+bw}" y2="{top+bh}" stroke="{INK}" stroke-width="1.2"/>')
    for i in range(1, 5):
        yv = top + bh - bh * i / 4
        p.append(f'<line x1="{left}" y1="{yv}" x2="{left+bw}" y2="{yv}" stroke="{LINE}"/>')
        p.append(f'<text x="{left-8}" y="{yv+4}" text-anchor="end" font-size="11" fill="{MUT}">{ymax*i/4:g}</text>')
    p.append(f'<text x="18" y="{top-12}" font-size="11" fill="{MUT}">{ylabel}</text>')
    ncat = len(cats); nser = len(series)
    group = bw / ncat; bwid = group * 0.62 / nser
    for ci, c in enumerate(cats):
        gx = left + group * ci + group * 0.19
        for si, (lab, col, vals) in enumerate(series):
            v = vals[ci]
            bhh = bh * v / ymax
            x = gx + si * bwid
            p.append(f'<rect x="{x:.1f}" y="{top+bh-bhh:.1f}" width="{bwid-3:.1f}" height="{bhh:.1f}" fill="{col}" rx="2"/>')
            p.append(f'<text x="{x+(bwid-3)/2:.1f}" y="{top+bh-bhh-4:.1f}" text-anchor="middle" font-size="9.5" fill="{INK}">{v:g}</text>')
        p.append(f'<text x="{gx+(bwid*nser-3)/2:.1f}" y="{top+bh+16}" text-anchor="middle" font-size="11.5" fill="{INK}">{c}</text>')
    lx = left + 8
    for si, (lab, col, vals) in enumerate(series):
        p.append(f'<rect x="{lx}" y="{h-46}" width="11" height="11" fill="{col}" rx="2"/>')
        p.append(f'<text x="{lx+15}" y="{h-37}" font-size="11" fill="{INK}">{lab}</text>')
        lx += 15 + len(lab) * 6.6 + 18
    p.append(f'<text x="{left}" y="{h-14}" font-size="10.5" fill="{MUT}">{note}</text>')
    write(name, w, h, title, p)

# 7. E0-E4
barchart("fig07_e0_e4.svg", "E0-E4: direct answering (dev n=100)",
         ["E0", "E1", "E2", "E3", "E4"],
         [("strict accuracy", BLUE, [4.0, 4.0, 4.0, 4.0, 4.0]),
          ("UAR mean score x100", AMBER, [7.9, 8.1, 8.1, 8.1, 10.9])],
         12, "value (%)",
         "E4 UAR diff +0.030, paired 95% CI [-0.011, +0.070] contains zero; McNemar p=1.0. Direction only, not significant.")

# 8. P0-P3
barchart("fig08_p0_p3.svg", "P0-P3: grounded dev (n=88)",
         ["P0", "P1", "P2", "P3"],
         [("exec accuracy", BLUE, [0, 53.4, 54.5, 54.5]),
          ("valid-ref rate", GREEN, [17.0, 98.9, 98.9, 98.9]),
          ("joint /88", PURPLE, [0, 47.7, 47.7, 47.7])],
         100, "%",
         "P0->P1: +53.4pt, McNemar p~1.4e-14. P1->P2 +1.1pt CI [-2.3,+5.7]. P2 vs P3: all differences 0.")

# 9. reward sparsity
barchart("fig09_reward_sparsity.svg", "Reward sparsity: nonzero-variance group share",
         ["E1 Binary", "E2 UAR", "E3 FCAR", "E4 recipe", "P2 BinExec", "P3 CGER"],
         [("last-10-step / full-run share", BLUE, [2.5, 30.0, 37.5, 27.5, 36.7, 34.2])],
         100, "% of groups",
         "Graded rewards widen the gradient channel (E1->E3 x15) but dev strict accuracy stayed 4.0%. P2/P3: 120 groups, 30 steps.")

# 10. counterfactual robustness
barchart("fig10_cf_robustness.svg", "Counterfactual robustness: two task formats",
         ["E0-E4 direct (n=64)", "P1-P3 grounded Mode A (148 cases)", "P1-P3 grounded Mode B (148)"],
         [("CF accuracy", BLUE, [3.1, 54.7, 54.0])],
         100, "%",
         "Direct answering fails CF-D/CF-U (context-insensitive). Same program re-executed in CF envs transfers (Mode A). P2/P3 FP: 1/88.")

# 11. GPU time vs performance
barchart("fig11_gpu_vs_perf.svg", "GPU minutes vs accuracy movement",
         ["E1-E4 RL (92 min)", "P2+P3 GRPO (7 min)", "P1 SFT (3.6 min)"],
         [("GPU minutes", AMBER, [92, 7, 3.6]),
          ("accuracy gain (pt)", BLUE, [0, 1.1, 53.4])],
         100, "value",
         "E1-E4: no strict-accuracy movement. P2+P3 vs P1: +1.1pt, CI contains zero. P1 SFT: 0% -> 53.4% on grounded dev. The cheapest lever won.")

# 12. CGER trigger
p = []
p += box(30, 70, 300, 96, ["480 training completions (P3)", "reward 0.0 x 277 / 1.0 x 200", "graded: 0.5 x2, 0.75 x1  =  0.6%"], SOFTP)
p += box(370, 70, 300, 96, ["88 dev completions re-scored offline", "P1: 0 divergences  /  P3: 1 divergence", "MRO/2015: orig ok, 2 CF wrong", "Binary 1.0 vs CGER 0.5"], SOFTB)
p += box(30, 220, 640, 110, ["zero-variance groups: P2 76/120 (63.3%)  vs  P3 79/120 (65.8%)  -  arms use independent rollouts, not paired",
                             "CGER <= Binary by construction (early exit on original failure); divergence requires partial CF failure",
                             "post-SFT programs are mostly all-consistent or all-wrong, so the discriminative regime is rare"], SOFT)
p += arrow(330, 118, 370, 118)
p += [f'<text x="30" y="380" font-size="11" fill="{MUT}">Training rollouts were not persisted (process flaw, recorded); the offline re-scoring above is fully reproducible via scripts/final_audit.py.</text>']
write("fig12_cger_trigger.svg", 700, 400, "CGER differentiated-reward trigger rate and the real case", p)

print("all figures written to", OUT)
