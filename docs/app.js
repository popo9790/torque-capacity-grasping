// Verified numbers from REPORT.md (A8.48, A8.50, A8.52, A8.53, A8.57, A8.58, A8.60)

const HANDS_X = {
  shadow: {
    name: "Shadow (5F)",
    img: "media/a8_48/q_vs_s_x_shadow.png",
    q: "2.10 → 3.77 N·m",
    s: "16.0 → 46.4 N",
    delta: "+0.44 N·m (3.1)",
    ratio: "1.08×",
    ok: true,
    note: "Shadow (5F), Protocol B (A8.48): solid lines show binned medians; gray dashed line repeats the base median for direct equal-S_min comparison."
  },
  dex3: {
    name: "Dex3-1 (3F)",
    img: "media/a8_48/q_vs_s_x_dex3.png",
    q: "0.47 → 1.09 N·m",
    s: "9.7 → 18.1 N",
    delta: "+0.38 N·m (11.3)",
    ratio: "1.70×",
    ok: true,
    note: "Dex3-1 (3F): highest relative equal-stability gain (1.70×, t = 11.3) despite having only three fingers."
  },
  leap: {
    name: "LEAP (4F)",
    img: "media/a8_48/q_vs_s_x_leap.png",
    q: "0.87 → 1.51 N·m",
    s: "7.8 → 10.4 N",
    delta: "+0.36 N·m (5.3)",
    ratio: "1.39×",
    ok: true,
    note: "LEAP (4F): consistent upward shift in torque tolerance at matched grip stability (+0.36 N·m, 1.39×)."
  },
  mano: {
    name: "MANO (Human)",
    img: "media/a8_48/q_vs_s_x_mano.png",
    q: "1.83 → 4.12 N·m",
    s: "35.7 → 72.9 N",
    delta: "+1.47 N·m (14.8)",
    ratio: "1.50×",
    ok: true,
    note: "MANO (Human): largest absolute equal-stability gain (+1.47 N·m, t = 14.8); 33% reach the 100 N push cap and 40% reach the 6 N·m torque cap."
  },
  allegro: {
    name: "Allegro (4F)",
    img: "media/a8_48/q_vs_s_x_allegro.png",
    q: "1.45 → 1.88 N·m",
    s: "13.1 → 17.8 N",
    delta: "+0.11 N·m (1.3)",
    ratio: "1.05×",
    ok: false,
    note: "Allegro (4F): only hand not significant at 800 steps (thumb tip-only contact rose 58% → 73%); turns significant at 1600 steps (+0.24 N·m, t = 2.7)."
  }
};

const AXIS_TABLES = {
  x: {
    cap: "<strong>Table 1.</strong> Power drill chuck axis (±x, optimized, 6 N·m cap, A8.48). First place in <strong>bold</strong>, second place <u>underlined</u>.",
    rows: [
      ["Shadow (5F)",  "2.10 → <u>3.77</u>", "16.0 → <u>46.4 N</u>", "+0.44 (3.1)",          "1.08×",          '<span class="yes">✓ Yes</span>'],
      ["Allegro (4F)", "1.45 → 1.88",        "13.1 → 17.8 N",        "+0.11 (1.3)",          "1.05×",          '<span class="no">— No</span>'],
      ["LEAP (4F)",    "0.87 → 1.51",        "7.8 → 10.4 N",         "+0.36 (5.3)",          "1.39×",          '<span class="yes">✓ Yes</span>'],
      ["Dex3-1 (3F)",  "0.47 → 1.09",        "9.7 → 18.1 N",         "<u>+0.38</u> (11.3)",  "<strong>1.70×</strong>", '<span class="yes">✓ Yes</span>'],
      ["MANO (Human)", "1.83 → <strong>4.12</strong>", "35.7 → <strong>72.9 N</strong>", "<strong>+1.47</strong> (14.8)", "<u>1.50×</u>", '<span class="yes">✓ Yes</span>'],
    ],
    pooled: ["Pooled (5 hands)", "—", "—", "+0.52 (t = 13.7)", "—", '<span class="yes">4 / 5</span>'],
    note: "<strong>Why only Allegro is not significant at 800 steps (A8.46 &amp; Exp AB):</strong> In Shadow, LEAP, Dex3-1, and MANO, <code>rec</code> increases non-tip thumb contact (e.g., Shadow 60%→86%, Dex3-1 35%→66%). On Allegro, thumb tip-only contact rises (58%→73%). Running 1600 steps (Exp AB) makes Allegro turn significant (<strong>+0.24 N·m, t = 2.7</strong>; pooled +0.63 N·m, t = 16.5)."
  },
  y: {
    cap: "<strong>Table 2.</strong> Power drill unseen handle axis (±y, 10 N·m cap, A8.50). Same <code>rec</code> grasps (optimized for ±x only).",
    rows: [
      ["Shadow (5F)",  "0.95 → <u>2.37</u>", "14.3 → <u>46.7 N</u>", "<strong>+0.63</strong> (6.0)", "<u>1.61×</u>", '<span class="yes">✓ Yes</span>'],
      ["Allegro (4F)", "0.87 → 1.18",        "13.1 → 16.9 N",        "+0.07 (1.1)",          "1.03×",          '<span class="no">— No</span>'],
      ["LEAP (4F)",    "0.55 → 0.90",        "7.8 → 10.3 N",         "+0.14 (3.7)",          "1.21×",          '<span class="yes">✓ Yes</span>'],
      ["Dex3-1 (3F)",  "0.32 → 0.59",        "9.7 → 18.1 N",         "+0.13 (7.7)",          "1.36×",          '<span class="yes">✓ Yes</span>'],
      ["MANO (Human)", "1.01 → <strong>2.63</strong>", "33.6 → <strong>71.9 N</strong>", "<u>+0.25</u> (2.6)", "<strong>1.67×</strong>", '<span class="yes">✓ Yes</span>'],
    ],
    pooled: ["Pooled (5 hands)", "—", "—", "+0.20 (t = 7.0)", "—", '<span class="yes">4 / 5</span>'],
    note: "<strong>Cross-axis generalization (A8.50):</strong> Without re-optimizing for ±y, <code>rec</code> succeeds on the exact same 4 of 5 hands (pooled +0.20 N·m, t = 7.0). By contrast, the earlier capacity term (<code>cap</code>, Exp Z) fails on <strong>0 / 5 hands</strong> (+0.02 N·m, t = 1.1)."
  }
};

const MIX_SLICES = {
  near_x: {
    maxVal: 0.85,
    rows: [
      { label: "r16x − base",  val: 0.74, t: "paired, t = 13.6", cls: "base" },
      { label: "r16y − base",  val: 0.60, t: "paired, t = 13.6", cls: "ours" },
      { label: "r16xy − base", val: 0.67, t: "paired, t = 14.6", cls: "red"  }
    ],
    note: "Near x (<30°, tilt torque): largest absolute gain across all three objectives (+0.60 to +0.74 N·m, pooled over 5 hands)."
  },
  oblique: {
    maxVal: 0.85,
    rows: [
      { label: "r16x − base",  val: 0.32, t: "paired, t = 12.5", cls: "base" },
      { label: "r16y − base",  val: 0.38, t: "paired, t = 14.2", cls: "ours" },
      { label: "r16xy − base", val: 0.39, t: "paired, t = 14.8", cls: "red"  }
    ],
    note: "Oblique (30°–60°): 4-axis minimax r16xy (+0.39) matches the best single-axis objective r16y (+0.38) with no trade-off."
  },
  near_y: {
    maxVal: 0.85,
    rows: [
      { label: "r16x − base",  val: 0.18, t: "paired, t = 11.4", cls: "base" },
      { label: "r16y − base",  val: 0.18, t: "paired, t = 12.0", cls: "ours" },
      { label: "r16xy − base", val: 0.25, t: "paired, t = 12.8", cls: "red"  }
    ],
    note: "Near y (>60°, handle torsion): 4-axis minimax r16xy leads (+0.25 N·m, t = 12.8)."
  },
  rotating: {
    maxVal: 0.85,
    rows: [
      { label: "r16x − base",  val: 0.27, t: "paired t=21.8 · eq-S +0.08", cls: "base" },
      { label: "r16y − base",  val: 0.29, t: "paired t=23.5 · eq-S +0.12", cls: "ours" },
      { label: "r16xy − base", val: 0.33, t: "paired t=24.4 · eq-S +0.13", cls: "red"  }
    ],
    note: "Continuous 36°/s rotating torque (A8.60): r16xy achieves the strongest paired (+0.33 N·m, t = 24.4) and equal-stability (+0.13 N·m, t = 4.8) gain across 4/5 hands."
  }
};

const TOOL_BENCHMARKS = {
  drill_u: {
    maxVal: 3.4,
    rows: [
      { hand: "Shadow",  base: 0.70, ours: 1.72, eq: "equal-S_min +0.38 (t = 5.5) ✓" },
      { hand: "Allegro", base: 0.55, ours: 0.91, eq: "equal-S_min +0.09 (t = 1.7) —" },
      { hand: "LEAP",    base: 0.31, ours: 0.64, eq: "equal-S_min +0.15 (t = 4.1) ✓" },
      { hand: "Dex3-1",  base: 0.20, ours: 0.46, eq: "equal-S_min +0.09 (t = 3.6) ✓" },
      { hand: "MANO",    base: 1.01, ours: 3.10, eq: "equal-S_min +0.27 (t = 2.2) ✓" }
    ],
    takeaway: "Unscreened drill control (A8.53): without static screening, pooled paired ΔQ is +0.40 N·m (t = 19.3) and equal-stability ΔQ is +0.19 N·m (t = 6.3)—matching the screened drill (A8.51)."
  },
  blender: {
    maxVal: 3.6,
    rows: [
      { hand: "Shadow",  base: 0.95, ours: 1.36, eq: "paired +0.42 (t = 9.3)" },
      { hand: "Allegro", base: 0.43, ours: 0.69, eq: "paired +0.26 (t = 15.2)" },
      { hand: "LEAP",    base: 0.04, ours: 0.89, eq: "paired +0.85 (t = 17.7)" },
      { hand: "Dex3-1",  base: 0.01, ours: 0.32, eq: "paired +0.31 (t = 45.9)" },
      { hand: "MANO",    base: 1.51, ours: 3.43, eq: "paired +1.92 (t = 18.6)" }
    ],
    takeaway: "Stick blender (0.86 kg smooth round handle, A8.52): r16y raises Q on all 5 hands (pooled paired +0.32 N·m, t = 51.9), primarily by making grasps hold at all (Dex3-1 S_min=0 drops 90% → 4%, LEAP 63% → 30%)."
  }
};

function renderHand(key) {
  const h = HANDS_X[key];
  if (!h) return;
  document.querySelectorAll("#hand-selector .ctrl-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.hand === key);
  });
  document.getElementById("stat-q").textContent = h.q;
  document.getElementById("stat-s").textContent = h.s;
  const dEl = document.getElementById("stat-delta");
  const rEl = document.getElementById("stat-ratio");
  dEl.textContent = h.delta;
  rEl.textContent = h.ratio;
  dEl.className = "val " + (h.ok ? "pos" : "muted");
  rEl.className = "val " + (h.ok ? "pos" : "muted");
  const img = document.getElementById("hand-plot-img");
  img.src = h.img;
  img.alt = `Torque tolerance Q vs grip stability S_min under Protocol B for ${h.name}`;
  document.getElementById("hand-plot-note").innerHTML = h.note;
}

function renderAxisTable(axis) {
  const t = AXIS_TABLES[axis];
  if (!t) return;
  document.querySelectorAll("#axis-selector .ctrl-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.axis === axis);
  });
  document.getElementById("axis-table-cap").innerHTML = t.cap;
  document.getElementById("axis-note").innerHTML = t.note;
  const bodyRows = t.rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join("")}</tr>`).join("");
  const pooledRow = `<tr class="pooled">${t.pooled.map(c => `<td>${c}</td>`).join("")}</tr>`;
  document.getElementById("axis-table-wrap").innerHTML = `
    <table class="bt">
      <thead>
        <tr>
          <th>Hand</th>
          <th>Mean Q base → rec ↑</th>
          <th>Med. S_min base → rec ↑</th>
          <th>Equal-Stab ΔQ (t) ↑</th>
          <th>Paired Ratio ↑</th>
          <th>Verdict</th>
        </tr>
      </thead>
      <tbody>${bodyRows}${pooledRow}</tbody>
    </table>`;
}

function renderMixSlice(key) {
  const s = MIX_SLICES[key];
  if (!s) return;
  document.querySelectorAll("#mix-selector .ctrl-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.slice === key);
  });
  document.getElementById("mix-note").textContent = s.note;
  document.getElementById("mix-bars").innerHTML = s.rows.map(r => {
    const sc = Math.min(1, r.val / s.maxVal).toFixed(4);
    return `
      <div class="bar-row">
        <div class="bar-lbl">${r.label}</div>
        <div class="bar-tracks">
          <div class="bar-track tall"><div class="bar-fill ${r.cls}" style="transform:scaleX(${sc})"></div></div>
        </div>
        <div class="bar-val">
          <strong>+${r.val.toFixed(2)} N·m</strong>
          <span>${r.t}</span>
        </div>
      </div>`;
  }).join("");
}

function renderToolBench(key) {
  const b = TOOL_BENCHMARKS[key];
  if (!b) return;
  document.querySelectorAll("#tool-selector .ctrl-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.bench === key);
  });
  document.getElementById("tool-takeaway-body").textContent = b.takeaway;
  document.getElementById("tool-bars").innerHTML = b.rows.map(r => {
    const sb = Math.min(1, r.base / b.maxVal).toFixed(4);
    const so = Math.min(1, r.ours / b.maxVal).toFixed(4);
    return `
      <div class="bar-row">
        <div class="bar-lbl">${r.hand}</div>
        <div class="bar-tracks">
          <div class="bar-track"><div class="bar-fill base" style="transform:scaleX(${sb})"></div></div>
          <div class="bar-track"><div class="bar-fill ours" style="transform:scaleX(${so})"></div></div>
        </div>
        <div class="bar-val">
          ${r.base.toFixed(2)} → <strong>${r.ours.toFixed(2)} N·m</strong>
          <span>${r.eq}</span>
        </div>
      </div>`;
  }).join("");
}

document.querySelectorAll("#hand-selector .ctrl-btn").forEach(b => {
  b.addEventListener("click", () => renderHand(b.dataset.hand));
});
document.querySelectorAll("#axis-selector .ctrl-btn").forEach(b => {
  b.addEventListener("click", () => renderAxisTable(b.dataset.axis));
});
document.querySelectorAll("#mix-selector .ctrl-btn").forEach(b => {
  b.addEventListener("click", () => renderMixSlice(b.dataset.slice));
});
document.querySelectorAll("#tool-selector .ctrl-btn").forEach(b => {
  b.addEventListener("click", () => renderToolBench(b.dataset.bench));
});

// BibTeX Copy
const copyBtn = document.getElementById("copy-bib");
copyBtn.addEventListener("click", async () => {
  const txt = document.getElementById("bibtex-code").textContent;
  try {
    await navigator.clipboard.writeText(txt);
    copyBtn.textContent = "Copied!";
    setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
  } catch {
    copyBtn.textContent = "Select & Copy";
  }
});

// Language Toggle
let lang = "en";
const langBtn = document.getElementById("lang-toggle");
langBtn.addEventListener("click", () => {
  lang = lang === "en" ? "zh" : "en";
  langBtn.textContent = lang === "en" ? "繁體中文" : "English";
  document.querySelectorAll("[data-en][data-zh]").forEach(el => {
    el.innerHTML = el.dataset[lang];
  });
});

renderHand("shadow");
renderAxisTable("x");
renderMixSlice("near_x");
renderToolBench("drill_u");
