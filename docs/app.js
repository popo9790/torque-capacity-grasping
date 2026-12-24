// Verified experimental numbers from REPORT.md (A8.48, A8.50, A8.52, A8.53, A8.57, A8.60)

const HANDS_X = {
  shadow: {
    name: "Shadow (5F)",
    img: "media/a8_48/q_vs_s_x_shadow.png",
    q: "2.10 → 3.77 N·m",
    s: "16.0 → 46.4 N",
    delta: "+0.44 N·m (t = 3.1)",
    ratio: "1.08×",
    verdict: "Significant at equal grip stability",
    ok: true,
    note: "Shadow (5F): torque-capacity refinement shifts the binned median curve cleanly above standard refinement across grip stability, while raising median S_min from 16 to 46 N."
  },
  dex3: {
    name: "Dex3-1 (3F)",
    img: "media/a8_48/q_vs_s_x_dex3.png",
    q: "0.47 → 1.09 N·m",
    s: "9.7 → 18.1 N",
    delta: "+0.38 N·m (t = 11.3)",
    ratio: "1.70×",
    verdict: "Significant at equal grip stability",
    ok: true,
    note: "Dex3-1 (3F): highest relative equal-stability gain (1.70×, t = 11.3) despite having only three fingers."
  },
  leap: {
    name: "LEAP (4F)",
    img: "media/a8_48/q_vs_s_x_leap.png",
    q: "0.87 → 1.51 N·m",
    s: "7.8 → 10.4 N",
    delta: "+0.36 N·m (t = 5.3)",
    ratio: "1.39×",
    verdict: "Significant at equal grip stability",
    ok: true,
    note: "LEAP (4F): consistent upward shift in torque tolerance at matched grip stability (+0.36 N·m, 1.39×)."
  },
  mano: {
    name: "MANO (Human)",
    img: "media/a8_48/q_vs_s_x_mano.png",
    q: "1.83 → 4.12 N·m",
    s: "35.7 → 72.9 N",
    delta: "+1.47 N·m (t = 14.8)",
    ratio: "1.50×",
    verdict: "Significant at equal grip stability",
    ok: true,
    note: "MANO (Human): largest absolute equal-stability gain (+1.47 N·m, t = 14.8); 33% of refined grasps reach the 100 N push cap and 40% reach the 6 N·m torque cap."
  },
  allegro: {
    name: "Allegro (4F)",
    img: "media/a8_48/q_vs_s_x_allegro.png",
    q: "1.45 → 1.88 N·m",
    s: "13.1 → 17.8 N",
    delta: "+0.11 N·m (t = 1.3)",
    ratio: "1.05×",
    verdict: "Not significant at 800 steps (significant at 1600 steps)",
    ok: false,
    note: "Allegro (4F): only hand not significant at 800 steps (thumb tip-only contact rose from 58% to 73%); turns significant at 1600 steps (+0.24 N·m, t = 2.7)."
  }
};

const TOOL_BENCHMARKS = {
  drill_y: {
    desc: "rec (optimized for ±x only) tested on unseen ±y (10 N·m cap)",
    maxVal: 3.4,
    rows: [
      { hand: "Shadow",  base: 0.95, ours: 2.37, eq: "equal-S_min +0.63 (t = 6.0)" },
      { hand: "Allegro", base: 0.87, ours: 1.18, eq: "equal-S_min +0.07 (t = 1.1)" },
      { hand: "LEAP",    base: 0.55, ours: 0.90, eq: "equal-S_min +0.14 (t = 3.7)" },
      { hand: "Dex3-1",  base: 0.32, ours: 0.59, eq: "equal-S_min +0.13 (t = 7.7)" },
      { hand: "MANO",    base: 1.01, ours: 2.63, eq: "equal-S_min +0.25 (t = 2.6)" }
    ],
    takeaway: "Pooled equal-stability gain on the unseen handle axis is +0.20 N·m (t = 7.0) across the same 4 of 5 hands. The prior capacity term (cap) succeeds on 0 of 5 hands (+0.02 N·m, t = 1.1)."
  },
  drill_u: {
    desc: "Unscreened drill control (±y, base vs. r16y, same 500 raw seeds)",
    maxVal: 3.4,
    rows: [
      { hand: "Shadow",  base: 0.70, ours: 1.72, eq: "equal-S_min +0.38 (t = 5.5)" },
      { hand: "Allegro", base: 0.55, ours: 0.91, eq: "equal-S_min +0.09 (t = 1.7)" },
      { hand: "LEAP",    base: 0.31, ours: 0.64, eq: "equal-S_min +0.15 (t = 4.1)" },
      { hand: "Dex3-1",  base: 0.20, ours: 0.46, eq: "equal-S_min +0.09 (t = 3.6)" },
      { hand: "MANO",    base: 1.01, ours: 3.10, eq: "equal-S_min +0.27 (t = 2.2)" }
    ],
    takeaway: "Without static screening, pooled paired ΔQ is +0.40 N·m (t = 19.3) and equal-stability ΔQ is +0.19 N·m (t = 6.3), matching the screened drill."
  },
  blender: {
    desc: "Stick blender (0.86 kg cylindrical friction handle, ±y, unscreened)",
    maxVal: 3.6,
    rows: [
      { hand: "Shadow",  base: 0.95, ours: 1.36, eq: "paired +0.42 (t = 9.3)" },
      { hand: "Allegro", base: 0.43, ours: 0.69, eq: "paired +0.26 (t = 15.2)" },
      { hand: "LEAP",    base: 0.04, ours: 0.89, eq: "paired +0.85 (t = 17.7)" },
      { hand: "Dex3-1",  base: 0.01, ours: 0.32, eq: "paired +0.31 (t = 45.9)" },
      { hand: "MANO",    base: 1.51, ours: 3.43, eq: "paired +1.92 (t = 18.6)" }
    ],
    takeaway: "On the smooth cylindrical handle, r16y raises Q on all 5 hands (pooled paired +0.32 N·m, t = 51.9), primarily by making grasps hold at all: base failure rate (S_min = 0) drops from 90% to 4% on Dex3-1 and 63% to 30% on LEAP."
  }
};

const MIX_SLICES = {
  near_x: {
    maxVal: 0.85,
    rows: [
      { label: "r16x − base",  val: 0.74, t: "t = 13.6", cls: "base" },
      { label: "r16y − base",  val: 0.60, t: "t = 13.6", cls: "ours" },
      { label: "r16xy − base", val: 0.67, t: "t = 14.6", cls: "red"  }
    ],
    note: "Near x (<30°, tilt torque): largest absolute gain across all three objectives (+0.60 to +0.74 N·m, all t ≥ 13.6)."
  },
  oblique: {
    maxVal: 0.85,
    rows: [
      { label: "r16x − base",  val: 0.32, t: "t = 12.5", cls: "base" },
      { label: "r16y − base",  val: 0.38, t: "t = 14.2", cls: "ours" },
      { label: "r16xy − base", val: 0.39, t: "t = 14.8", cls: "red"  }
    ],
    note: "Oblique (30°–60°): 4-axis minimax r16xy (+0.39) matches the best single-axis objective r16y (+0.38) with no trade-off."
  },
  near_y: {
    maxVal: 0.85,
    rows: [
      { label: "r16x − base",  val: 0.18, t: "t = 11.4", cls: "base" },
      { label: "r16y − base",  val: 0.18, t: "t = 12.0", cls: "ours" },
      { label: "r16xy − base", val: 0.25, t: "t = 12.8", cls: "red"  }
    ],
    note: "Near y (>60°, handle torsion): 4-axis minimax r16xy leads (+0.25 N·m, t = 12.8)."
  },
  rotating: {
    maxVal: 0.85,
    rows: [
      { label: "r16x − base",  val: 0.27, t: "t = 21.8", cls: "base" },
      { label: "r16y − base",  val: 0.29, t: "t = 23.5", cls: "ours" },
      { label: "r16xy − base", val: 0.33, t: "t = 24.4", cls: "red"  }
    ],
    note: "Continuous 36°/s rotating torque: r16xy achieves the strongest paired (+0.33 N·m, t = 24.4) and equal-stability (+0.13 N·m, t = 4.8) gain."
  }
};

function renderHand(key) {
  const h = HANDS_X[key];
  if (!h) return;
  document.querySelectorAll("#hand-selector .seg-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.hand === key);
  });
  document.getElementById("stat-q").textContent = h.q;
  document.getElementById("stat-s").textContent = h.s;
  const dEl = document.getElementById("stat-delta");
  const rEl = document.getElementById("stat-ratio");
  dEl.textContent = h.delta;
  rEl.textContent = h.ratio;
  dEl.className = "r-val " + (h.ok ? "pos" : "muted");
  rEl.className = "r-val " + (h.ok ? "pos" : "muted");
  document.getElementById("hand-verdict").textContent = h.verdict;
  const img = document.getElementById("hand-plot-img");
  img.src = h.img;
  img.alt = `Torque tolerance Q versus grip stability S_min for ${h.name}`;
  document.getElementById("hand-plot-note").textContent = h.note;
}

document.querySelectorAll("#hand-selector .seg-btn").forEach(b => {
  b.addEventListener("click", () => renderHand(b.dataset.hand));
});

function renderToolBench(key) {
  const b = TOOL_BENCHMARKS[key];
  if (!b) return;
  document.querySelectorAll("#tool-selector .seg-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.bench === key);
  });
  document.getElementById("tool-bench-desc").textContent = b.desc;
  document.getElementById("tool-takeaway-body").textContent = b.takeaway;

  document.getElementById("tool-bars").innerHTML = b.rows.map(r => {
    const sb = Math.min(1, r.base / b.maxVal).toFixed(4);
    const so = Math.min(1, r.ours / b.maxVal).toFixed(4);
    return `
      <div class="bar-row">
        <div class="bar-name">${r.hand}</div>
        <div class="bar-stack">
          <div class="bar-rail"><div class="bar-fill base" style="transform:scaleX(${sb})"></div></div>
          <div class="bar-rail"><div class="bar-fill ours" style="transform:scaleX(${so})"></div></div>
        </div>
        <div class="bar-num">
          ${r.base.toFixed(2)} → <strong>${r.ours.toFixed(2)} N·m</strong>
          <span>${r.eq}</span>
        </div>
      </div>`;
  }).join("");
}

document.querySelectorAll("#tool-selector .seg-btn").forEach(b => {
  b.addEventListener("click", () => renderToolBench(b.dataset.bench));
});

function renderMixSlice(key) {
  const s = MIX_SLICES[key];
  if (!s) return;
  document.querySelectorAll("#mix-selector .seg-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.slice === key);
  });
  document.getElementById("mix-note").textContent = s.note;
  document.getElementById("mix-bars").innerHTML = s.rows.map(r => {
    const sc = Math.min(1, r.val / s.maxVal).toFixed(4);
    return `
      <div class="bar-row">
        <div class="bar-name">${r.label}</div>
        <div class="bar-stack">
          <div class="bar-rail tall"><div class="bar-fill ${r.cls}" style="transform:scaleX(${sc})"></div></div>
        </div>
        <div class="bar-num">
          <strong>+${r.val.toFixed(2)} N·m</strong>
          <span>${r.t}</span>
        </div>
      </div>`;
  }).join("");
}

document.querySelectorAll("#mix-selector .seg-btn").forEach(b => {
  b.addEventListener("click", () => renderMixSlice(b.dataset.slice));
});

let lang = "en";
const langBtn = document.getElementById("lang-toggle");
langBtn.addEventListener("click", () => {
  lang = lang === "en" ? "zh" : "en";
  document.body.classList.toggle("lang-zh", lang === "zh");
  langBtn.textContent = lang === "en" ? "繁中" : "English";
  document.querySelectorAll("[data-en][data-zh]").forEach(el => {
    el.innerHTML = el.dataset[lang];
  });
});

renderHand("shadow");
renderToolBench("drill_y");
renderMixSlice("near_x");
