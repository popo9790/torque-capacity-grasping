// Data verified from REPORT.md (A8.48, A8.50, A8.52, A8.53, A8.57, A8.60)

const HANDS_X = {
  shadow: {
    name: "Shadow (5F)",
    img: "media/a8_48/q_vs_s_x_shadow.png",
    baseQ: "2.10 N·m", recQ: "3.77 N·m",
    baseS: "16.0 N",   recS: "46.4 N",
    delta: "+0.44 (t=3.1)", ratio: "1.08×",
    capNote: "cap (Exp Z): n.s. (t ≤ 1.5)",
    verdict: "✓ Significant", ok: true,
    note: "Shadow (5F): rec shifts the binned median curve cleanly above base across S_min, while raising median grip stability 16 → 46 N."
  },
  dex3: {
    name: "Dex3-1 (3F)",
    img: "media/a8_48/q_vs_s_x_dex3.png",
    baseQ: "0.47 N·m", recQ: "1.09 N·m",
    baseS: "9.7 N",    recS: "18.1 N",
    delta: "+0.38 (t=11.3)", ratio: "1.70×",
    capNote: "cap (Exp Z): n.s. (t ≤ 1.5)",
    verdict: "✓ Significant", ok: true,
    note: "Dex3-1 (3F): highest relative equal-stability gain (1.70×, t = 11.3) despite having only three fingers."
  },
  leap: {
    name: "LEAP (4F)",
    img: "media/a8_48/q_vs_s_x_leap.png",
    baseQ: "0.87 N·m", recQ: "1.51 N·m",
    baseS: "7.8 N",    recS: "10.4 N",
    delta: "+0.36 (t=5.3)", ratio: "1.39×",
    capNote: "cap (Exp Z): n.s. (t ≤ 1.5)",
    verdict: "✓ Significant", ok: true,
    note: "LEAP (4F): consistent upward shift in torque tolerance at matched grip stability (+0.36 N·m, 1.39×)."
  },
  mano: {
    name: "MANO (Human)",
    img: "media/a8_48/q_vs_s_x_mano.png",
    baseQ: "1.83 N·m", recQ: "4.12 N·m",
    baseS: "35.7 N",   recS: "72.9 N",
    delta: "+1.47 (t=14.8)", ratio: "1.50×",
    capNote: "cap (Exp Z): +0.70 (t=8.1)",
    verdict: "✓ Significant", ok: true,
    note: "MANO (Human): largest absolute equal-stability gain (+1.47 N·m, t = 14.8); 33% of rec grasps reach the 100 N push cap and 40% reach the 6 N·m torque cap."
  },
  allegro: {
    name: "Allegro (4F)",
    img: "media/a8_48/q_vs_s_x_allegro.png",
    baseQ: "1.45 N·m", recQ: "1.88 N·m",
    baseS: "13.1 N",   recS: "17.8 N",
    delta: "+0.11 (t=1.3)", ratio: "1.05×",
    capNote: "cap (Exp Z): n.s. (t ≤ 1.5)",
    verdict: "— Not sig. at 800st", ok: false,
    note: "Allegro (4F): only hand not significant at 800 steps (thumb tip-only contact rose 58%→73%, A8.46); turns significant at 1600 steps (+0.24 N·m, t = 2.7, Exp AB)."
  }
};

const TOOL_BENCHMARKS = {
  drill_y: {
    desc: "Drill unseen handle axis (±y, 10 N·m cap) — rec was optimized for ±x only (A8.50)",
    maxVal: 3.5,
    rows: [
      { hand: "Shadow",  base: 0.95, ours: 2.37, eq: "+0.63 (t=6.0) ✓" },
      { hand: "Allegro", base: 0.87, ours: 1.18, eq: "+0.07 (t=1.1) —" },
      { hand: "LEAP",    base: 0.55, ours: 0.90, eq: "+0.14 (t=3.7) ✓" },
      { hand: "Dex3-1",  base: 0.32, ours: 0.59, eq: "+0.13 (t=7.7) ✓" },
      { hand: "MANO",    base: 1.01, ours: 2.63, eq: "+0.25 (t=2.6) ✓" }
    ],
    kicker: "Cross-Axis Generalization (A8.50)",
    takeaway: "Pooled equal-stability gain on the unseen y-axis is +0.20 N·m (t = 7.0) across the same 4/5 hands. By contrast, the earlier capacity term (cap) fails on 0/5 hands (+0.02 N·m, t = 1.1)."
  },
  drill_u: {
    desc: "Unscreened drill control (±y, base vs. r16y, same 500 raw seeds per hand, A8.53)",
    maxVal: 3.5,
    rows: [
      { hand: "Shadow",  base: 0.70, ours: 1.72, eq: "+0.38 (t=5.5) ✓" },
      { hand: "Allegro", base: 0.55, ours: 0.91, eq: "+0.09 (t=1.7) —" },
      { hand: "LEAP",    base: 0.31, ours: 0.64, eq: "+0.15 (t=4.1) ✓" },
      { hand: "Dex3-1",  base: 0.20, ours: 0.46, eq: "+0.09 (t=3.6) ✓" },
      { hand: "MANO",    base: 1.01, ours: 3.10, eq: "+0.27 (t=2.2) ✓" }
    ],
    kicker: "Unscreened Control Matches Screened Drill (A8.53)",
    takeaway: "Without static screening, pooled paired ΔQ is +0.40 N·m (t = 19.3) and equal-stability ΔQ is +0.19 N·m (t = 6.3)—identical to the screened drill (A8.51). Screening is not the cause of the gain."
  },
  blender: {
    desc: "Stick blender (0.86 kg round friction handle, ±y, unscreened base vs. r16y, A8.52)",
    maxVal: 3.8,
    rows: [
      { hand: "Shadow",  base: 0.95, ours: 1.36, eq: "paired +0.42 (9.3)" },
      { hand: "Allegro", base: 0.43, ours: 0.69, eq: "paired +0.26 (15.2)" },
      { hand: "LEAP",    base: 0.04, ours: 0.89, eq: "paired +0.85 (17.7)" },
      { hand: "Dex3-1",  base: 0.01, ours: 0.32, eq: "paired +0.31 (45.9)" },
      { hand: "MANO",    base: 1.51, ours: 3.43, eq: "paired +1.92 (18.6)" }
    ],
    kicker: "Round Friction Handle Insight (A8.52)",
    takeaway: "On the smooth cylindrical stick blender, r16y raises Q dramatically on all 5 hands (pooled paired +0.32 N·m, t = 51.9), primarily by making grasps hold at all: base failure rate (S_min = 0) drops from 90% → 4% on Dex3-1 and 63% → 30% on LEAP."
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
    note: "Near x (<30°, tilt torque): largest absolute gain for all three objectives (+0.60 to +0.74 N·m, all t ≥ 13.6)."
  },
  oblique: {
    maxVal: 0.85,
    rows: [
      { label: "r16x − base",  val: 0.32, t: "t = 12.5", cls: "base" },
      { label: "r16y − base",  val: 0.38, t: "t = 14.2", cls: "ours" },
      { label: "r16xy − base", val: 0.39, t: "t = 14.8", cls: "red"  }
    ],
    note: "Oblique (30°–60°): r16xy (+0.39) matches the best single-axis objective r16y (+0.38) with zero penalty."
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
    note: "Continuous 36°/s rotating torque (A8.60): r16xy achieves the strongest paired (+0.33 N·m, t = 24.4) and equal-stability (+0.13 N·m, t = 4.8) gain."
  }
};

// ---- Tab routing ----
const TAB_IDS = ["drill-x", "unseen-y", "mixed-xy", "method", "demos"];

function switchTab(id) {
  if (!TAB_IDS.includes(id)) id = "drill-x";
  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.tab === id);
  });
  document.querySelectorAll(".panel-view").forEach(sec => {
    sec.classList.toggle("active", sec.id === "tab-" + id);
  });
  if (location.hash !== "#" + id) {
    history.replaceState(null, "", "#" + id);
  }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

// ---- Hand selector (Tab 01) ----
function renderHand(key) {
  const h = HANDS_X[key];
  if (!h) return;
  document.querySelectorAll("#hand-selector .seg-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.hand === key);
  });
  document.getElementById("stat-base-q").textContent = h.baseQ;
  document.getElementById("stat-base-s").textContent = h.baseS;
  document.getElementById("stat-rec-q").textContent  = h.recQ;
  document.getElementById("stat-rec-s").textContent  = h.recS;
  document.getElementById("stat-delta").textContent  = h.delta;
  document.getElementById("stat-ratio").textContent  = h.ratio;
  document.getElementById("hand-cap-note").textContent = h.capNote;
  const vEl = document.getElementById("hand-verdict");
  vEl.textContent = h.verdict;
  vEl.className = "badge " + (h.ok ? "badge-b" : "badge-red");
  const img = document.getElementById("hand-plot-img");
  img.src = h.img;
  img.alt = `Q vs S_min regression plot for ${h.name}`;
  document.getElementById("hand-plot-note").textContent = h.note;
}

document.querySelectorAll("#hand-selector .seg-btn").forEach(b => {
  b.addEventListener("click", () => renderHand(b.dataset.hand));
});

// ---- Tool benchmark selector (Tab 02) ----
function renderToolBench(key) {
  const b = TOOL_BENCHMARKS[key];
  if (!b) return;
  document.querySelectorAll("#tool-selector .seg-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.bench === key);
  });
  document.getElementById("tool-bench-desc").textContent = b.desc;
  document.getElementById("tool-takeaway-kicker").textContent = b.kicker;
  document.getElementById("tool-takeaway-body").textContent = b.takeaway;

  const container = document.getElementById("tool-bars");
  container.innerHTML = b.rows.map(r => {
    const wb = Math.min(100, (r.base / b.maxVal) * 100).toFixed(1);
    const wo = Math.min(100, (r.ours / b.maxVal) * 100).toFixed(1);
    return `
      <div class="bar-row">
        <div class="bar-label">${r.hand}</div>
        <div class="bar-tracks">
          <div class="bar-track"><div class="bar-fill base" style="width:${wb}%"></div></div>
          <div class="bar-track"><div class="bar-fill ours" style="width:${wo}%"></div></div>
        </div>
        <div class="bar-meta">
          ${r.base.toFixed(2)} → <strong>${r.ours.toFixed(2)}</strong>
          <span class="sub">${r.eq}</span>
        </div>
      </div>`;
  }).join("");
}

document.querySelectorAll("#tool-selector .seg-btn").forEach(b => {
  b.addEventListener("click", () => renderToolBench(b.dataset.bench));
});

// ---- Mixed x-y slice selector (Tab 03) ----
function renderMixSlice(key) {
  const s = MIX_SLICES[key];
  if (!s) return;
  document.querySelectorAll("#mix-selector .seg-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.slice === key);
  });
  document.getElementById("mix-note").textContent = s.note;
  const container = document.getElementById("mix-bars");
  container.innerHTML = s.rows.map(r => {
    const w = Math.min(100, (r.val / s.maxVal) * 100).toFixed(1);
    return `
      <div class="bar-row">
        <div class="bar-label">${r.label}</div>
        <div class="bar-tracks">
          <div class="bar-track" style="height:16px;"><div class="bar-fill ${r.cls}" style="width:${w}%"></div></div>
        </div>
        <div class="bar-meta">
          <strong>+${r.val.toFixed(2)} N·m</strong>
          <span class="sub">${r.t}</span>
        </div>
      </div>`;
  }).join("");
}

document.querySelectorAll("#mix-selector .seg-btn").forEach(b => {
  b.addEventListener("click", () => renderMixSlice(b.dataset.slice));
});

// ---- Bilingual toggle (EN / 繁中) ----
let lang = "en";
const langBtn = document.getElementById("lang-toggle");
langBtn.addEventListener("click", () => {
  lang = lang === "en" ? "zh" : "en";
  document.body.classList.toggle("lang-zh", lang === "zh");
  langBtn.textContent = lang === "en" ? "繁中" : "EN";
  document.querySelectorAll("[data-en][data-zh]").forEach(el => {
    el.innerHTML = el.dataset[lang];
  });
});

// ---- Initialize ----
renderHand("shadow");
renderToolBench("drill_y");
renderMixSlice("near_x");
const initHash = location.hash.replace("#", "");
if (TAB_IDS.includes(initHash)) switchTab(initHash);
