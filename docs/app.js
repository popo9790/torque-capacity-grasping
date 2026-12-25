// Aligned with final Group 19 poster: standard vs. ours, torque tolerance [N·m], grip stability [N]

const HANDS_X = {
  shadow: {
    name: "Shadow (5F)",
    img: "media/a8_48/q_vs_s_x_shadow.png",
    q: "2.10 → 3.77 N·m",
    s: "16.0 → 46.4 N",
    delta: "+0.44 N·m (3.1)",
    ratio: "1.08×",
    ok: true,
    note: "Shadow: equal stability 1.08×, all grasps 2.10 → 3.77 N·m. Dots show individual grasps; lines trace bin medians."
  },
  allegro: {
    name: "Allegro (4F)",
    img: "media/a8_48/q_vs_s_x_allegro.png",
    q: "1.45 → 1.88 N·m",
    s: "13.1 → 17.8 N",
    delta: "+0.11 N·m (1.3)",
    ratio: "1.05× (n.s.)",
    ok: false,
    note: "Allegro: equal stability 1.05× (n.s.), all grasps 1.45 → 1.88 N·m. At 1,600 steps, Allegro turns significant (+0.24 N·m, t = 2.7)."
  },
  leap: {
    name: "LEAP (4F)",
    img: "media/a8_48/q_vs_s_x_leap.png",
    q: "0.87 → 1.51 N·m",
    s: "7.8 → 10.4 N",
    delta: "+0.36 N·m (5.3)",
    ratio: "1.39×",
    ok: true,
    note: "LEAP: equal stability 1.39×, all grasps 0.87 → 1.51 N·m. Consistent upward shift across grip stability."
  },
  dex3: {
    name: "Dex3-1 (3F)",
    img: "media/a8_48/q_vs_s_x_dex3.png",
    q: "0.47 → 1.09 N·m",
    s: "9.7 → 18.1 N",
    delta: "+0.38 N·m (11.3)",
    ratio: "1.70×",
    ok: true,
    note: "Dex3-1: equal stability 1.70×, all grasps 0.47 → 1.09 N·m. Largest relative equal-stability ratio across all 5 hands."
  },
  mano: {
    name: "MANO (Human)",
    img: "media/a8_48/q_vs_s_x_mano.png",
    q: "1.83 → 4.12 N·m",
    s: "35.7 → 72.9 N",
    delta: "+1.47 N·m (14.8)",
    ratio: "1.50×",
    ok: true,
    note: "MANO: equal stability 1.50×, all grasps 1.83 → 4.12 N·m. Largest absolute gain at equal grip stability."
  }
};

const AXIS_TABLES = {
  x: {
    cap: "<strong>Table 1.</strong> Power drill chuck axis (±x). First place in <strong>bold</strong>, second place <u>underlined</u>.",
    rows: [
      ["Shadow (5F)",  "2.10 → <u>3.77</u>", "16.0 → <u>46.4 N</u>", "+0.44 (3.1)",          "1.08×",          '<span class="yes">✓ Yes</span>'],
      ["Allegro (4F)", "1.45 → 1.88",        "13.1 → 17.8 N",        "+0.11 (1.3)",          "1.05× (n.s.)",   '<span class="no">– No</span>'],
      ["LEAP (4F)",    "0.87 → 1.51",        "7.8 → 10.4 N",         "+0.36 (5.3)",          "1.39×",          '<span class="yes">✓ Yes</span>'],
      ["Dex3-1 (3F)",  "0.47 → 1.09",        "9.7 → 18.1 N",         "<u>+0.38</u> (11.3)",  "<strong>1.70×</strong>", '<span class="yes">✓ Yes</span>'],
      ["MANO (Human)", "1.83 → <strong>4.12</strong>", "35.7 → <strong>72.9 N</strong>", "<strong>+1.47</strong> (14.8)", "<u>1.50×</u>", '<span class="yes">✓ Yes</span>'],
    ],
    pooled: ["Pooled (5 hands)", "–", "–", "+0.52 (t = 13.7)", "–", '<span class="yes">4 / 5</span>'],
    note: "<strong>Why Allegro lags at 800 steps:</strong> Across Shadow, LEAP, Dex3-1, and MANO, ours shifts thumb contact onto non-tip phalanges (e.g., Shadow 60% → 86%, Dex3-1 35% → 66%). On Allegro, thumb tip-only contact rises (58% → 73%). Extending to 1,600 steps makes Allegro significant (<strong>+0.24 N·m, t = 2.7</strong>)."
  },
  y: {
    cap: "<strong>Table 1b.</strong> Power drill unseen handle axis (±y), evaluated on the same chuck-axis refined grasps.",
    rows: [
      ["Shadow (5F)",  "0.95 → <u>2.37</u>", "14.3 → <u>46.7 N</u>", "<strong>+0.63</strong> (6.0)", "<u>1.61×</u>", '<span class="yes">✓ Yes</span>'],
      ["Allegro (4F)", "0.87 → 1.18",        "13.1 → 16.9 N",        "+0.07 (1.1)",          "1.03× (n.s.)",   '<span class="no">– No</span>'],
      ["LEAP (4F)",    "0.55 → 0.90",        "7.8 → 10.3 N",         "+0.14 (3.7)",          "1.21×",          '<span class="yes">✓ Yes</span>'],
      ["Dex3-1 (3F)",  "0.32 → 0.59",        "9.7 → 18.1 N",         "+0.13 (7.7)",          "1.36×",          '<span class="yes">✓ Yes</span>'],
      ["MANO (Human)", "1.01 → <strong>2.63</strong>", "33.6 → <strong>71.9 N</strong>", "<u>+0.25</u> (2.6)", "<strong>1.67×</strong>", '<span class="yes">✓ Yes</span>'],
    ],
    pooled: ["Pooled (5 hands)", "–", "–", "+0.20 (t = 7.0)", "–", '<span class="yes">4 / 5</span>'],
    note: "<strong>Cross-axis generalization:</strong> Without re-optimising for the handle axis (±y), ours still improves equal-stability torque tolerance on the same 4 of 5 hands (pooled <strong>+0.20 N·m, t = 7.0</strong>)."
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
  img.alt = `Torque tolerance vs grip stability for ${h.name}`;
  document.getElementById("hand-plot-note").textContent = h.note;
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
          <th>All grasps [N·m] ↑<small>standard → ours</small></th>
          <th>Grip stability ↑<small>standard → ours</small></th>
          <th>Equal stab. gain ↑<small>Δ [N·m] (t)</small></th>
          <th>1-to-1 ratio ↑<small>equal stab.</small></th>
          <th>Sig.</th>
        </tr>
      </thead>
      <tbody>${bodyRows}${pooledRow}</tbody>
    </table>`;
}

document.querySelectorAll("#hand-selector .ctrl-btn").forEach(b => {
  b.addEventListener("click", () => renderHand(b.dataset.hand));
});
document.querySelectorAll("#axis-selector .ctrl-btn").forEach(b => {
  b.addEventListener("click", () => renderAxisTable(b.dataset.axis));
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
