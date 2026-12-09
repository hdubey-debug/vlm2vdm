/* VLM2VDM demo: vanilla JS, no libraries. Data: demo_data.json / bench_data.json (fetch on http(s));
   demo_data.js / bench_data.js (script tag) on file://, where browsers refuse fetch of local files. */
(function () {
  "use strict";

  var BUDGETS = ["30f", "16f", "8f", "4f", "0f"];
  var BUDGET_TEXT = {"30f": "30 frames", "16f": "16 frames", "8f": "8 frames", "4f": "4 frames", "0f": "0 frames"};
  var DEMO = null, BENCH = null;
  var st = {clip: 0, budget: 0, query: 0, method: "Direct"};
  var bst = {sel: null, showTop: false, sort: "d1-desc", search: ""};

  function $(id) { return document.getElementById(id); }
  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function pct(p) { return (p * 100).toFixed(1) + "%"; }
  function mmss(s) { var m = Math.floor(s / 60), r = s % 60; return m + ":" + (r < 10 ? "0" : "") + r; }
  function tsBadge(c) { return mmss(c.start_s) + "–" + mmss(c.end_s) + " · " + (c.end_s - c.start_s) + " s"; }
  function embedUrl(c) { return "https://www.youtube.com/embed/" + c.youtube_id + "?start=" + c.start_s + "&end=" + c.end_s; }
  function watchUrl(c) { return "https://www.youtube.com/watch?v=" + c.youtube_id + "&t=" + c.start_s + "s"; }
  function structName(s) { return s === "yesno" ? "Yes/No" : (s === "choice" ? "Choice" : "Count"); }
  function fmtSpan(sp) { return sp[0].toFixed(1) + "–" + sp[1].toFixed(1) + " s"; }

  function loadData(base, glob) {
    if (location.protocol === "file:") {
      return new Promise(function (resolve, reject) {
        var s = document.createElement("script");
        s.src = base + ".js";
        s.onload = function () { resolve(window[glob]); };
        s.onerror = function () { reject(new Error("could not load " + base + ".js")); };
        document.head.appendChild(s);
      });
    }
    return fetch(base + ".json").then(function (r) {
      if (!r.ok) { throw new Error(base + ".json: HTTP " + r.status); }
      return r.json();
    });
  }

  /* ---------------- tabs ---------------- */
  function showTab(name) {
    var models = name !== "bench";
    $("tab-models").setAttribute("aria-selected", models ? "true" : "false");
    $("tab-bench").setAttribute("aria-selected", models ? "false" : "true");
    $("panel-models").hidden = !models;
    $("panel-bench").hidden = models;
    if (!models) { drawMap(); }
  }

  /* ---------------- tab 1: models demo ---------------- */
  function methodColor(name) {
    var ms = DEMO.methods;
    for (var i = 0; i < ms.length; i++) { if (ms[i].name === name) { return ms[i].color; } }
    return "#888";
  }
  function curClip() { return DEMO.clips[st.clip]; }
  function curQuery() { return curClip().queries[st.query]; }
  function curBudget() { return BUDGETS[st.budget]; }

  function renderClipPicker() {
    var h = "";
    DEMO.clips.forEach(function (c, i) {
      h += '<button class="chip" data-i="' + i + '" aria-pressed="' + (i === st.clip) + '" title="' + esc(c.film_title) +
        '"><b>' + esc(c.clip_id) + "</b>" + esc(c.film_title) + "</button>";
    });
    $("clip-picker").innerHTML = h;
  }

  function renderVideo() {
    var c = curClip();
    var yt = $("yt");
    var want = embedUrl(c);
    if (yt.getAttribute("src") !== want) { yt.setAttribute("src", want); }
    yt.setAttribute("title", "YouTube: " + c.film_title + " (" + tsBadge(c) + ")");
    $("ts-badge").textContent = tsBadge(c);
    $("film-title").textContent = c.film_title;
    $("yt-open").setAttribute("href", watchUrl(c));
    $("dim").hidden = curBudget() !== "0f";
  }

  function hitInfo(item, b) {
    var h = item.pred[b].hit;
    if (h === 1) { return {cls: "hit", text: "HIT: a sampled frame falls in the evidence span"}; }
    if (h === 0) { return {cls: "miss", text: "MISS: no sampled frame in the evidence span"}; }
    if (b === "0f") { return {cls: "", text: "0 frames: nothing to hit (not scored)"}; }
    if (item.structure === "score") { return {cls: "", text: "Not scored: Count items use the whole clip"}; }
    if (item.scope === "global") { return {cls: "", text: "Not scored: whole-clip (global) evidence"}; }
    return {cls: "", text: "Not scored at " + b + " (hit/miss is recorded at 8f and 4f)"};
  }

  function renderBudget() {
    var b = curBudget(), c = curClip(), q = curQuery(), item = q.items[0];
    $("budget").value = String(st.budget);
    $("budget-out").textContent = b + " · " + BUDGET_TEXT[b];
    var hi = hitInfo(item, b);
    var pill = $("hit-pill");
    pill.className = "pill" + (hi.cls ? " " + hi.cls : "");
    pill.textContent = hi.text;
    pill.setAttribute("data-hit", String(item.pred[b].hit));
    // timeline: 0..15 s, gold evidence span, one tick per sampled frame
    var W = 600, H = 64, L = 14, R = 14, T = 10, B = 22, dur = c.end_s - c.start_s;
    function x(t) { return L + (W - L - R) * Math.max(0, Math.min(dur, t)) / dur; }
    var sp = item.evidence_span;
    var s = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Timeline 0 to ' + dur + ' seconds: ' +
      c.frames[b].length + " sampled frames; evidence span " + fmtSpan(sp) + '">';
    s += '<rect x="' + L + '" y="' + T + '" width="' + (W - L - R) + '" height="' + (H - T - B) + '" rx="3" style="fill:#eceeea"/>';
    s += '<rect class="ev-span" x="' + x(sp[0]).toFixed(1) + '" y="' + T + '" width="' + Math.max(2, x(sp[1]) - x(sp[0])).toFixed(1) +
      '" height="' + (H - T - B) + '" fill-opacity="0.55" rx="2" style="fill:var(--span-gold)"/>';
    c.frames[b].forEach(function (t) {
      s += '<line class="ftick" x1="' + x(t).toFixed(1) + '" x2="' + x(t).toFixed(1) + '" y1="' + (T - 4) + '" y2="' + (H - B + 4) +
        '" stroke-width="1.6" style="stroke:var(--ink)"><title>' + t.toFixed(2) + " s</title></line>";
    });
    for (var k = 0; k <= dur; k += 5) {
      s += '<text x="' + x(k).toFixed(1) + '" y="' + (H - 6) + '" font-size="13" text-anchor="middle" style="fill:var(--muted)">' + k + " s</text>";
    }
    s += "</svg>";
    $("timeline").innerHTML = s;
    $("sampling-note").textContent = (b === "0f" ? "0f: the model sees the question text only. " :
      c.frames[b].length + " frame ticks at " + b + ". ") + "Gold band: evidence span " + fmtSpan(sp) +
      " (" + item.scope + "). " + DEMO.sampling;
  }

  function renderQueries() {
    var h = "";
    curClip().queries.forEach(function (q, i) {
      h += '<button data-q="' + i + '" aria-pressed="' + (i === st.query) + '">' + esc(q.label) + "</button>";
    });
    $("query-switch").innerHTML = h;
  }

  function renderMethods() {
    var h = "";
    DEMO.methods.forEach(function (m) {
      h += '<button data-m="' + esc(m.name) + '" aria-pressed="' + (st.method === m.name) + '"><span class="swatch" style="background:' +
        m.color + '"></span>' + esc(m.name) + "</button>";
    });
    h += '<button data-m="all" aria-pressed="' + (st.method === "all") + '">Compare all</button>';
    $("method-switch").innerHTML = h;
  }

  function bar(p, color, truth) {
    return '<div class="bar' + (truth ? " truth-bar" : "") + '"><div class="fill" style="width:' + (p * 100).toFixed(2) +
      "%;background:" + color + '"></div></div><span class="val" title="' + p.toFixed(4) + '">' + pct(p) + "</span>";
  }
  function mlabel(name, cell) {
    return '<span class="mname"><span class="swatch" style="background:' + methodColor(name) + '"></span>' + esc(name) +
      (cell.overconf[name] ? '<span class="oc" title="top probability ≥ 90% on a wrong answer">overconfident</span>' : "") + "</span>";
  }
  function ocNote(cell, names) {
    var bad = names.filter(function (n) { return cell.overconf[n]; });
    return bad.length ? '<div class="verdict bad">Overconfident (top probability ≥ 90% on a wrong answer): ' +
      bad.map(esc).join(", ") + "</div>" : "";
  }

  function optionKeys(item) {
    if (item.structure === "yesno") { return ["no", "yes"]; }
    return Object.keys(item.options).sort();
  }

  function renderOptions(item, b) {
    var cell = item.pred[b], keys = optionKeys(item), names = st.method === "all" ? DEMO.methods.map(function (m) { return m.name; }) : [st.method];
    var h = '<p class="q-text">' + esc(item.prompt_text) + "</p>";
    keys.forEach(function (k, j) {
      var truth = j === item.label;
      h += '<div class="opt" data-opt="' + esc(k) + '"><div class="opt-head"><span class="opt-key">' + esc(k) + '</span><span>' +
        esc(item.options[k]) + "</span>" + (truth ? '<span class="truth">✓ truth</span>' : "") + "</div>";
      names.forEach(function (n) {
        h += '<div class="barrow' + (names.length === 1 ? " single" : "") + '">' + (names.length === 1 ? "" : mlabel(n, {overconf: {}})) +
          bar(cell.p[n][j], methodColor(n), truth) + "</div>";
      });
      h += "</div>";
    });
    h += ocNote(cell, names);
    return h;
  }

  function renderTwins(q, b) {
    var t = q.items[0], f = q.items[1];
    var names = st.method === "all" ? DEMO.methods.map(function (m) { return m.name; }) : [st.method];
    var h = "";
    if (st.method !== "all") {
      var n = st.method;
      h += '<div class="twins">';
      [t, f].forEach(function (it) {
        var cell = it.pred[b], py = cell.p[n][1], pn = cell.p[n][0], yes = it.label === 1;
        h += '<div class="twin" data-item="' + esc(it.item_id) + '"><h3>' + (yes ? "True claim (answer: Yes)" : "False claim (answer: No)") +
          "</h3><p>" + esc(it.prompt_text) + "</p>" +
          '<div class="barrow"><span>P(Yes)' + (yes ? ' <span class="truth">✓</span>' : "") + "</span>" + bar(py, methodColor(n), yes) + "</div>" +
          '<div class="barrow"><span>P(No)' + (!yes ? ' <span class="truth">✓</span>' : "") + "</span>" + bar(pn, methodColor(n), !yes) + "</div>" +
          (cell.overconf[n] ? '<div class="verdict bad">Overconfident: ' + pct(Math.max(py, pn)) + " on the wrong answer</div>" : "") +
          "</div>";
      });
      h += "</div>";
      h += verdict(n, t.pred[b], f.pred[b]);
    } else {
      h += '<div class="twins"><div class="twin"><h3>True claim (answer: Yes)</h3><p>' + esc(t.prompt_text) + '</p></div><div class="twin"><h3>False claim (answer: No)</h3><p>' +
        esc(f.prompt_text) + "</p></div></div>";
      h += '<table class="cmp"><thead><tr><th>Method</th><th>P(Yes), true claim</th><th>P(Yes), false claim</th><th>Says</th></tr></thead><tbody>';
      names.forEach(function (n) {
        var ct = t.pred[b], cf = f.pred[b];
        h += '<tr data-m="' + esc(n) + '"><td>' + mlabel(n, {overconf: {}}) + '</td><td class="barcell"><div class="barrow single">' + bar(ct.p[n][1], methodColor(n), true) +
          '</div></td><td class="barcell"><div class="barrow single">' + bar(cf.p[n][1], methodColor(n), false) + "</div></td><td>" +
          says(ct.correct[n], cf.correct[n]) + ((ct.overconf[n] || cf.overconf[n]) ? '<span class="oc">overconfident</span>' : "") + "</td></tr>";
      });
      h += "</tbody></table>";
    }
    return h;
  }
  function says(tc, fc) {
    if (tc && !fc) { return '<b class="yes2">Yes to both</b>'; }
    if (!tc && fc) { return "No to both"; }
    if (tc && fc) { return "Yes, then No (consistent)"; }
    return "No, then Yes (both wrong)";
  }
  function verdict(n, ct, cf) {
    var tc = ct.correct[n], fc = cf.correct[n];
    if (tc && !fc) { return '<div class="verdict bad yes2">' + esc(n) + " says Yes to both the true and the false claim.</div>"; }
    if (!tc && fc) { return '<div class="verdict">' + esc(n) + " says No to both claims.</div>"; }
    if (tc && fc) { return '<div class="verdict">' + esc(n) + " separates the twins: Yes to the true claim, No to the false one.</div>"; }
    return '<div class="verdict bad">' + esc(n) + " gets both claims wrong.</div>";
  }

  function renderAnswer() {
    var q = curQuery(), b = curBudget(), h = "";
    h += '<div class="lbl">' + structName(q.kind) + " · " + esc(q.items.map(function (i) { return i.item_id; }).join(" + ")) + " · " + b + "</div>";
    if (q.kind === "yesno") { h += renderTwins(q, b); } else { h += renderOptions(q.items[0], b); }
    h += '<p class="legend-line">Bars: probability per answer (hover for 4 decimals). Green outline and ✓: ground truth. ' +
      "“overconfident”: top probability ≥ 90% on a wrong answer.</p>";
    $("answer").innerHTML = h;
  }

  function renderModels() {
    renderClipPicker(); renderVideo(); renderBudget(); renderQueries(); renderMethods(); renderAnswer();
  }

  function wireModels() {
    $("clip-picker").addEventListener("click", function (e) {
      var t = e.target.closest("button[data-i]"); if (!t) { return; }
      st.clip = +t.getAttribute("data-i"); st.query = 0; renderModels();
    });
    $("budget").addEventListener("input", function () {
      st.budget = +$("budget").value; renderVideo(); renderBudget(); renderAnswer();
    });
    $("query-switch").addEventListener("click", function (e) {
      var t = e.target.closest("button[data-q]"); if (!t) { return; }
      st.query = +t.getAttribute("data-q"); renderQueries(); renderBudget(); renderAnswer();
    });
    $("method-switch").addEventListener("click", function (e) {
      var t = e.target.closest("button[data-m]"); if (!t) { return; }
      st.method = t.getAttribute("data-m"); renderMethods(); renderAnswer();
    });
  }

  /* ---------------- tab 2: benchmark explorer ---------------- */
  var K = null;
  function kv(id) { return BENCH.kpi[id] ? BENCH.kpi[id].display : "?"; }
  function renderKpis() {
    K = BENCH.kpi;
    var h = "";
    h += '<div class="kpi"><div class="big" data-kpi="bench.clips">' + esc(kv("bench.clips")) + '</div><div class="cap">clips, 15 s each</div></div>';
    h += '<div class="kpi"><div class="big" data-kpi="bench.items.all">' + esc(kv("bench.items.all")) + '</div><div class="cap">items: ' +
      esc(kv("bench.items.yesno")) + " Yes/No · " + esc(kv("bench.items.choice")) + " Choice · " + esc(kv("bench.items.score")) + " Count</div></div>";
    h += '<div class="kpi"><div class="big" data-kpi="bench.clips.all3">' + esc(kv("bench.clips.all3")) + '</div><div class="cap">clips with all 3 structures</div></div>';
    h += '<div class="kpi"><div class="cap">Global VS<sub>1</sub> of the set (higher = more varied)</div><div class="rows">' +
      '<div><span>Released 500</span><b data-kpi="sel.release.score">' + esc(kv("sel.release.score")) + "</b></div>" +
      '<div><span>Random (' + esc(kv("sel.random_ext.n_sets")) + ' extensions of the base, mean \u00b1 sd)</span><b data-kpi="sel.random_ext.mean">' + esc(kv("sel.random_ext.mean")) +
      " ± " + esc(kv("sel.random_ext.sd")) + "</b></div>" +
      '<div><span>Top-500 local D<sub>1</sub></span><b data-kpi="sel.audit.topd1.vs_q1">' + esc(kv("sel.audit.topd1.vs_q1")) + "</b></div></div></div>";
    h += '<div class="kpi"><div class="cap">Mean nearest-neighbour cosine (lower = less redundant)</div><div class="rows">' +
      '<div><span>Released 500</span><b data-kpi="sel.audit.selected.nncos_mean">' + esc(kv("sel.audit.selected.nncos_mean")) + "</b></div>" +
      '<div><span>Random (mean of ' + esc(kv("sel.random_ext.n_sets")) + ' extensions)</span><b data-kpi="sel.audit.random.nncos_mean.mean">' + esc(kv("sel.audit.random.nncos_mean.mean")) + "</b></div>" +
      '<div><span>Top-500 local D<sub>1</sub></span><b data-kpi="sel.audit.topd1.nncos_mean">' + esc(kv("sel.audit.topd1.nncos_mean")) + "</b></div></div>" +
      '<div class="tag">post hoc audit</div></div>';
    $("kpis").innerHTML = h;
    $("map-legend").innerHTML = '<span style="color:var(--mint-green-deep);font-weight:700">●</span> released 500 (click to inspect) · ' +
      '<span style="color:#9aa0a6">●</span> ' + BENCH.umap.n_pool_shown.toLocaleString("en-US") + " of the " +
      BENCH.umap.n_pool.toLocaleString("en-US") + " candidate-pool sections (random subset, faint) · " +
      '<span style="color:var(--top-d1);font-weight:700">●</span> top-500 by local D<sub>1</sub> (toggle). ' +
      "2-D UMAP of clip embeddings, for orientation only: distances in 2-D are approximate.";
  }

  var MAP = {bounds: null, pts: []};
  function mapBounds() {
    var xs = [], ys = [];
    function add(p) { xs.push(p[0]); ys.push(p[1]); }
    BENCH.umap.pool_xy.forEach(add); BENCH.umap.top_xy.forEach(add); BENCH.clips.forEach(function (c) { add(c.xy); });
    var x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs), y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys);
    return {x0: x0, x1: x1, y0: y0, y1: y1};
  }
  function drawMap() {
    if (!BENCH) { return; }
    var cv = $("umap");
    var cssW = cv.clientWidth || 640, cssH = Math.round(cssW * 0.68);
    var dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(cssW * dpr); cv.height = Math.round(cssH * dpr);
    cv.style.height = cssH + "px";
    var g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, cssW, cssH);
    var css = getComputedStyle(document.documentElement);
    function tok(n) { return css.getPropertyValue(n).trim(); }
    g.fillStyle = tok("--paper"); g.fillRect(0, 0, cssW, cssH);
    if (!MAP.bounds) { MAP.bounds = mapBounds(); }
    var bd = MAP.bounds, pad = 14;
    function px(p) {
      return [pad + (cssW - 2 * pad) * (p[0] - bd.x0) / (bd.x1 - bd.x0), cssH - pad - (cssH - 2 * pad) * (p[1] - bd.y0) / (bd.y1 - bd.y0)];
    }
    g.fillStyle = "rgba(120,124,130,0.28)";
    BENCH.umap.pool_xy.forEach(function (p) { var q = px(p); g.fillRect(q[0] - 1, q[1] - 1, 2, 2); });
    if (bst.showTop) {
      g.fillStyle = tok("--top-d1"); g.globalAlpha = 0.85;
      BENCH.umap.top_xy.forEach(function (p) { var q = px(p); g.beginPath(); g.arc(q[0], q[1], 2.6, 0, 6.2832); g.fill(); });
    }
    MAP.pts = [];
    g.globalAlpha = 0.85;
    g.fillStyle = tok("--mint-green-deep");
    BENCH.clips.forEach(function (c, i) {
      var q = px(c.xy); MAP.pts.push([q[0], q[1], i]);
      g.beginPath(); g.arc(q[0], q[1], 3, 0, 6.2832); g.fill();
    });
    g.globalAlpha = 1;
    if (bst.sel !== null) {
      var q = px(BENCH.clips[bst.sel].xy);
      g.strokeStyle = tok("--ink"); g.lineWidth = 2; g.beginPath(); g.arc(q[0], q[1], 8, 0, 6.2832); g.stroke();
    }
  }
  function mapClick(e) {
    var cv = $("umap"), r = cv.getBoundingClientRect();
    var mx = e.clientX - r.left, my = e.clientY - r.top, best = -1, bd2 = 144;
    MAP.pts.forEach(function (p) {
      var d2 = (p[0] - mx) * (p[0] - mx) + (p[1] - my) * (p[1] - my);
      if (d2 < bd2) { bd2 = d2; best = p[2]; }
    });
    if (best >= 0) { inspect(best); }
  }

  function spectrumSvg(sp) {
    var labels = ["D₀.₅", "D₁", "D₂", "D∞"], W = 360, H = 120, L = 8, T = 18, B = 22, bw = 60, gap = (W - 2 * L - 4 * bw) / 3;
    var mx = Math.max(sp[0], sp[1], sp[2], sp[3]) || 1;
    var s = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Local diversity spectrum: ' +
      labels.map(function (l, i) { return l + " " + sp[i].toFixed(3); }).join(", ") + '">';
    for (var i = 0; i < 4; i++) {
      var h = (H - T - B) * sp[i] / mx, x = L + i * (bw + gap), y = H - B - h;
      s += '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + bw + '" height="' + h.toFixed(1) + '" rx="3" style="fill:var(' + (i === 1 ? "--mint-green-deep" : "--mint-green") +
        ')" fill-opacity="' + (i === 1 ? 1 : 0.55) + '"/>';
      s += '<text x="' + (x + bw / 2).toFixed(1) + '" y="' + (y - 4).toFixed(1) + '" font-size="11" text-anchor="middle" style="fill:var(--ink)">' + sp[i].toFixed(3) + "</text>";
      s += '<text x="' + (x + bw / 2).toFixed(1) + '" y="' + (H - 6) + '" font-size="12" text-anchor="middle" style="fill:var(--muted)">' + labels[i] + "</text>";
    }
    return s + "</svg>";
  }

  function itemHtml(it) {
    var h = '<div class="item" data-item="' + esc(it.item_id) + '"><span class="iid">' + esc(it.item_id) + "</span>" + esc(it.prompt_text);
    if (it.structure === "yesno") {
      h += '<div><span class="truth">Answer: ' + (it.answer === "yes" ? "Yes" : "No") + "</span>" + (it.pair_id ? ' <span class="muted">(twin pair ' + esc(it.pair_id) + ")</span>" : "") + "</div>";
    } else {
      h += "<ol>";
      Object.keys(it.options).sort().forEach(function (k) {
        var ans = String(it.answer) === k;
        h += '<li class="' + (ans ? "ans" : "") + '">' + esc(k) + ". " + esc(it.options[k]) + (ans ? " ✓" : "") + "</li>";
      });
      h += "</ol>";
    }
    var sp = it.evidence_span;
    h += '<div class="muted">Evidence ' + fmtSpan(sp) + '<span class="span-mini"><i style="left:' + (sp[0] / 15 * 100).toFixed(1) + "%;width:" +
      Math.max(2, (sp[1] - sp[0]) / 15 * 100).toFixed(1) + '%"></i></span>' + esc(it.scope) + "</div></div>";
    return h;
  }

  function inspect(i) {
    bst.sel = i;
    var c = BENCH.clips[i];
    var h = '<h3>' + esc(c.clip_id) + ' <span class="muted">' + esc(c.film_title) + "</span></h3>";
    h += '<div class="video-wrap"><iframe id="yt-inspect" title="YouTube: ' + esc(c.film_title) + '" src="' + esc(embedUrl(c)) +
      '" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen referrerpolicy="strict-origin-when-cross-origin"></iframe></div>';
    h += '<div class="video-meta"><span class="badge" id="inspect-ts">' + esc(tsBadge(c)) + '</span><a class="btn btn-primary" id="inspect-open" href="' +
      esc(watchUrl(c)) + '" target="_blank" rel="noopener">Open at Timestamp on YouTube ↗</a></div>';
    h += '<div class="lbl">Scene caption</div><p class="caption" id="inspect-caption">' + esc(c.caption) + "</p>";
    h += '<div class="lbl">Local diversity spectrum (within the clip)</div><div class="spec">' + spectrumSvg(c.spectrum) + "</div>";
    h += '<div class="items">';
    ["yesno", "choice", "score"].forEach(function (s) {
      var its = c.items.filter(function (it) { return it.structure === s; });
      h += "<h4>" + structName(s) + " (" + its.length + ")</h4>";
      if (!its.length) { h += '<p class="muted">No ' + structName(s) + " items for this clip.</p>"; }
      its.forEach(function (it) { h += itemHtml(it); });
    });
    h += "</div>";
    $("inspector").innerHTML = h;
    $("inspector").setAttribute("data-clip", c.clip_id);
    var rows = document.querySelectorAll("#clip-table tbody tr");
    for (var k = 0; k < rows.length; k++) { rows[k].classList.toggle("sel", +rows[k].getAttribute("data-i") === i); }
    drawMap();
  }

  function renderTable() {
    var q = bst.search.trim().toLowerCase();
    var idx = [];
    BENCH.clips.forEach(function (c, i) {
      if (!q || c.caption.toLowerCase().indexOf(q) >= 0 || c.clip_id.toLowerCase().indexOf(q) >= 0 ||
          c.film_title.toLowerCase().indexOf(q) >= 0) { idx.push(i); }
    });
    idx.sort(function (a, b) {
      var A = BENCH.clips[a], B = BENCH.clips[b];
      if (bst.sort === "d1-desc") { return B.d1 - A.d1; }
      if (bst.sort === "d1-asc") { return A.d1 - B.d1; }
      return A.clip_id < B.clip_id ? -1 : (A.clip_id > B.clip_id ? 1 : 0);
    });
    var h = "";
    idx.forEach(function (i) {
      var c = BENCH.clips[i];
      h += '<tr data-i="' + i + '"' + (bst.sel === i ? ' class="sel"' : "") + "><td><b>" + esc(c.clip_id) + '</b></td><td class="num">' + c.d1.toFixed(3) +
        '</td><td class="num">' + c.n.yesno + '</td><td class="num">' + c.n.choice + '</td><td class="num">' + c.n.score + "</td><td>" + esc(c.caption) + "</td></tr>";
    });
    document.querySelector("#clip-table tbody").innerHTML = h;
    $("row-count").textContent = idx.length + " of " + BENCH.clips.length + " clips";
  }

  function wireBench() {
    $("umap").addEventListener("click", mapClick);
    $("toggle-top").addEventListener("change", function () { bst.showTop = $("toggle-top").checked; drawMap(); });
    $("search").addEventListener("input", function () { bst.search = $("search").value; renderTable(); });
    $("sort").addEventListener("change", function () { bst.sort = $("sort").value; renderTable(); });
    document.querySelector("#clip-table tbody").addEventListener("click", function (e) {
      var tr = e.target.closest("tr[data-i]"); if (tr) { inspect(+tr.getAttribute("data-i")); }
    });
    var t = null;
    window.addEventListener("resize", function () { clearTimeout(t); t = setTimeout(drawMap, 120); });
  }

  function fail(err) {
    var el = $("load-error");
    el.hidden = false;
    el.textContent = "Could not load the demo data (" + err.message + ").";
  }

  function init() {
    $("tab-models").addEventListener("click", function () { showTab("models"); });
    $("tab-bench").addEventListener("click", function () { showTab("bench"); });
    loadData("demo_data", "DEMO_DATA").then(function (d) {
      DEMO = d; wireModels(); renderModels();
      document.body.setAttribute("data-demo-ready", "1");
    }).catch(fail);
    loadData("bench_data", "BENCH_DATA").then(function (d) {
      BENCH = d; renderKpis(); renderTable(); wireBench();
      if (!$("panel-bench").hidden) { drawMap(); }
      document.body.setAttribute("data-bench-ready", "1");
    }).catch(fail);
    if (location.hash === "#bench") { showTab("bench"); }
  }
  if (document.readyState === "loading") { document.addEventListener("DOMContentLoaded", init); } else { init(); }
})();
