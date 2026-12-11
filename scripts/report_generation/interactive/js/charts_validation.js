/* RPM-006-C: Validation-section renderers (val.*), payload from interactive/payload_validation.py.
 *   val.error_bars          agent-count error value counts (log y)
 *   val.error_hist_status   dwelling-count signed error histogram, one legend-toggle trace per status
 *   val.deso_map            DeSO choropleth (3 views), no-data polygons grey + hatched
 *   val.measure_scatter     probability / count panel of one measurement page; points, or
 *                           log-count density over the full data + toggleable stratified sample
 * Only depends on window.CP (core.js) and window.Plotly at render time. */
(function () {
  "use strict";
  if (!window.CP || typeof window.CP.register !== "function") {
    console.error("charts_validation.js: window.CP missing (core.js must load first)");
    return;
  }
  var CP = window.CP;
  var T = CP.tokens;
  var GL_MIN = 5000; /* RPM-006 Sec.1: scattergl only for traces above ~5k points */

  /* ---------- own styles (scoped to val-* classes) ---------- */
  (function injectStyle() {
    var css =
      ".val-wrap{display:flex;flex-direction:column;height:100%;min-width:0}" +
      ".val-toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px 12px;padding:0 0 8px;" +
      "font:500 11.5px/1.3 " + T.fonts.mono + ";color:" + T.ink3 + "}" +
      ".val-plot{flex:1 1 auto;min-height:0;min-width:0}" +
      ".val-legend{display:flex;flex-wrap:wrap;gap:6px 14px;padding:8px 0 0;font:400 11.5px/1.3 " + T.fonts.mono + ";color:" + T.ink2 + "}" +
      ".val-legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;vertical-align:-2px;border:1px solid " + T.rule + "}" +
      ".val-legend i.hatch{background:repeating-linear-gradient(45deg," + T.ink3 + " 0 1px,#e4e6ea 1px 4px)}" +
      ".val-ramp{display:inline-block;width:120px;height:10px;border-radius:2px;vertical-align:-1px;margin:0 6px}" +
      ".val-metrics .cp-table td,.val-metrics .cp-table th{white-space:normal}" +
      ".val-metrics .cp-table td:first-child{font-family:" + T.fonts.body + ";font-size:13px;color:" + T.ink2 + "}" +
      ".val-mismatch p{margin:0}";
    var s = document.createElement("style");
    s.setAttribute("data-owner", "charts_validation");
    s.textContent = css;
    (document.head || document.documentElement).appendChild(s);
  })();

  /* ---------- helpers ---------- */
  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  var SUP = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
              "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
  function pow10Label(k, isCount) {
    if (isCount && k >= 0) {
      var v = Math.pow(10, k);
      return v >= 1e6 ? (v / 1e6) + "M" : v >= 1e3 ? (v / 1e3) + "k" : String(v);
    }
    return "10" + String(k).split("").map(function (c) { return SUP[c] || c; }).join("");
  }
  function sig(v, d) {
    if (v === null || v === undefined || !isFinite(v)) return "—";
    if (v === 0) return "0";
    var a = Math.abs(v);
    return (a >= 1e-3 && a < 1e5) ? String(Number(v.toPrecision(d || 4))) : v.toExponential((d || 4) - 1);
  }
  function lin(a, b, t) { return a + (b - a) * t; }
  function hex2rgb(h) { h = h.replace("#", ""); return [0, 2, 4].map(function (i) { return parseInt(h.substr(i, 2), 16); }); }
  function rgb2hex(c) { return "#" + c.map(function (v) { return ("0" + Math.round(v).toString(16)).slice(-2); }).join(""); }
  function mix(h1, h2, t) { var a = hex2rgb(h1), b = hex2rgb(h2); return rgb2hex([0, 1, 2].map(function (i) { return lin(a[i], b[i], t); })); }

  /* Category colours: the deck's categorical series while it suffices (neutral grey excluded);
   * past that, evenly spaced hues at fixed lightness -- grouping only, the PDF omits the legend
   * past 15 categories for the same reason. */
  function categoryColors(n) {
    var base = T.series.filter(function (c) { return c.toLowerCase() !== T.neutral.toLowerCase(); });
    if (n <= base.length) return base.slice(0, n);
    var out = [];
    for (var i = 0; i < n; i++) out.push("hsl(" + Math.round((i * 360 / n + 212) % 360) + ",62%," + (i % 2 ? 50 : 40) + "%)");
    return out;
  }
  // Shared with the Output section via CP.tokens.status; `order` kept for call-site compatibility.
  function statusColor(status, order) {
    return (T.status && T.status[status]) || T.neutral;
  }
  function gtSpan(s) { return '<span style="color:' + mix(T.gt, "#ffffff", 0.35) + '">' + s + "</span>"; }
  function synSpan(s) { return '<span style="color:' + mix(T.synth, "#ffffff", 0.3) + '">' + s + "</span>"; }

  function frame(el, withToolbar, withLegend) {
    el.innerHTML = "";
    var wrap = document.createElement("div"); wrap.className = "val-wrap";
    var tb = null, lg = null;
    if (withToolbar) { tb = document.createElement("div"); tb.className = "val-toolbar"; wrap.appendChild(tb); }
    var plot = document.createElement("div"); plot.className = "val-plot"; wrap.appendChild(plot);
    if (withLegend) { lg = document.createElement("div"); lg.className = "val-legend"; wrap.appendChild(lg); }
    el.appendChild(wrap);
    return { plot: plot, toolbar: tb, legend: lg };
  }

  function segControl(labels, active, onPick) {
    var seg = document.createElement("div"); seg.className = "seg"; seg.setAttribute("role", "group");
    var btns = labels.map(function (lbl, i) {
      var b = document.createElement("button"); b.type = "button"; b.textContent = lbl;
      b.setAttribute("aria-pressed", i === active ? "true" : "false");
      b.addEventListener("click", function () {
        btns.forEach(function (x, j) { x.setAttribute("aria-pressed", j === i ? "true" : "false"); });
        onPick(i);
      });
      seg.appendChild(b);
      return b;
    });
    return seg;
  }

  /* ---------- val.error_bars ---------- */
  CP.register("val.error_bars", function (el, d) {
    var xs = d.xs.map(String);
    var colors = d.xs.map(function (x) { return x === 0 ? T.accent : T.synth; });
    var text = d.xs.map(function (x, i) {
      return "error = " + x + (x === 0 ? " (exact match)" : " (genuine defect)") +
        "<br>tracts: " + CP.fmt.int(d.ys[i]) + "<br>share: " + CP.fmt.pct(d.ys[i] / d.n_total, 4);
    });
    var ymax = Math.max.apply(null, d.ys);
    Plotly.newPlot(el, [{
      type: "bar", x: xs, y: d.ys, marker: { color: colors }, width: xs.length < 3 ? 0.35 : 0.6,
      text: text, textposition: "none", hovertemplate: "%{text}<extra></extra>"
    }], CP.layout({
      xaxis: { title: { text: d.xlabel }, type: "category" },
      yaxis: { title: { text: d.ylabel }, type: "log", range: [0, Math.log10(ymax) + 0.3] },
      showlegend: false, bargap: 0.3
    }), CP.config);
  });

  /* ---------- val.error_hist_status ---------- */
  CP.register("val.error_hist_status", function (el, d) {
    var traces = d.series.map(function (s) {
      return {
        type: "bar", name: s.status, x: s.x, y: s.y, width: 0.9, opacity: 0.85,
        marker: { color: statusColor(s.status, d.status_order) },
        text: s.x.map(function (x, i) {
          return "<b>" + esc(s.status) + "</b><br>signed error = " + x + "  (bin [" + (x - 0.5) + ", " + (x + 0.5) + "))" +
            "<br>tracts: " + CP.fmt.int(s.y[i]) + " (" + CP.fmt.pct(s.y[i] / s.n, 2) + " of " + esc(s.status) + ")";
        }),
        textposition: "none", hovertemplate: "%{text}<extra></extra>"
      };
    });
    Plotly.newPlot(el, traces, CP.layout({
      barmode: "overlay",
      xaxis: { title: { text: d.xlabel }, zeroline: true, zerolinecolor: T.ink3 },
      yaxis: { title: { text: d.ylabel } },
      shapes: [{ type: "line", xref: "x", yref: "paper", x0: 0, x1: 0, y0: 0, y1: 1, line: { color: T.ink3, width: 1 } }],
      legend: { title: { text: "status (click to toggle)  " } }
    }), CP.config);
  });

  /* ---------- val.deso_map ---------- */
  function decodeGeom(geom, scale) {
    /* [[ring(delta ints), ...], ...] -> GeoJSON geometry */
    var polys = geom.map(function (rings) {
      return rings.map(function (r) {
        var out = [], x = 0, y = 0;
        for (var i = 0; i < r.length; i += 2) { x += r[i]; y += r[i + 1]; out.push([x / scale, y / scale]); }
        return out;
      });
    });
    return polys.length === 1 ? { type: "Polygon", coordinates: polys[0] } : { type: "MultiPolygon", coordinates: polys };
  }

  var hatchSeq = 0;
  CP.register("val.deso_map", function (el, d) {
    var M = d.matched, N = d.nodata, statuses = d.statuses, order = d.status_order || d.statuses;
    var features = [];
    M.id.forEach(function (id, i) { features.push({ type: "Feature", id: id, properties: {}, geometry: decodeGeom(M.geom[i], d.scale) }); });
    N.id.forEach(function (id, i) { features.push({ type: "Feature", id: id, properties: {}, geometry: decodeGeom(N.geom[i], d.scale) }); });
    var geojson = { type: "FeatureCollection", features: features };

    var NODATA = "#e4e6ea", line = { color: "#ffffff", width: 0.25 };
    var stName = function (i) { return statuses[i]; };
    var agentText = M.id.map(function (id, i) {
      return "<b>" + esc(id) + "</b><br>agent-count error: " + M.agent_err[i] +
        (M.agent_err[i] === 0 ? " (exact match)" : " (mismatch)") +
        "<br>agents declared → reconstructed: " + CP.fmt.int(M.agent_decl[i]) + " → " + CP.fmt.int(M.agent_recon[i]) +
        "<br>status: " + esc(stName(M.status[i]));
    });
    var dwellText = M.id.map(function (id, i) {
      var e = M.dwelling_err[i];
      return "<b>" + esc(id) + "</b><br>dwelling signed error: " + (e > 0 ? "+" : "") + e +
        "<br>status: " + esc(stName(M.status[i])) + "<br>agent-count error: " + M.agent_err[i];
    });
    var maxAbs = Math.max(1, Math.max.apply(null, M.dwelling_err.map(Math.abs)));
    var nS = statuses.length;
    var stScale = [];
    statuses.forEach(function (s, i) {
      var c = statusColor(s, order);
      stScale.push([i / nS, c]); stScale.push([(i + 1) / nS, c]);
    });
    var base = { type: "choropleth", geojson: geojson, featureidkey: "id", marker: { line: line },
                 hovertemplate: "%{text}<extra></extra>", showscale: false };
    var traces = [
      Object.assign({}, base, { name: "no data", locations: N.id, z: N.id.map(function () { return 0; }),
        colorscale: [[0, NODATA], [1, NODATA]], marker: { line: { color: T.ink3, width: 0.3 } },
        text: N.id.map(function (id) { return "<b>" + esc(id) + "</b><br>no dynamo data (2018-vintage-only DeSO)<br>status: —"; }) }),
      Object.assign({}, base, { name: "agent error", locations: M.id, text: agentText,
        z: M.agent_err.map(function (v) { return v === 0 ? 0 : 1; }), zmin: 0, zmax: 1,
        colorscale: [[0, T.accent], [0.5, T.accent], [0.5, T.synth], [1, T.synth]] }),
      Object.assign({}, base, { name: "dwelling by status", locations: M.id, text: dwellText, visible: false,
        z: M.status.map(function (i) { return i + 0.5; }), zmin: 0, zmax: nS, colorscale: stScale }),
      Object.assign({}, base, { name: "dwelling signed error", locations: M.id, text: dwellText, visible: false,
        z: M.dwelling_err, zmin: -maxAbs, zmax: maxAbs, zmid: 0, showscale: true,
        colorscale: [[0, "#1d4fa3"], [0.5, "#e9eaee"], [1, "#e34948"]],
        colorbar: { title: { text: "signed<br>error", font: { size: 11 } }, thickness: 10, len: 0.5, x: 1, y: 0.5 } })
    ];

    var f = frame(el, true, true);
    var plotEl = f.plot;
    var hatchId = "val-hatch-" + (++hatchSeq);
    function applyHatch() {
      var svg = plotEl.querySelector("svg.main-svg");
      if (!svg) return;
      var defs = svg.querySelector("defs");
      if (defs && !defs.querySelector("#" + hatchId)) {
        var ns = "http://www.w3.org/2000/svg";
        var p = document.createElementNS(ns, "pattern");
        p.setAttribute("id", hatchId); p.setAttribute("patternUnits", "userSpaceOnUse");
        p.setAttribute("width", "4"); p.setAttribute("height", "4"); p.setAttribute("patternTransform", "rotate(45)");
        var r = document.createElementNS(ns, "rect"); r.setAttribute("width", "4"); r.setAttribute("height", "4"); r.setAttribute("fill", NODATA);
        var l = document.createElementNS(ns, "line"); l.setAttribute("x1", "0"); l.setAttribute("y1", "0"); l.setAttribute("x2", "0"); l.setAttribute("y2", "4");
        l.setAttribute("stroke", T.ink3); l.setAttribute("stroke-width", "1.2");
        p.appendChild(r); p.appendChild(l); defs.appendChild(p);
      }
      var groups = plotEl.querySelectorAll(".choroplethlayer > .trace");
      if (groups[0]) groups[0].querySelectorAll("path.choroplethlocation").forEach(function (path) {
        path.style.fill = "url(#" + hatchId + ")"; path.style.fillOpacity = "1";
      });
    }

    var legends = [
      [["exact match", T.accent], ["mismatch", T.synth]],
      statuses.map(function (s) { return [s, statusColor(s, order)]; }),
      null
    ];
    function drawLegend(view) {
      var h = "";
      if (legends[view]) legends[view].forEach(function (it) { h += '<span><i style="background:' + it[1] + '"></i>' + esc(it[0]) + "</span>"; });
      else h += '<span>reconstructed − declared: −' + maxAbs + '<span class="val-ramp" style="background:linear-gradient(90deg,#1d4fa3,#e9eaee,#e34948)"></span>+' + maxAbs + "</span>";
      h += '<span><i class="hatch"></i>no dynamo data (' + CP.fmt.int(N.id.length) + " polygons)</span>";
      f.legend.innerHTML = h;
    }
    var views = ["Agent-count error", "Dwelling error, by status", "Dwelling signed error"];
    f.toolbar.appendChild(segControl(views, 0, function (v) {
      Plotly.restyle(plotEl, { visible: [true, v === 0, v === 1, v === 2] }, [0, 1, 2, 3]);
      drawLegend(v);
    }));
    var info = document.createElement("span");
    info.textContent = CP.fmt.int(M.id.length) + " matched DeSO · simplified " + d.simplify_tolerance_m + " m (EPSG:3006) · scroll/drag to zoom & pan";
    f.toolbar.appendChild(info);
    drawLegend(0);

    var cfg = Object.assign({}, CP.config, { scrollZoom: true });
    return Plotly.newPlot(plotEl, traces, CP.layout({
      geo: { fitbounds: "locations", visible: false, projection: { type: "mercator" }, bgcolor: T.card,
             showframe: false, showcoastlines: false, showland: false, showcountries: false },
      margin: { l: 4, r: 4, t: 4, b: 4 }, showlegend: false, dragmode: "pan"
    }), cfg).then(function () {
      applyHatch();
      plotEl.on("plotly_afterplot", applyHatch);
    });
  });

  /* ---------- val.measure_scatter ---------- */
  CP.register("val.measure_scatter", function (el, d) {
    var isCount = d.panel === "count";
    var floor = d.floor;
    var cats = d.categories, colors = categoryColors(cats.length);
    var P = d.points;
    var plotVal = function (v) { return Math.log10(isCount && v <= 0 ? floor : v); };
    var fmtV = function (v) { return isCount ? CP.fmt.int(v) : sig(v, 4); };

    function hoverText(i) {
      var s = "";
      if (P.t) s += "tract <b>" + esc(P.t_list[P.t[i]]) + "</b><br>";
      if (P.k) s += "category: " + esc(P.k_list[P.k[i]]) + "<br>" + d.color_label + ": " + esc(cats[P.c[i]]) + "<br>";
      else s += "category: <b>" + esc(cats[P.c[i]]) + "</b><br>";
      var x = P.x[i], y = P.y[i];
      if (isCount) {
        s += gtSpan("expected (ground truth): " + fmtV(x)) + "<br>" + synSpan("actual (synthetic): " + fmtV(y));
        s += "<br>abs error: " + CP.fmt.int(Math.abs(y - x)) + (x > 0 ? "  ·  rel: " + CP.fmt.pct((y - x) / x, 1) : "");
        if (x <= 0 || y <= 0) s += "<br><i>zero shown at axis floor " + floor + "</i>";
      } else {
        s += gtSpan("ground truth p: " + fmtV(x)) + "<br>" + synSpan("synthetic p: " + fmtV(y));
        s += "<br>ratio synth/gt: " + sig(y / x, 3);
      }
      return s;
    }

    /* point traces: one per category with legend when the PDF shows one, else a single trace */
    function pointTraces(visible, isSample) {
      var n = P.x.length, idxByCat = {};
      for (var i = 0; i < n; i++) (idxByCat[P.c[i]] = idxByCat[P.c[i]] || []).push(i);
      var mk = function (idx, name, color, showlegend) {
        return {
          type: idx.length > GL_MIN ? "scattergl" : "scatter", mode: "markers", name: name, visible: visible,
          showlegend: showlegend,
          x: idx.map(function (i) { return plotVal(P.x[i]); }), y: idx.map(function (i) { return plotVal(P.y[i]); }),
          text: idx.map(hoverText), hovertemplate: "%{text}<extra></extra>",
          marker: { size: isSample ? 4.5 : 5, opacity: isSample ? 0.55 : 0.4, color: color, line: { width: 0 } }
        };
      };
      if (d.show_legend) {
        return cats.map(function (c, ci) { return idxByCat[ci] ? mk(idxByCat[ci], c, colors[ci], true) : null; })
          .filter(Boolean);
      }
      var all = []; for (var j = 0; j < n; j++) all.push(j);
      var t = mk(all, isSample ? "sample" : "pairs", null, false);
      t.marker.color = all.map(function (i) { return colors[P.c[i]]; });
      return [t];
    }

    var lo = d.lo, hi = d.hi, pad = (hi - lo) * 0.04 || 0.1;
    var rng = [lo - pad, hi + pad];
    var ticks = [];
    for (var k = Math.ceil(rng[0]); k <= Math.floor(rng[1]); k++) ticks.push(k);
    var axisCommon = { tickvals: ticks, ticktext: ticks.map(function (k) { return pow10Label(k, isCount); }),
                       range: rng, zeroline: false };
    var diag = { type: "scatter", mode: "lines", x: [lo, hi], y: [lo, hi], hoverinfo: "skip", showlegend: false,
                 line: { color: T.ink3, dash: "dash", width: 1 } };

    var traces = [], sampleIdx = [];
    var dens = d.mode === "density";
    var f = frame(el, dens, false);
    if (dens) {
      var D = d.density, nb = D.nb, centers = [];
      for (var b = 0; b < nb; b++) centers.push(D.e0 + (b + 0.5) * D.de);
      var edge = function (b) { return Math.pow(10, D.e0 + b * D.de); };
      var zLog = D.z.map(function (row) { return row.map(function (v) { return v ? Math.log10(v) : null; }); });
      var text = D.z.map(function (row, yi) {
        return row.map(function (v, xi) {
          if (!v) return "";
          return (isCount ? "expected" : "ground truth p") + " ∈ [" + sig(edge(xi), 3) + ", " + sig(edge(xi + 1), 3) + ")<br>" +
                 (isCount ? "actual" : "synthetic p") + " ∈ [" + sig(edge(yi), 3) + ", " + sig(edge(yi + 1), 3) + ")<br>" +
                 "pairs in bin: <b>" + CP.fmt.int(v) + "</b>";
        });
      });
      var cmax = Math.log10(Math.max(D.max, 10));
      var cticks = []; for (var c = 0; c <= Math.floor(cmax); c++) cticks.push(c);
      traces.push({
        type: "heatmap", x: centers, y: centers, z: zLog, text: text, hovertemplate: "%{text}<extra></extra>",
        zmin: 0, zmax: cmax, hoverongaps: false, xgap: 0, ygap: 0, name: "density",
        colorscale: [[0, "#dfe7f5"], [0.35, "#7fa3dc"], [0.7, T.accent], [1, T.ink]],
        colorbar: { title: { text: "pairs", font: { size: 11 } }, thickness: 9, len: 0.75,
                    tickvals: cticks, ticktext: cticks.map(function (c) { return pow10Label(c, true); }) },
        showlegend: false
      });
    }
    traces.push(diag);
    /* Points mode: traces drawn now. Density mode: the sample traces are only created on the first
     * toggle, so a page full of density panels does not hold one WebGL context per panel. */
    if (!dens) pointTraces(true, false).forEach(function (t) { traces.push(t); });

    var note = dens
      ? "density: all " + CP.fmt.int(d.n) + " pairs (log colour)"
      : CP.fmt.int(d.n) + " pairs";
    var annotation = { xref: "paper", yref: "paper", x: 0.01, y: 0.99, xanchor: "left", yanchor: "top", showarrow: false,
                       text: note, align: "left", font: { size: 10.5, color: T.ink3 }, bgcolor: "rgba(255,255,255,0.8)" };
    var layoutObj = CP.layout({
      title: { text: d.title, font: { size: 14 } },
      xaxis: Object.assign({ title: { text: gtSpan2(d.xlabel) } }, axisCommon),
      yaxis: Object.assign({ title: { text: synSpan2(d.ylabel) }, scaleanchor: "x", scaleratio: 1 }, axisCommon),
      annotations: [annotation], showlegend: !!d.show_legend && !dens,
      legend: { orientation: "h", y: -0.22, yanchor: "top", x: 0, font: { size: 10.5 } },
      margin: { t: 40, r: dens ? 10 : 14, b: d.show_legend ? 80 : 48 }
    });
    function gtSpan2(s) { return '<span style="color:' + T.gt + '">' + s + "</span>"; }
    function synSpan2(s) { return '<span style="color:' + T.synth + '">' + s + "</span>"; }

    if (dens) {
      var on = false;
      var btn = document.createElement("button");
      btn.type = "button"; btn.className = "seg-btn";
      var wrapSeg = document.createElement("div"); wrapSeg.className = "seg";
      var setLabel = function () {
        btn.textContent = (on ? "Hide" : "Show") + " sample (" + CP.fmt.int(d.n_sample) + " pts)";
        btn.setAttribute("aria-pressed", on ? "true" : "false");
      };
      setLabel();
      wrapSeg.appendChild(btn);
      f.toolbar.appendChild(wrapSeg);
      var lab = document.createElement("span");
      lab.textContent = "seeded sample, stratified by " + d.color_label + "; metrics use all " + CP.fmt.int(d.n) + " pairs";
      f.toolbar.appendChild(lab);
      btn.addEventListener("click", function () {
        on = !on; setLabel();
        if (on && !sampleIdx.length) {
          var add = pointTraces(true, true), base = f.plot.data.length;
          add.forEach(function (t, i) { sampleIdx.push(base + i); });
          Plotly.addTraces(f.plot, add);
        } else {
          Plotly.restyle(f.plot, { visible: on }, sampleIdx);
        }
        Plotly.relayout(f.plot, {
          "annotations[0].text": note + (on ? "<br>+ stratified sample n = " + CP.fmt.int(d.n_sample) : ""),
          showlegend: on && !!d.show_legend
        });
      });
    }
    Plotly.newPlot(f.plot, traces, layoutObj, CP.config);
  });
})();
