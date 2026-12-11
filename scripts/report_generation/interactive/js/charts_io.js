/* RPM-006-B: Input + Output renderers (kinds io.*). Data comes from
   interactive/payload_io.py; theme/config/format helpers from core.js (CP). */
(function () {
  "use strict";
  var CP = window.CP;
  if (!CP || !CP.register) { return; }

  var GL_ABOVE = 5000;

  // ── helpers ───────────────────────────────────────────────────────────────
  function T() { return CP.tokens; }
  function scatterType(n) { return n > GL_ABOVE ? "scattergl" : "scatter"; }
  function rgba(hex, a) {
    var h = hex.replace("#", "");
    if (h.length === 3) { h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2]; }
    var n = parseInt(h, 16);
    return "rgba(" + ((n >> 16) & 255) + "," + ((n >> 8) & 255) + "," + (n & 255) + "," + a + ")";
  }
  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c];
    });
  }
  function int(n) { return n == null ? "n/a" : CP.fmt.int(n); }
  function pct(x, d) { return x == null ? "n/a" : CP.fmt.pct(x, d == null ? 2 : d); }
  function num(x, d) { return x == null ? "n/a" : CP.fmt.num(x, d == null ? 4 : d); }
  function sci(x) {
    if (x == null) { return "n/a"; }
    return Math.abs(x) >= 0.001 ? x.toFixed(5) : x.toExponential(3);
  }
  function relErr(declared, actual) {
    return declared ? 100 * (actual - declared) / declared : null;
  }
  function signedPct(x, d) {
    if (x == null) { return "n/a"; }
    return (x > 0 ? "+" : "") + x.toFixed(d == null ? 4 : d) + "%";
  }
  function signedInt(n) { return n == null ? "n/a" : (n > 0 ? "+" : "") + CP.fmt.int(n); }
  function plot(el, traces, layout) {
    return Plotly.newPlot(el, traces, CP.layout(layout || {}), CP.config);
  }
  function axisTitle(t) { return { text: t }; }
  // Solver status -> colour, shared with the Validation section via CP.tokens.status.
  function statusColor(s) {
    var t = T();
    return (t.status && t.status[s]) || t.neutral;
  }
  function symmetricRange(vals) {
    var m = 0;
    vals.forEach(function (v) { if (v != null && Math.abs(v) > m) { m = Math.abs(v); } });
    m = m > 0 ? m * 1.1 : 0.01; // all-zero error: a small fixed span, not a degenerate axis
    return [-m, m];
  }
  function diagLine(lo, hi, name) {
    return {
      type: "scatter", mode: "lines", x: [lo, hi], y: [lo, hi], name: name || "y = x",
      line: { color: T().ink3, dash: "dash", width: 1.2 }, hoverinfo: "skip"
    };
  }

  // ── Input: population pyramid ────────────────────────────────────────────
  CP.register("io.pyramid", function (el, d) {
    var t = T();
    function tr(name, pctArr, absArr, color, sign) {
      return {
        type: "bar", orientation: "h", name: name, y: d.labels, x: pctArr,
        marker: { color: color },
        customdata: d.labels.map(function (_, i) { return [Math.abs(pctArr[i]), absArr[i]]; }),
        hovertemplate: "<b>%{y}</b> · " + name + "<br>%{customdata[0]:.2f}% of population" +
          "<br>%{customdata[1]:,} agents<extra></extra>"
      };
    }
    var all = d.male_pct.concat(d.female_pct).map(Math.abs);
    var mx = Math.ceil(Math.max.apply(null, all));
    var step = mx > 10 ? 5 : (mx > 4 ? 2 : 1), vals = [];
    for (var v = -Math.ceil(mx / step) * step; v <= mx + 1e-9; v += step) { vals.push(v); }
    plot(el, [tr("male", d.male_pct, d.male_abs, t.series[0]), tr("female", d.female_pct, d.female_abs, t.series[1])], {
      barmode: "overlay", bargap: 0.25,
      title: { text: "Population pyramid" },
      xaxis: { title: axisTitle("% of population"), tickvals: vals, ticktext: vals.map(function (v) { return Math.abs(v) + "%"; }),
               zeroline: true, zerolinecolor: t.ink3 },
      yaxis: { title: axisTitle("age group"), categoryorder: "array", categoryarray: d.labels },
      legend: { orientation: "h", y: -0.18 }
    });
  });

  // ── Input: household-size bars ───────────────────────────────────────────
  CP.register("io.hhsize", function (el, d) {
    plot(el, [{
      type: "bar", x: d.sizes, y: d.pct, name: "households", marker: { color: T().accent },
      customdata: d.counts,
      hovertemplate: "<b>size %{x}</b><br>%{y:.2f}% of households<br>%{customdata:,} households<extra></extra>"
    }], {
      title: { text: "Households by size" },
      xaxis: { title: axisTitle("household size"), type: "category" },
      yaxis: { title: axisTitle("% of households") },
      showlegend: false
    });
  });

  // ── Input: agents vs household capacity scatter ──────────────────────────
  CP.register("io.scatter_agents", function (el, d) {
    var n = d.agents.length, type = scatterType(n), traces = [];
    var lo = Infinity, hi = 0;
    d.codes.forEach(function (code, ci) {
      var xs = [], ys = [], cd = [];
      for (var i = 0; i < n; i++) {
        if (d.macroregion[i] !== code) { continue; }
        xs.push(d.agents[i]); ys.push(d.capacity[i]);
        cd.push([d.tract[i], d.status[i] || "n/a"]);
        lo = Math.min(lo, d.agents[i], d.capacity[i]); hi = Math.max(hi, d.agents[i], d.capacity[i]);
      }
      traces.push({
        type: type, mode: "markers", name: code, x: xs, y: ys, customdata: cd,
        marker: { color: d.colors[ci], size: 5, opacity: 0.55 },
        hovertemplate: "<b>tract %{customdata[0]}</b><br>macroregion " + code +
          "<br>agents %{x:,}<br>household capacity %{y:,}<br>status %{customdata[1]}<extra></extra>"
      });
    });
    traces.push(diagLine(Math.max(lo, 1), hi));
    plot(el, traces, {
      title: { text: "Agents vs. household capacity per tract" },
      xaxis: { title: axisTitle("agents (sum over agent columns)"), type: "log" },
      yaxis: { title: axisTitle("household capacity (Σ count × size)"), type: "log" },
      legend: { title: { text: "macroregion" }, font: { size: 10 } }
    });
  });

  // ── Input: population balance (stacked by macroregion) ───────────────────
  CP.register("io.balance", function (el, d) {
    var totals = d.typologies.map(function (_, j) {
      return d.counts.reduce(function (s, row) { return s + row[j]; }, 0);
    });
    var traces = d.codes.map(function (code, ci) {
      return {
        type: "bar", name: code, x: d.typologies, y: d.counts[ci], marker: { color: d.colors[ci] },
        customdata: d.counts[ci].map(function (c, j) {
          return [100 * c / d.n_tracts, totals[j] ? 100 * c / totals[j] : 0];
        }),
        hovertemplate: "<b>%{x}</b> · macroregion " + code + "<br>%{y:,} tracts" +
          "<br>%{customdata[1]:.1f}% of this typology<br>%{customdata[0]:.2f}% of all tracts<extra></extra>"
      };
    });
    plot(el, traces, {
      barmode: "stack", title: { text: "Tract population balance" },
      xaxis: { title: axisTitle("typology (agents vs. household capacity)") },
      yaxis: { title: axisTitle("number of census tracts") },
      legend: { title: { text: "macroregion" }, font: { size: 10 } }
    });
  });

  // ── Rank–probability with macroregion dropdown (Input and Output) ────────
  function rankTrace(series, confs, valueKey, name, code, style) {
    var cd = series.conf.map(function (c) { return confs[c]; });
    return Object.assign({
      type: scatterType(series.rank.length), mode: "lines", name: name,
      x: series.rank, y: series[valueKey], customdata: cd, connectgaps: false,
      hovertemplate: "<b>%{customdata}</b><br>" + name + " · macroregion " + code +
        "<br>rank %{x}<br>probability %{y:.3e}<extra></extra>"
    }, style);
  }
  CP.register("io.rank_probability", function (el, d) {
    var t = T(), out = d.mode === "output", traces = [], groups = []; // groups[k] = trace indexes of option k
    var refStyle = { line: { color: t.ink3, dash: "dash", width: 1.2 } };
    // 0: "All" reference (declared), always visible
    traces.push(rankTrace(d.all, d.confs, "p", out ? "All · ground truth" : "All (national)", "All", refStyle));
    var allIdx = [0];
    if (out) {
      traces.push(rankTrace(d.all, d.confs, "solved", "All · synthetic", "All",
        { line: { color: rgba(t.synth, 0.55), width: 1.2 }, visible: false }));
      allIdx.push(1);
    }
    groups.push(allIdx);
    d.codes.forEach(function (code) {
      var r = d.regions[code], idx = [];
      if (out) {
        idx.push(traces.length);
        traces.push(rankTrace(r, d.confs, "p", "ground truth", code,
          { line: { color: rgba(t.gt, 0.55), width: 1.2 }, visible: false }));
        idx.push(traces.length);
        traces.push(rankTrace(r, d.confs, "solved", "synthetic", code,
          { line: { color: rgba(t.synth, 0.55), width: 1.2 }, visible: false }));
      } else {
        idx.push(traces.length);
        traces.push(rankTrace(r, d.confs, "p", "macroregion " + code, code,
          { line: { color: t.accent, width: 1.6 }, visible: false }));
      }
      groups.push(idx);
    });
    function visFor(k) {
      return traces.map(function (_, i) { return i === 0 || groups[k].indexOf(i) >= 0; });
    }
    var labels = ["All"].concat(d.codes);
    var start = d.codes.length ? 1 : 0;
    visFor(start).forEach(function (v, i) { traces[i].visible = v; });
    var buttons = labels.map(function (lab, k) {
      return { label: k === 0 ? "All" : "macroregion " + lab, method: "restyle", args: ["visible", visFor(k)] };
    });
    plot(el, traces, {
      title: { text: out ? "Household-type probability vs. Input rank" : "Household-type probability vs. rank" },
      xaxis: { title: axisTitle(out ? "rank (per-macroregion ground-truth order, log)" : "rank (dense, descending probability, log)"), type: "log" },
      yaxis: { title: axisTitle("probability (log)"), type: "log", exponentformat: "power" },
      legend: { orientation: "h", y: -0.2 },
      margin: { t: 70 },
      updatemenus: [{
        type: "dropdown", active: start, buttons: buttons, x: 1, xanchor: "right", y: 1.16, yanchor: "top",
        bgcolor: t.card, bordercolor: t.rule, font: { size: 12 }
      }]
    });
  });

  // ── Output: national rank (ground truth vs synthetic) ────────────────────
  CP.register("io.national_rank", function (el, d) {
    var t = T(), a = d.all;
    var cd = a.conf.map(function (c, i) {
      var p = a.p[i], s = a.solved[i];
      return [d.confs[c], p, s, (p && s) ? Math.log10(s / p) : null];
    });
    var hov = "<b>%{customdata[0]}</b><br>rank %{x}<br>ground truth %{customdata[1]:.3e}" +
      "<br>synthetic %{customdata[2]:.3e}<br>log10(synth/gt) %{customdata[3]:.4f}<extra>%{fullData.name}</extra>";
    plot(el, [
      { type: scatterType(a.rank.length), mode: "lines", name: "ground truth (declared)", x: a.rank, y: a.p,
        customdata: cd, line: { color: rgba(t.gt, 0.4), width: 1.2 }, hovertemplate: hov },
      { type: scatterType(a.rank.length), mode: "lines", name: "synthetic (solved)", x: a.rank, y: a.solved,
        customdata: cd, connectgaps: false, line: { color: rgba(t.synth, 0.4), width: 1.2 }, hovertemplate: hov }
    ], {
      title: { text: "National household-type probability vs. ground-truth rank" },
      xaxis: { title: axisTitle("rank (dense, by national ground-truth probability, log)"), type: "log" },
      yaxis: { title: axisTitle("probability (log)"), type: "log", exponentformat: "power" },
      legend: { orientation: "h", y: -0.2 }
    });
  });

  // ── Output: status breakdown ─────────────────────────────────────────────
  CP.register("io.status_bar", function (el, d) {
    plot(el, [{
      type: "bar", x: d.statuses, y: d.counts, marker: { color: d.statuses.map(statusColor) },
      customdata: d.counts.map(function (c) { return 100 * c / d.total; }),
      hovertemplate: "<b>%{x}</b><br>%{y:,} tracts<br>%{customdata:.1f}% of " + int(d.total) + "<extra></extra>"
    }], {
      title: { text: "Output status breakdown" },
      xaxis: { title: axisTitle("status") }, yaxis: { title: axisTitle("number of tracts") },
      showlegend: false
    });
  });

  // ── Output: national age x sex relative error ────────────────────────────
  CP.register("io.national_age_error", function (el, d) {
    var t = T();
    function tr(name, err, dec, rec, color) {
      return {
        type: "bar", orientation: "h", name: name, y: d.ages, x: err, marker: { color: color },
        customdata: d.ages.map(function (_, i) { return [dec[i], rec[i], signedInt(rec[i] - dec[i]), signedPct(err[i], 4)]; }),
        hovertemplate: "<b>%{y}</b> · " + name + "<br>declared %{customdata[0]:,}<br>synthetic %{customdata[1]:,}" +
          "<br>diff %{customdata[2]}<br>relative error %{customdata[3]}<extra></extra>"
      };
    }
    plot(el, [
      tr("Male", d.male_err, d.male_declared, d.male_reconstructed, t.series[0]),
      tr("Female", d.female_err, d.female_declared, d.female_reconstructed, t.series[1])
    ], {
      barmode: "group", title: { text: "National age pyramid relative error" },
      xaxis: { title: axisTitle("relative error (%) by gender"), range: symmetricRange(d.male_err.concat(d.female_err)),
               zeroline: true, zerolinecolor: t.ink3 },
      yaxis: { title: axisTitle("age group"), categoryorder: "array", categoryarray: d.ages },
      legend: { orientation: "h", y: -0.2 }
    });
  });

  // ── Output: total error by gender & population ───────────────────────────
  CP.register("io.national_cat_error", function (el, d) {
    var t = T(), colors = [t.series[0], t.series[1], t.neutral];
    plot(el, [{
      type: "bar", orientation: "h", y: d.cats, x: d.errs, marker: { color: colors },
      customdata: d.cats.map(function (_, i) {
        return [d.declared[i], d.reconstructed[i], signedInt(d.reconstructed[i] - d.declared[i]), signedPct(d.errs[i], 4)];
      }),
      hovertemplate: "<b>%{y}</b><br>declared %{customdata[0]:,}<br>synthetic %{customdata[1]:,}" +
        "<br>diff %{customdata[2]}<br>relative error %{customdata[3]}<extra></extra>"
    }], {
      title: { text: "Total error by gender & population" },
      xaxis: { title: axisTitle("relative error (%)"), range: symmetricRange(d.errs), zeroline: true, zerolinecolor: t.ink3 },
      yaxis: { categoryorder: "array", categoryarray: d.cats.slice().reverse() },
      showlegend: false
    });
  });

  // ── Output: national household-size distribution ─────────────────────────
  CP.register("io.national_hhsize", function (el, d) {
    var t = T();
    function tr(name, pcts, counts, color) {
      return {
        type: "bar", name: name, x: d.sizes, y: pcts, marker: { color: color },
        customdata: d.sizes.map(function (_, i) {
          return [counts[i], signedPct(relErr(d.declared[i], d.reconstructed[i]), 4)];
        }),
        hovertemplate: "<b>size %{x}</b> · " + name + "<br>%{y:.4f}% of households<br>%{customdata[0]:,} households" +
          "<br>relative error (synthetic vs real) %{customdata[1]}<extra></extra>"
      };
    }
    plot(el, [tr("Real", d.declared_pct, d.declared, t.gt), tr("Synthetic", d.solved_pct, d.reconstructed, t.synth)], {
      barmode: "group", title: { text: "Household size distribution" },
      xaxis: { title: axisTitle("household size"), type: "category" },
      yaxis: { title: axisTitle("% of households") },
      legend: { orientation: "h", y: -0.25 }
    });
  });

  // ── Output: fidelity / fitted-vs-ground-truth scatters ───────────────────
  CP.register("io.fidelity_scatter", function (el, d) {
    var t = T(), n = d.x.length, type = scatterType(n), traces = [];
    var lo = Infinity, hi = -Infinity;
    for (var i = 0; i < n; i++) {
      lo = Math.min(lo, d.x[i], d.y[i]); hi = Math.max(hi, d.x[i], d.y[i]);
    }
    var extraLab = d.extra_label === "agent_column" ? "agent column" : (d.extra_label || "");
    function cdRow(i) {
      var abs = d.y[i] - d.x[i], rel = relErr(d.x[i], d.y[i]);
      return [
        d.tract[i], d.extra ? d.extra[i] : "", signedInt(abs),
        rel == null ? "n/a (declared 0)" : signedPct(rel, 2), d.status[i], d.n ? d.n[i] : 1
      ];
    }
    var hov = (d.n ? "<b>%{customdata[5]:,} point(s)</b> · e.g. tract %{customdata[0]}" : "<b>tract %{customdata[0]}</b>") +
      (d.extra ? "<br>" + esc(extraLab) + " %{customdata[1]}" : "") +
      "<br>declared %{x:,}<br>fitted %{y:,}<br>abs error %{customdata[2]}<br>rel error %{customdata[3]}" +
      "<br>status %{customdata[4]}<extra></extra>";
    var order = (d.status_order || []).slice();
    d.status.forEach(function (s) { if (order.indexOf(s) < 0) { order.push(s); } });
    order.forEach(function (s) {
      var xs = [], ys = [], cd = [];
      for (var i = 0; i < n; i++) {
        if (d.status[i] !== s) { continue; }
        xs.push(d.x[i]); ys.push(d.y[i]); cd.push(cdRow(i));
      }
      if (!xs.length) { return; }
      traces.push({
        type: type, mode: "markers", name: s, x: xs, y: ys, customdata: cd,
        marker: { color: statusColor(s), size: 5, opacity: 0.45 }, hovertemplate: hov
      });
    });
    if (n) { traces.push(diagLine(lo, hi)); }
    var fx = [], fy = [], fcd = [];
    for (var j = 0; j < n; j++) {
      if (d.flagged[j]) { fx.push(d.x[j]); fy.push(d.y[j]); fcd.push(cdRow(j)); }
    }
    if (fx.length) {
      traces.push({
        type: type, mode: "markers", name: "mismatch (flagged)", x: fx, y: fy, customdata: fcd,
        marker: { color: "rgba(0,0,0,0)", size: 11, line: { color: t.synth, width: 1.8 } }, hovertemplate: hov
      });
    }
    var sub = d.deduped ? " (" + int(n) + " distinct points of " + int(d.n_rows) + " rows)" : "";
    plot(el, traces, {
      title: { text: d.ylabel.replace(/ \(Output\)$/, "") + " vs. declared" + sub, font: { size: 13 } },
      xaxis: { title: axisTitle(d.xlabel) }, yaxis: { title: axisTitle(d.ylabel) },
      legend: { orientation: "h", y: -0.22 }
    });
  });

  // ── Output: solved vs declared probability ───────────────────────────────
  CP.register("io.solved_vs_declared", function (el, d) {
    var n = d.x.length, type = scatterType(n), traces = [], lo = Infinity, hi = 0;
    d.codes.forEach(function (code, ci) {
      var xs = [], ys = [], cd = [];
      for (var i = 0; i < n; i++) {
        if (d.macroregion[i] !== code) { continue; }
        xs.push(d.x[i]); ys.push(d.y[i]);
        cd.push([d.confs[d.conf[i]], (function (v) { return (v > 0 ? "+" : "") + v.toFixed(4); })(Math.log10(d.y[i] / d.x[i]))]);
        lo = Math.min(lo, d.x[i], d.y[i]); hi = Math.max(hi, d.x[i], d.y[i]);
      }
      traces.push({
        type: type, mode: "markers", name: code, x: xs, y: ys, customdata: cd,
        marker: { color: d.colors[ci], size: 5, opacity: 0.55 },
        hovertemplate: "<b>%{customdata[0]}</b><br>macroregion " + code + "<br>declared %{x:.3e}" +
          "<br>solved %{y:.3e}<br>log10(solved/declared) %{customdata[1]}<extra></extra>"
      });
    });
    if (n) { traces.push(diagLine(lo, hi)); }
    plot(el, traces, {
      title: { text: "Solved vs. declared household-type probability (log-log)" },
      xaxis: { title: axisTitle("declared probability (Input)"), type: "log", exponentformat: "power" },
      yaxis: { title: axisTitle("solved probability (Output)"), type: "log", exponentformat: "power" },
      legend: { title: { text: "macroregion" }, font: { size: 10 } }
    });
  });
})();
