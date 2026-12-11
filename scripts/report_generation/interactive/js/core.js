/* RPM-006 core: window.CP contract (brief Sec.7.2).
 * Loads before every other JS file. Other files only call CP.register(...) at top level;
 * nothing is rendered until DOMContentLoaded, so registration order does not matter. */
(function () {
  "use strict";

  var tokens = {
    paper: "#f6f7f9", card: "#ffffff", ink: "#15171d", ink2: "#4a4f5c", ink3: "#868b97",
    rule: "#dde0e6", accent: "#1d4fa3", accentSoft: "#e8eef9",
    warn: "#eda100", warnBg: "#fdf3dc", neutral: "#9a9ea8",
    gt: "#2a78d6", synth: "#e34948",
    series: ["#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#eda100", "#9a9ea8"],
    /* One solver-status palette for every section, so a status reads the same everywhere. */
    status: { valid: "#1baf7a", population_under: "#eda100", population_over: "#eb6834",
              trivial_single: "#2a78d6", trivial_singles_only: "#9a9ea8" },
    fonts: {
      display: '"Bricolage Grotesque", "Helvetica Neue", Arial, sans-serif',
      body: '"IBM Plex Sans", "Helvetica Neue", Arial, sans-serif',
      mono: '"IBM Plex Mono", ui-monospace, Menlo, monospace'
    }
  };

  /* ---------- helpers ---------- */
  function isPlainObject(v) {
    return v !== null && typeof v === "object" && Object.prototype.toString.call(v) === "[object Object]";
  }
  function clone(v) {
    if (Array.isArray(v)) return v.map(clone);
    if (isPlainObject(v)) { var o = {}; for (var k in v) if (Object.prototype.hasOwnProperty.call(v, k)) o[k] = clone(v[k]); return o; }
    return v;
  }
  /* Objects merge recursively; arrays and scalars in `src` replace. Returns a new object. */
  function merge(base, src) {
    var out = clone(base);
    if (!isPlainObject(src)) return out;
    for (var k in src) {
      if (!Object.prototype.hasOwnProperty.call(src, k)) continue;
      out[k] = (isPlainObject(src[k]) && isPlainObject(out[k])) ? merge(out[k], src[k]) : clone(src[k]);
    }
    return out;
  }
  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function isNum(x) { return typeof x === "number" && isFinite(x); }

  /* ---------- formatting ---------- */
  var fmt = {
    /* 1234567 -> "1,234,567"; null/NaN -> "—" */
    int: function (n) { return isNum(n) ? Math.round(n).toLocaleString("en-US") : "—"; },
    /* x is a FRACTION: 0.1234 -> "12.3%" (digits default 1) */
    pct: function (x, digits) {
      if (!isNum(x)) return "—";
      var d = digits == null ? 1 : digits;
      return (x * 100).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) + "%";
    },
    /* fixed digits with thousands separators (digits default 2) */
    num: function (x, digits) {
      if (!isNum(x)) return "—";
      var d = digits == null ? 2 : digits;
      return x.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
    }
  };

  /* ---------- Plotly theme ---------- */
  var axis = {
    gridcolor: tokens.rule, linecolor: tokens.rule, zerolinecolor: tokens.rule, zerolinewidth: 1,
    tickcolor: tokens.rule, showline: true, ticks: "outside", ticklen: 4,
    tickfont: { family: tokens.fonts.mono, size: 11, color: tokens.ink2 },
    title: { font: { family: tokens.fonts.mono, size: 12, color: tokens.ink2 }, standoff: 10 },
    automargin: true
  };
  var hoverlabel = {
    bgcolor: tokens.ink, bordercolor: tokens.ink, align: "left", namelength: -1,
    font: { family: tokens.fonts.mono, size: 13, color: "#ffffff" }
  };
  var themeLayout = {
    font: { family: tokens.fonts.mono, size: 12, color: tokens.ink2 },
    title: { font: { family: tokens.fonts.display, size: 17, color: tokens.ink }, x: 0, xanchor: "left", xref: "paper" },
    paper_bgcolor: tokens.card, plot_bgcolor: tokens.card,
    colorway: tokens.series.slice(),
    hoverlabel: hoverlabel,
    hovermode: "closest",
    xaxis: axis, yaxis: axis,
    legend: { font: { family: tokens.fonts.mono, size: 11.5, color: tokens.ink2 }, bgcolor: "rgba(255,255,255,0)",
              orientation: "h", x: 0, xanchor: "left", y: 1.02, yanchor: "bottom" },
    coloraxis: { colorbar: { outlinewidth: 0, tickfont: { family: tokens.fonts.mono, size: 11, color: tokens.ink2 } } },
    margin: { l: 56, r: 20, t: 36, b: 48, pad: 0 },
    autosize: true
  };
  /* The template carries axis styling so xaxis2, yaxis3, ... (subplots) pick it up too. */
  var template = {
    layout: merge(themeLayout, {}),
    data: {
      bar: [{ marker: { line: { width: 0 } } }],
      heatmap: [{ colorbar: { outlinewidth: 0, tickfont: { family: tokens.fonts.mono, size: 11 } } }]
    }
  };

  function layout(overrides) {
    var L = merge(merge(themeLayout, { template: template }), overrides || {});
    /* A below-plot legend positioned in paper units (y < 0) collides with the x-axis title at
       some chart heights; pin it to the container bottom and reserve margin for it instead. */
    var lg = L.legend;
    if (lg && lg.orientation === "h" && typeof lg.y === "number" && lg.y < 0 && !lg.yref) {
      lg.yref = "container"; lg.y = 0.01; lg.yanchor = "bottom";
      L.margin = merge(L.margin || {}, { b: Math.max((L.margin && L.margin.b) || 0, 48) + 36 });
    }
    /* Long chart titles overflow the card: move a trailing "(...)" qualifier to a subtitle line. */
    var t = L.title, txt = t && (typeof t === "string" ? t : t.text);
    if (txt && txt.length > 55 && txt.indexOf("<br>") < 0 && txt.indexOf(" (") > 0) {
      var i = txt.indexOf(" (");
      var split = txt.slice(0, i) + '<br><span style="font-size:12px;font-family:' + tokens.fonts.mono + '">' + txt.slice(i + 1) + "</span>";
      if (typeof t === "string") L.title = merge(themeLayout.title, { text: split }); else t.text = split;
      L.margin = merge(L.margin || {}, { t: Math.max((L.margin && L.margin.t) || 0, 36) + 18 });
    }
    /* Titles always sit on top. A top horizontal legend shares that strip and collides with the
       title (worst with 20+ macroregion entries), so when a title is present it moves to a
       vertical list on the right, which Plotly auto-margins and scrolls if too tall. */
    t = L.title; txt = t && (typeof t === "string" ? t : t.text);
    if (txt) {
      if (typeof L.title === "string") L.title = merge(themeLayout.title, { text: L.title });
      L.title = merge(L.title, { y: 1, yref: "container", yanchor: "top", pad: { t: 14 } });
      var lines = (String(L.title.text).match(/<br>/g) || []).length + 1;
      L.margin = merge(L.margin || {}, { t: Math.max((L.margin && L.margin.t) || 0, 24 + 22 * lines) });
      lg = L.legend;
      if (lg && lg.orientation === "h" && !lg.yref && (typeof lg.y !== "number" || lg.y >= 1)) {
        L.legend = merge(lg, { orientation: "v", x: 1.02, xanchor: "left", y: 1, yanchor: "top" });
      }
    }
    return L;
  }

  var config = {
    responsive: true, displaylogo: false, scrollZoom: false,
    modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines",
      "hoverClosestCartesian", "hoverCompareCartesian", "zoomIn2d", "zoomOut2d"],
    toImageButtonOptions: { format: "png", scale: 2 }
  };

  /* ---------- tooltip (non-Plotly renderers) ---------- */
  var tipEl = null;
  function tipNode() {
    if (!tipEl) {
      tipEl = document.getElementById("cp-tip");
      if (!tipEl) { tipEl = document.createElement("div"); tipEl.id = "cp-tip"; tipEl.className = "cp-tip"; document.body.appendChild(tipEl); }
    }
    return tipEl;
  }
  var tooltip = {
    /* x, y are viewport (client) coordinates, e.g. event.clientX / clientY */
    show: function (html, x, y) {
      var t = tipNode();
      t.innerHTML = html;
      t.classList.add("on");
      t.setAttribute("aria-hidden", "false");
      var pad = 14, w = t.offsetWidth, h = t.offsetHeight;
      var vw = document.documentElement.clientWidth, vh = document.documentElement.clientHeight;
      var left = x + pad, top = y + pad;
      if (left + w > vw - 8) left = Math.max(8, x - pad - w);
      if (top + h > vh - 8) top = Math.max(8, y - pad - h);
      t.style.transform = "translate(" + Math.round(left) + "px," + Math.round(top) + "px)";
    },
    hide: function () {
      var t = tipNode();
      t.classList.remove("on");
      t.setAttribute("aria-hidden", "true");
    }
  };

  /* ---------- registry + error boundary ---------- */
  var renderers = {};
  function register(kind, fn) {
    if (typeof fn !== "function") throw new Error("CP.register(" + kind + "): renderer must be a function");
    if (renderers[kind]) console.warn("CP.register: overriding renderer for kind '" + kind + "'");
    renderers[kind] = fn;
  }

  function errorCard(el, title, message) {
    try { if (window.Plotly && el && el.classList && el.classList.contains("js-plotly-plot")) window.Plotly.purge(el); } catch (e) { /* ignore */ }
    el.classList.remove("pending");
    el.style.height = "auto";
    el.innerHTML = '<div class="cp-error" role="alert"><div class="t">' + esc(title) + '</div><div class="m">' +
      esc(message) + "</div></div>";
  }

  function runRenderer(el, block) {
    var kind = block.kind;
    var fn = renderers[kind];
    el.classList.remove("pending");
    if (!fn) {
      errorCard(el, "Chart unavailable · " + kind, "No renderer registered for kind '" + kind + "'.");
      console.warn("CP: no renderer registered for kind '" + kind + "' (block " + (block.id || "?") + ")");
      return;
    }
    var fail = function (err) {
      console.error("CP: renderer '" + kind + "' failed for block " + (block.id || "?"), err);
      errorCard(el, "Chart failed · " + kind, (err && err.message) ? err.message : String(err));
    };
    try {
      var r = fn(el, block.data, block);
      if (r && typeof r.then === "function") r.then(null, fail);
    } catch (err) { fail(err); }
  }

  /* ---------- lazy init ---------- */
  var io = null;
  var pendingCharts = [];
  function observeChart(el, block) {
    if (!io) { runRenderer(el, block); return; }
    el._cpBlock = block;
    io.observe(el);
  }
  /* Browsers cap live WebGL contexts (~16 in Chrome) and silently drop the oldest, blanking
     earlier scattergl charts. Charts holding a WebGL canvas are purged once they scroll far
     out of view and re-armed for lazy init, so only nearby GL charts stay alive. */
  var glIo = null;
  function usesWebGL(el) { return !!el.querySelector("canvas.gl-canvas, .gl-container canvas"); }
  function releaseChart(el, block) {
    try {
      if (window.Plotly) el.querySelectorAll(".js-plotly-plot").forEach(function (p) { window.Plotly.purge(p); });
      if (window.Plotly && el.classList.contains("js-plotly-plot")) window.Plotly.purge(el);
    } catch (e) { /* ignore */ }
    el.innerHTML = "";
    el.classList.add("pending");
    el._cpBlock = block;
    io.observe(el);
  }
  function setupObserver() {
    if (!("IntersectionObserver" in window)) return;
    io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (!en.isIntersecting) return;
        var el = en.target;
        io.unobserve(el);
        var block = el._cpBlock; el._cpBlock = null;
        runRenderer(el, block);
        // GL canvases appear after Plotly's async draw; check on the next frames.
        setTimeout(function () { if (usesWebGL(el)) { el._cpGlBlock = block; glIo.observe(el); } }, 500);
      });
    }, { rootMargin: "600px 0px 600px 0px" });
    glIo = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (en.isIntersecting) return;
        var el = en.target, block = el._cpGlBlock;
        glIo.unobserve(el); el._cpGlBlock = null;
        releaseChart(el, block);
      });
    }, { rootMargin: "2500px 0px 2500px 0px" });
  }

  /* ---------- block rendering ---------- */
  function cellHtml(v, colIdx) {
    if (v === null || v === undefined) return { cls: "null", html: "—" };
    if (typeof v === "number") return { cls: "", html: Number.isInteger(v) ? fmt.int(v) : esc(String(v)) };
    if (isPlainObject(v) && "html" in v) return { cls: v.cls || "", html: String(v.html) };
    return { cls: (colIdx > 0 && !/^[-+−]?[\d.,%\s]+$/.test(String(v))) ? "txt" : "", html: esc(v) };
  }

  function renderTable(block) {
    var wrap = document.createElement("div");
    wrap.className = "cp-table-wrap" + (block.class ? " " + block.class : "");
    var h = "";
    if (block.caption) h += '<div class="cp-caption">' + block.caption + "</div>";
    h += '<table class="cp-table"><thead><tr>';
    (block.columns || []).forEach(function (c) { h += "<th>" + esc(c) + "</th>"; });
    h += "</tr></thead><tbody>";
    (block.rows || []).forEach(function (row) {
      h += "<tr>";
      (row || []).forEach(function (v, i) { var c = cellHtml(v, i); h += "<td" + (c.cls ? ' class="' + c.cls + '"' : "") + ">" + c.html + "</td>"; });
      h += "</tr>";
    });
    h += "</tbody></table>";
    wrap.innerHTML = h;
    return wrap;
  }

  function renderChart(block) {
    var wrap = document.createElement("div");
    wrap.className = "cp-chart-wrap" + (block.class ? " " + block.class : "");
    if (block.title) { var h3 = document.createElement("h3"); h3.textContent = block.title; wrap.appendChild(h3); }
    var el = document.createElement("div");
    el.className = "cp-chart pending";
    if (block.id) el.id = block.id;
    el.setAttribute("data-kind", block.kind || "");
    // height: number = fixed px; null = renderer sizes itself (e.g. the DAG); absent = 420 default.
    el.style.height = block.height === null ? "auto" : (isNum(block.height) ? block.height : 420) + "px";
    wrap.appendChild(el);
    if (block.caption) { var c = document.createElement("div"); c.className = "cp-caption"; c.innerHTML = block.caption; wrap.appendChild(c); }
    observeChart(el, block);
    return wrap;
  }

  function renderBlock(block) {
    try {
      switch (block && block.type) {
        case "chart": return renderChart(block);
        case "table": return renderTable(block);
        case "html": {
          var d = document.createElement("div");
          d.className = "cp-html" + (block.class ? " " + block.class : "");
          d.innerHTML = block.html || "";
          return d;
        }
        case "row": {
          var r = document.createElement("div");
          r.className = "cp-row";
          (block.blocks || []).forEach(function (b) {
            var cell = document.createElement("div");
            cell.className = "cp-cell";
            if (b && isNum(b.flex)) cell.style.flexGrow = String(b.flex);
            cell.appendChild(renderBlock(b));
            r.appendChild(cell);
          });
          return r;
        }
        default: throw new Error("unknown block type '" + (block && block.type) + "'");
      }
    } catch (err) {
      console.error("CP: block failed", block, err);
      var e = document.createElement("div");
      errorCard(e, "Block failed · " + ((block && (block.kind || block.type)) || "?"), err.message || String(err));
      return e;
    }
  }

  function renderSection(sec) {
    var s = document.createElement("section");
    s.className = "cp-section";
    s.id = sec.id;
    s.setAttribute("data-group", sec.group || "");
    var head = document.createElement("div");
    head.className = "cp-section-head";
    head.innerHTML = (sec.eyebrow ? '<div class="eyebrow">' + esc(sec.eyebrow) + "</div>" : "") + "<h2>" + esc(sec.title || sec.id) + "</h2>";
    s.appendChild(head);
    var blocks = document.createElement("div");
    blocks.className = "cp-blocks";
    (sec.blocks || []).forEach(function (b) { blocks.appendChild(renderBlock(b)); });
    s.appendChild(blocks);
    if (sec.note_html) {
      var n = document.createElement("div");
      n.className = "cp-note";
      n.innerHTML = sec.note_html;
      s.appendChild(n);
    }
    return s;
  }

  /* ---------- nav ---------- */
  var GROUPS = ["Introduction", "Input", "Output", "Methodology", "Validation"];
  function slug(s) { return String(s).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, ""); }

  function buildPage(payload) {
    var host = document.getElementById("cp-sections");
    var navList = document.getElementById("cp-nav-list");
    var sections = (payload && payload.sections) || [];
    var byGroup = {};
    var order = GROUPS.slice();
    sections.forEach(function (s) {
      var g = s.group || "Other";
      if (!byGroup[g]) { byGroup[g] = []; if (order.indexOf(g) < 0) order.push(g); }
      byGroup[g].push(s);
    });
    var navIndex = []; // [{sectionEl, groupLi, link}]
    order.forEach(function (g) {
      var list = byGroup[g];
      if (!list || !list.length) return;
      var gid = "group-" + slug(g);
      var gh = document.createElement("div");
      gh.className = "cp-group-head";
      gh.id = gid;
      gh.innerHTML = "<h2>" + esc(g) + '</h2><span class="n">' + list.length + (list.length === 1 ? " section" : " sections") + "</span>";
      host.appendChild(gh);

      var li = document.createElement("li");
      li.className = "cp-nav-group";
      li.innerHTML = '<a href="#' + gid + '"><span>' + esc(g) + '</span><span class="n">' + list.length + "</span></a>";
      var sub = document.createElement("ul");
      sub.className = "cp-nav-sub";
      li.appendChild(sub);
      navList.appendChild(li);

      list.forEach(function (sec) {
        var el;
        try { el = renderSection(sec); }
        catch (err) {
          console.error("CP: section failed", sec && sec.id, err);
          el = document.createElement("section"); el.className = "cp-section"; el.id = sec.id || "";
          var e = document.createElement("div"); el.appendChild(e);
          errorCard(e, "Section failed · " + (sec.id || "?"), err.message || String(err));
        }
        host.appendChild(el);
        var a = document.createElement("a");
        a.href = "#" + sec.id;
        a.textContent = sec.title || sec.id;
        var sli = document.createElement("li");
        sli.appendChild(a);
        sub.appendChild(sli);
        navIndex.push({ el: el, li: li, a: a, head: gh });
      });
    });
    if (!sections.length) {
      host.innerHTML = '<div class="cp-error"><div class="t">Empty report</div><div class="m">The payload contains no sections.</div></div>';
    }
    setupScrollSpy(navIndex);
  }

  function setupScrollSpy(navIndex) {
    if (!navIndex.length) return;
    var current = null, ticking = false;
    function update() {
      ticking = false;
      var line = Math.min(160, window.innerHeight * 0.3);
      var hit = navIndex[0];
      for (var i = 0; i < navIndex.length; i++) {
        if (navIndex[i].el.getBoundingClientRect().top <= line) hit = navIndex[i]; else break;
      }
      // at the very bottom of the page, the last section is the active one
      if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2) hit = navIndex[navIndex.length - 1];
      if (hit === current) return;
      if (current) { current.a.classList.remove("active"); current.a.removeAttribute("aria-current"); current.li.classList.remove("active"); }
      hit.li.classList.add("active");
      hit.a.classList.add("active");
      hit.a.setAttribute("aria-current", "location");
      current = hit;
      // keep the active entry visible inside the nav without moving the page
      var nav = document.getElementById("cp-nav");
      if (nav && nav.scrollHeight > nav.clientHeight) {
        var r = hit.a.getBoundingClientRect(), nr = nav.getBoundingClientRect();
        if (r.top < nr.top + 40 || r.bottom > nr.bottom - 40) nav.scrollTop += (r.top - nr.top) - nr.height / 2;
      }
      var list = document.getElementById("cp-nav-list");
      if (list && list.scrollWidth > list.clientWidth) {
        var gr = hit.li.getBoundingClientRect(), lr = list.getBoundingClientRect();
        if (gr.left < lr.left || gr.right > lr.right) list.scrollLeft += gr.left - lr.left - 16;
      }
    }
    // setTimeout rather than rAF: rAF is paused in background/headless contexts
    function schedule() { if (!ticking) { ticking = true; setTimeout(update, 50); } }
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule);
    update();
  }

  function readPayload() {
    var tag = document.getElementById("payload");
    if (!tag) return { sections: [] };
    return JSON.parse(tag.textContent || "{}");
  }

  var payload = null;
  function boot() {
    setupObserver();
    try { payload = readPayload(); CP.payload = payload; }
    catch (err) {
      console.error("CP: payload parse failed", err);
      var host = document.getElementById("cp-sections");
      if (host) { var e = document.createElement("div"); host.appendChild(e); errorCard(e, "Payload unreadable", err.message || String(err)); }
      return;
    }
    if (!window.Plotly) console.warn("CP: Plotly failed to load; chart renderers that use it will show error cards.");
    buildPage(payload);
    document.addEventListener("keydown", function (ev) { if (ev.key === "Escape") tooltip.hide(); });
  }

  var CP = {
    tokens: tokens,
    layout: layout,
    template: template,
    config: config,
    register: register,
    renderers: renderers,
    fmt: fmt,
    tooltip: tooltip,
    merge: merge,
    esc: esc,
    renderBlock: renderBlock,
    errorCard: errorCard,
    payload: null
  };
  window.CP = CP;

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else setTimeout(boot, 0);
})();
