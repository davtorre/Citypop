/* RPM-006-D: conditioning DAG renderer (kind "dag.graph").
 * Hand-written SVG + pointer events, no library. Data comes from
 * payload_dag.build_dag_data (plot_conditioning_dag.dynamo_spec). */
(function () {
  "use strict";
  var SVGNS = "http://www.w3.org/2000/svg";
  var NUDGE = 10, DRAG_THRESHOLD = 3, MARGIN = 30, GAP_X = 56, GAP_Y = 18;
  var LABEL_PX = 13, LABEL_LH = 15, SUB_PX = 10.5, SUB_LH = 13, PAD_X = 10, PAD_Y = 7;
  var uidCounter = 0;

  var FALLBACK_TOKENS = {
    paper: "#f6f7f9", card: "#ffffff", ink: "#15171d", ink2: "#4a4f5c", ink3: "#868b97",
    rule: "#dde0e6", accent: "#1d4fa3", accentSoft: "#e8eef9", neutral: "#9a9ea8"
  };
  var EDGE_COLOR = "#4a4f5c", ANC_COLOR = "#7d9bd2";

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function flat(s) { return String(s).replace(/\s*\n\s*/g, " "); }
  function mk(tag, attrs, parent) {
    var n = document.createElementNS(SVGNS, tag);
    if (attrs) for (var k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function h(tag, cls, parent, html) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    if (parent) parent.appendChild(n);
    return n;
  }
  function storageGet(key) {
    try { var v = window.localStorage.getItem(key); return v ? JSON.parse(v) : null; } catch (e) { return null; }
  }
  function storageSet(key, val) {
    try { if (val == null) window.localStorage.removeItem(key); else window.localStorage.setItem(key, JSON.stringify(val)); } catch (e) { /* storage unavailable */ }
  }
  function tooltip() {
    if (window.CP && CP.tooltip && CP.tooltip.show) return CP.tooltip;
    // Minimal fallback so the renderer still works without core.js's tooltip.
    var tip = document.getElementById("dag-fallback-tip");
    if (!tip) { tip = h("div", "dag-fallback-tip", document.body); tip.id = "dag-fallback-tip"; }
    return {
      show: function (html, x, y) { tip.innerHTML = html; tip.style.left = (x + 14) + "px"; tip.style.top = (y + 14) + "px"; tip.style.display = "block"; },
      hide: function () { tip.style.display = "none"; }
    };
  }

  function render(el, data, block) {
    var T = Object.assign({}, FALLBACK_TOKENS, (window.CP && CP.tokens) || {});
    var uid = "dag" + (++uidCounter);
    var storeKey = "citypop:dag:" + ((block && block.id) || data.version) + ":v2";

    var nodes = data.nodes, edges = data.edges;
    var byId = {}, parents = {}, children = {}, inEdges = {};
    nodes.forEach(function (n) { byId[n.id] = n; parents[n.id] = []; children[n.id] = []; inEdges[n.id] = []; });
    edges.forEach(function (e, i) {
      e._i = i;
      parents[e.target].push(e.source);
      children[e.source].push(e.target);
      inEdges[e.target].push(e);
    });
    /* A "hub" feeds a large share of the graph (area -> 10 of 15 attributes). Drawing all of
       its edges buries everything else, so they are hidden unless toggled on or highlighted,
       and each child carries a small dot instead. */
    var nonRoot = nodes.filter(function (n) { return parents[n.id].length; }).length;
    var hub = {}, hubIds = [];
    nodes.forEach(function (n) { if (children[n.id].length >= Math.max(4, 0.4 * nonRoot)) { hub[n.id] = true; hubIds.push(n.id); } });
    edges.forEach(function (e) { e.hub = !!hub[e.source]; });
    function hubParents(id) { return parents[id].filter(function (p) { return hub[p]; }); }

    function ancestors(id) {
      var seen = {}, stack = parents[id].slice();
      while (stack.length) {
        var p = stack.pop();
        if (seen[p]) continue;
        seen[p] = true;
        stack.push.apply(stack, parents[p]);
      }
      return seen;
    }

    var initial = {};   // filled by layered() once node sizes are measured
    var pos = {};
    var saved = storageGet(storeKey) || {};
    var userMoved = false;
    var size = {};
    var state = { mode: "parents", pinned: null, hover: null, focus: null, drag: null, showHub: false };

    /* Left-to-right layered layout: column = longest path from a root; order within a column
       by barycentre sweeps over non-hub edges (hub edges would pull everything to one spot). */
    function layered() {
      var rank = {};
      function rk(id) {
        if (rank[id] != null) return rank[id];
        var r = 0; parents[id].forEach(function (p) { r = Math.max(r, rk(p) + 1); });
        return (rank[id] = r);
      }
      nodes.forEach(function (n) { rk(n.id); });
      var R = 0; nodes.forEach(function (n) { R = Math.max(R, rank[n.id]); });
      var cols = []; for (var r = 0; r <= R; r++) cols.push([]);
      nodes.slice().sort(function (a, b) { return a.y - b.y; }).forEach(function (n) { cols[rank[n.id]].push(n.id); });
      var y = {};
      function stack() {
        cols.forEach(function (c) {
          var tot = c.reduce(function (t, id) { return t + size[id].h; }, 0) + GAP_Y * (c.length - 1), cur = -tot / 2;
          c.forEach(function (id) { y[id] = cur + size[id].h / 2; cur += size[id].h + GAP_Y; });
        });
      }
      function bary(id, nbrs) {
        var ys = nbrs.filter(function (m) { return !hub[m]; }).map(function (m) { return y[m]; });
        return ys.length ? ys.reduce(function (a, b) { return a + b; }, 0) / ys.length : y[id];
      }
      var hubLast = function (a, b) { return (hub[a] ? 1 : 0) - (hub[b] ? 1 : 0); };
      cols.forEach(function (c) { c.sort(hubLast); });
      stack();
      for (var it = 0; it < 8; it++) {
        var down = it % 2 === 0;
        for (var k = 1; k <= R; k++) {
          var c = cols[down ? k : R - k], b = {};
          c.forEach(function (id) { b[id] = bary(id, down ? parents[id] : children[id]); });
          c.sort(function (p, q) { return hubLast(p, q) || b[p] - b[q]; });
          stack();
        }
      }
      // Vertical placement: pull each node toward the mean height of its non-hub neighbours
      // (keeps long edges short and level), keeping column order and a minimum gap.
      for (var pass = 0; pass < 30; pass++) {
        cols.forEach(function (c) {
          var want = c.map(function (id) {
            var nb = parents[id].concat(children[id]).filter(function (m) { return !hub[m] && !hub[id]; });
            var t = nb.length ? nb.reduce(function (a, m) { return a + y[m]; }, 0) / nb.length : y[id];
            return 0.5 * y[id] + 0.5 * t;
          });
          var ys = want.slice();
          for (var i = 1; i < c.length; i++) {
            var lo = ys[i - 1] + (size[c[i - 1]].h + size[c[i]].h) / 2 + GAP_Y;
            if (ys[i] < lo) ys[i] = lo;
          }
          var shift = 0;
          for (i = 0; i < c.length; i++) shift += want[i] - ys[i];
          shift /= c.length;
          c.forEach(function (id, j) { y[id] = ys[j] + shift; });
        });
      }
      var x = 0;
      cols.forEach(function (c) {
        var w = c.reduce(function (m, id) { return Math.max(m, size[id].w); }, 0);
        c.forEach(function (id) { initial[id] = { x: x + w / 2, y: y[id] }; });
        x += w + GAP_X;
      });
    }

    /* ---------- DOM ---------- */
    el.innerHTML = "";
    var root = h("div", "dag", el);
    var bar = h("div", "dag-toolbar", root);
    var seg = h("div", "seg dag-seg", bar);
    seg.setAttribute("role", "group");
    seg.setAttribute("aria-label", "Highlight mode");
    var segBtns = [["parents", "parents"], ["ancestors", "all ancestors"]].map(function (m) {
      var b = h("button", "", seg, esc(m[1]));
      b.type = "button";
      b.dataset.mode = m[0];
      b.setAttribute("aria-pressed", m[0] === state.mode ? "true" : "false");
      b.addEventListener("click", function () { setMode(m[0]); });
      return b;
    });
    var hubBtn = null;
    if (hubIds.length) {
      hubBtn = h("button", "dag-btn", bar, "");
      hubBtn.type = "button";
      var hubName = hubIds.map(function (p) { return flat(byId[p].label); }).join(", ");
      var syncHub = function () {
        hubBtn.textContent = (state.showHub ? "Hide " : "Show ") + hubName + " edges";
        hubBtn.setAttribute("aria-pressed", state.showHub ? "true" : "false");
      };
      syncHub();
      hubBtn.addEventListener("click", function () { state.showHub = !state.showHub; syncHub(); update(); });
    }
    var resetBtn = h("button", "dag-btn", bar, "Reset layout");
    resetBtn.type = "button";
    h("span", "dag-hint", bar,
      "Drag nodes · hover or focus to see pa(K<sub>i</sub>) · click / Enter pins · Esc or background unpins · arrow keys nudge");

    var main = h("div", "dag-main", root);
    var canvas = h("div", "dag-canvas", main);
    var info = h("aside", "dag-info", main);
    info.setAttribute("aria-live", "polite");

    var svg = mk("svg", {
      "class": "dag-svg", role: "group",
      "aria-label": "Conditioning DAG " + data.version + ": " + nodes.length + " nodes, " + edges.length + " edges"
    }, canvas);
    var defs = mk("defs", null, svg);
    var markerIds = {};
    [["base", EDGE_COLOR], ["hl", T.accent], ["anc", ANC_COLOR]].forEach(function (m) {
      var id = uid + "-arrow-" + m[0];
      markerIds[m[0]] = id;
      var mkr = mk("marker", {
        id: id, viewBox: "0 0 10 10", refX: "10", refY: "5", markerUnits: "userSpaceOnUse",
        markerWidth: "11", markerHeight: "11", orient: "auto"
      }, defs);
      mk("path", { d: "M0,0.6 L10,5 L0,9.4 Z", fill: m[1] }, mkr);
    });
    var bg = mk("rect", { "class": "dag-bg", x: 0, y: 0, width: 10, height: 10 }, svg);
    var gEdges = mk("g", { "class": "dag-edges" }, svg);
    var gNodes = mk("g", { "class": "dag-nodes" }, svg);

    var edgeEls = edges.map(function (e) {
      var g = mk("g", { "class": "dag-edge" }, gEdges);
      var vis = mk("path", { "class": "dag-edge-line", "marker-end": "url(#" + markerIds.base + ")" }, g);
      var hit = mk("path", { "class": "dag-edge-hit" }, g);
      hit.addEventListener("pointerenter", function (ev) { if (!state.drag) { g.classList.add("hover"); showEdgeTip(e, ev); } });
      hit.addEventListener("pointermove", function (ev) { if (!state.drag) showEdgeTip(e, ev); });
      hit.addEventListener("pointerleave", function () { g.classList.remove("hover"); tooltip().hide(); });
      return { g: g, vis: vis, hit: hit, e: e };
    });
    function showEdgeTip(e, ev) {
      tooltip().show(esc(flat(byId[e.source].label)) + " → " + esc(flat(byId[e.target].label)), ev.clientX, ev.clientY);
    }

    var nodeEls = {};
    nodes.forEach(function (n) {
      var g = mk("g", { "class": "dag-node", tabindex: "0", role: "button", "data-id": n.id }, gNodes);
      var pl = parents[n.id].map(function (p) { return flat(byId[p].label); });
      g.setAttribute("aria-label", flat(n.label) + ", " + n.class_name + ". Parents: " +
        (pl.length ? pl.join(", ") : "none (Stage 1 root)") +
        ". Press Enter to pin the highlight; arrow keys move the node.");
      var back = mk("rect", { rx: 6, ry: 6, fill: T.card, "class": "dag-node-back" }, g);
      var rect = mk("rect", { rx: 6, ry: 6, fill: n.fill, stroke: n.border, "class": "dag-node-box" }, g);
      var t1 = mk("text", { "class": "dag-node-label", "text-anchor": "middle", fill: T.ink }, g);
      var t2 = mk("text", { "class": "dag-node-sub", "text-anchor": "middle", fill: T.ink2 }, g);
      var lad = n.ladder != null ? n.ladder : n.sub;
      var ll = String(n.label).split("\n"), sl = lad ? String(lad).split("\n") : [];
      ll.forEach(function (s) { var ts = mk("tspan", { x: 0 }, t1); ts.textContent = s; });
      sl.forEach(function (s) { var ts = mk("tspan", { x: 0 }, t2); ts.textContent = s; });
      var dot = null;
      if (hubParents(n.id).length) {
        dot = mk("circle", { "class": "dag-hubdot", r: 4.5, fill: byId[hubParents(n.id)[0]].border }, g);
        mk("title", null, dot).textContent = "conditioned on " + hubParents(n.id).map(function (p) { return flat(byId[p].label); }).join(", ");
      }
      nodeEls[n.id] = { g: g, rect: rect, back: back, label: t1, sub: t2, nl: ll.length, ns: sl.length, dot: dot };
      bindNode(n.id, g);
    });

    /* Legend + footnote. */
    var legend = h("div", "dag-legend", root);
    data.classes.forEach(function (c) {
      var item = h("span", "dag-legend-item", legend);
      var sw = h("i", "dag-swatch", item);
      sw.style.background = c.fill; sw.style.borderColor = c.border;
      h("span", "", item, esc(c.name));
    });
    if (hubIds.length) {
      var hn = hubIds.map(function (p) { return flat(byId[p].label); }).join(", ");
      var item = h("span", "dag-legend-item", legend);
      var d = h("i", "dag-hubdot-key", item); d.style.background = byId[hubIds[0]].border;
      h("span", "", item, "conditioned on " + esc(hn) + " (edges hidden unless highlighted or switched on)");
    }
    if (data.footnote) {
      h("p", "dag-footnote", root, String(data.footnote).split("\n").map(esc).join("<br>"));
    }

    /* ---------- Geometry ---------- */
    function measure() {
      nodes.forEach(function (n) {
        var ne = nodeEls[n.id];
        var textH = ne.nl * LABEL_LH + (ne.ns ? 3 + ne.ns * SUB_LH : 0);
        var hh = Math.max(n.h, textH + 2 * PAD_Y);
        var top = -textH / 2;
        var kids = ne.label.childNodes;
        for (var i = 0; i < kids.length; i++) kids[i].setAttribute("y", top + LABEL_LH * (i + 1) - 3.5);
        var subTop = top + ne.nl * LABEL_LH + 3;
        kids = ne.sub.childNodes;
        for (i = 0; i < kids.length; i++) kids[i].setAttribute("y", subTop + SUB_LH * (i + 1) - 3);
        var tw = 0;
        try { tw = Math.max(ne.label.getBBox().width, ne.sub.getBBox().width); } catch (e) { tw = 0; }
        var ww = Math.max(110, tw + 2 * PAD_X);   // text-fitted, so the graph stays compact and legible
        size[n.id] = { w: ww, h: hh };
        ne.rect.setAttribute("x", -ww / 2); ne.rect.setAttribute("y", -hh / 2);
        ne.rect.setAttribute("width", ww); ne.rect.setAttribute("height", hh);
        ["x", "y", "width", "height"].forEach(function (a) { ne.back.setAttribute(a, ne.rect.getAttribute(a)); });
        if (ne.dot) { ne.dot.setAttribute("cx", -ww / 2 + 1); ne.dot.setAttribute("cy", -hh / 2 + 1); }   // on the corner, clear of the label
      });
      layered();
      nodes.forEach(function (n) {
        var sv = saved[n.id];
        if (sv && isFinite(sv.x) && isFinite(sv.y)) pos[n.id] = { x: +sv.x, y: +sv.y };
        else if (!userMoved || !pos[n.id]) pos[n.id] = { x: initial[n.id].x, y: initial[n.id].y };
      });
      // viewBox from the *initial* layout, so dragging never rescales the chart.
      var x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      nodes.forEach(function (n) {
        var s = size[n.id], p = initial[n.id];
        x0 = Math.min(x0, p.x - s.w / 2); x1 = Math.max(x1, p.x + s.w / 2);
        y0 = Math.min(y0, p.y - s.h / 2); y1 = Math.max(y1, p.y + s.h / 2);
      });
      vb = { x: x0 - MARGIN, y: y0 - MARGIN, w: x1 - x0 + 2 * MARGIN, h: y1 - y0 + 2 * MARGIN };
      svg.setAttribute("viewBox", [vb.x, vb.y, vb.w, vb.h].map(function (v) { return v.toFixed(1); }).join(" "));
      bg.setAttribute("x", vb.x); bg.setAttribute("y", vb.y);
      bg.setAttribute("width", vb.w); bg.setAttribute("height", vb.h);
      nodes.forEach(function (n) { clampPos(n.id); });
      placeAll();
    }
    var vb = { x: 0, y: 0, w: data.canvas.w, h: data.canvas.h };

    function clampPos(id) {
      var p = pos[id], s = size[id] || { w: 0, h: 0 };
      p.x = Math.min(Math.max(p.x, vb.x + s.w / 2), vb.x + vb.w - s.w / 2);
      p.y = Math.min(Math.max(p.y, vb.y + s.h / 2), vb.y + vb.h - s.h / 2);
    }
    /* Edges leave/enter a box side (right->left between columns, bottom->top when stacked)
       at ports spread along that side, ordered by the far end's position so arrowheads don't
       pile up; cubic curve with tangents normal to each side. */
    var DIR = { r: [1, 0], l: [-1, 0], b: [0, 1], t: [0, -1] };
    function sides(e) {
      var a = pos[e.source], b = pos[e.target], sa = size[e.source], sb = size[e.target];
      var dx = b.x - a.x, dy = b.y - a.y;
      if (Math.abs(dx) >= (sa.w + sb.w) / 2 + 16) return dx > 0 ? ["r", "l"] : ["l", "r"];
      return dy > 0 ? ["b", "t"] : ["t", "b"];
    }
    function anchor(id, side, port) {
      var p = pos[id], s = size[id], f = (port[0] + 1) / (port[1] + 1);
      var inset = side === "l" || side === "r" ? s.h * 0.16 : s.w * 0.12;   // keep off rounded corners
      if (side === "l" || side === "r") return { x: p.x + (side === "r" ? 1 : -1) * s.w / 2, y: p.y - s.h / 2 + inset + (s.h - 2 * inset) * f };
      return { x: p.x - s.w / 2 + inset + (s.w - 2 * inset) * f, y: p.y + (side === "b" ? 1 : -1) * s.h / 2 };
    }
    function edgeVisible(ee) { return !ee.e.hub || state.showHub || !!ee.hubOn; }
    function routeAll() {
      var groups = {};
      edgeEls.forEach(function (ee) {
        var e = ee.e;
        ee.sd = sides(e);
        if (!edgeVisible(ee)) return;
        [[e.source, ee.sd[0], e.target, 0], [e.target, ee.sd[1], e.source, 1]].forEach(function (t) {
          var key = t[0] + "|" + t[1];
          (groups[key] = groups[key] || []).push({ ee: ee, other: t[2], end: t[3] });
        });
      });
      Object.keys(groups).forEach(function (key) {
        var g = groups[key], side = key.split("|")[1], horiz = side === "l" || side === "r";
        g.sort(function (p, q) { return horiz ? pos[p.other].y - pos[q.other].y : pos[p.other].x - pos[q.other].x; });
        g.forEach(function (it, k) { it.ee["port" + it.end] = [k, g.length]; });
      });
      edgeEls.forEach(drawEdge);
    }
    function drawEdge(ee) {
      var vis = edgeVisible(ee);
      ee.g.style.display = vis ? "" : "none";
      if (!vis) return;
      var e = ee.e, sd = ee.sd;
      var A = anchor(e.source, sd[0], ee.port0 || [0, 1]), B = anchor(e.target, sd[1], ee.port1 || [0, 1]);
      var horiz = sd[0] === "l" || sd[0] === "r";
      var k = Math.max(28, (horiz ? Math.abs(B.x - A.x) : Math.abs(B.y - A.y)) * 0.5);
      var c1 = { x: A.x + DIR[sd[0]][0] * k, y: A.y + DIR[sd[0]][1] * k };
      var c2 = { x: B.x + DIR[sd[1]][0] * k, y: B.y + DIR[sd[1]][1] * k };
      var d = "M" + A.x.toFixed(1) + "," + A.y.toFixed(1) + " C" + c1.x.toFixed(1) + "," + c1.y.toFixed(1) + " " +
        c2.x.toFixed(1) + "," + c2.y.toFixed(1) + " " + B.x.toFixed(1) + "," + B.y.toFixed(1);
      ee.vis.setAttribute("d", d); ee.hit.setAttribute("d", d);
    }
    function placeNode(id) { nodeEls[id].g.setAttribute("transform", "translate(" + pos[id].x.toFixed(1) + "," + pos[id].y.toFixed(1) + ")"); }
    function placeAll() { nodes.forEach(function (n) { placeNode(n.id); }); routeAll(); }
    function moveNode(id) { userMoved = true; clampPos(id); placeNode(id); routeAll(); }
    function persist() {
      var moved = false, out = {};
      nodes.forEach(function (n) {
        out[n.id] = { x: +pos[n.id].x.toFixed(1), y: +pos[n.id].y.toFixed(1) };
        if (Math.abs(pos[n.id].x - initial[n.id].x) > 0.5 || Math.abs(pos[n.id].y - initial[n.id].y) > 0.5) moved = true;
      });
      storageSet(storeKey, moved ? out : null);
    }

    /* ---------- Highlight ---------- */
    function activeId() { return state.pinned || state.hover || state.focus; }
    function update() {
      var id = activeId();
      svg.classList.toggle("is-hl", !!id);
      root.classList.toggle("is-pinned", !!state.pinned);
      var par = {}, anc = {};
      if (id) {
        parents[id].forEach(function (p) { par[p] = true; });
        if (state.mode === "ancestors") { anc = ancestors(id); for (var k in par) delete anc[k]; }
      }
      nodes.forEach(function (n) {
        var cl = nodeEls[n.id].g.classList;
        cl.toggle("hl-self", n.id === id);
        cl.toggle("hl-parent", !!par[n.id]);
        cl.toggle("hl-anc", !!anc[n.id]);
        cl.toggle("pinned", n.id === state.pinned);
        nodeEls[n.id].g.setAttribute("aria-pressed", n.id === state.pinned ? "true" : "false");
      });
      edgeEls.forEach(function (ee) {
        var e = ee.e, direct = id && e.target === id;
        ee.hubOn = e.hub && id && (direct || (state.mode === "ancestors" && (par[e.target] || anc[e.target])));
        var inAnc = id && !direct && state.mode === "ancestors" &&
          (par[e.target] || anc[e.target]) && (par[e.source] || anc[e.source]);
        ee.g.classList.toggle("hl-in", !!direct);
        ee.g.classList.toggle("hl-anc", !!inAnc);
        ee.vis.setAttribute("marker-end", "url(#" + markerIds[direct ? "hl" : inAnc ? "anc" : "base"] + ")");
      });
      routeAll();
      renderInfo(id, par, anc);
    }
    function tags(ids, cls) {
      if (!ids.length) return '<span class="dag-none">∅ — Stage 1 root</span>';
      return ids.map(function (p) {
        return '<span class="tag ' + (cls || "") + '">' + esc(flat(byId[p].label)) + "</span>";
      }).join(" ");
    }
    function renderInfo(id, par, anc) {
      if (!id) {
        info.innerHTML = '<div class="eyebrow">Node details</div>' +
          '<p class="dag-info-empty">Hover, focus or click a node to see its parent set pa(K<sub>i</sub>), ' +
          "ladder and children. Click pins it, so you can drag any node while the highlight stays.</p>";
        return;
      }
      var n = byId[id];
      var html = '<div class="eyebrow">' + (state.pinned === id ? "Pinned node" : "Node") + "</div>" +
        '<h3 class="dag-info-title">' + esc(flat(n.label)) + "</h3>" +
        '<div class="dag-info-class"><i class="dag-swatch" style="background:' + n.fill + ";border-color:" + n.border +
        '"></i>' + esc(n.class_name) + "</div>" +
        '<div class="dag-info-k">pa =</div><div class="dag-info-tags">{ ' + tags(parents[id], "dag-tag-parent") + " }</div>";
      var ancIds = Object.keys(anc);
      if (state.mode === "ancestors") {
        html += '<div class="dag-info-k">further ancestors</div><div class="dag-info-tags">' +
          (ancIds.length ? tags(ancIds, "dag-tag-anc") : '<span class="dag-none">none</span>') + "</div>";
      }
      if (n.sub) {
        html += '<div class="dag-info-k">ladder / tier</div><div class="dag-info-sub">' +
          String(n.sub).split("\n").map(esc).join("<br>") + "</div>";
      }
      html += '<div class="dag-info-k">children</div><div class="dag-info-tags">' +
        (children[id].length ? tags(children[id], "dag-tag-child") : '<span class="dag-none">none (leaf)</span>') + "</div>";
      info.innerHTML = html;
    }
    function setMode(m) {
      state.mode = m;
      segBtns.forEach(function (b) { b.setAttribute("aria-pressed", b.dataset.mode === m ? "true" : "false"); });
      update();
    }
    function togglePin(id) { state.pinned = state.pinned === id ? null : id; update(); }
    function unpin() { if (state.pinned) { state.pinned = null; update(); } }

    /* ---------- Pointer / keyboard ---------- */
    function svgPoint(ev) {
      var ctm = svg.getScreenCTM();
      var pt = svg.createSVGPoint();
      pt.x = ev.clientX; pt.y = ev.clientY;
      return ctm ? pt.matrixTransform(ctm.inverse()) : pt;
    }
    function bindNode(id, g) {
      g.addEventListener("pointerdown", function (ev) {
        if (ev.button !== 0 && ev.pointerType === "mouse") return;
        var p = svgPoint(ev);
        state.drag = { id: id, pid: ev.pointerId, dx: p.x - pos[id].x, dy: p.y - pos[id].y,
          sx: ev.clientX, sy: ev.clientY, moved: false };
        try { g.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic events */ }
        tooltip().hide();
        ev.preventDefault();
      });
      g.addEventListener("pointermove", function (ev) {
        var d = state.drag;
        if (!d || d.id !== id || d.pid !== ev.pointerId) return;
        if (!d.moved && Math.hypot(ev.clientX - d.sx, ev.clientY - d.sy) < DRAG_THRESHOLD) return;
        if (!d.moved) { d.moved = true; root.classList.add("is-dragging"); g.classList.add("dragging"); }
        var p = svgPoint(ev);
        pos[id].x = p.x - d.dx; pos[id].y = p.y - d.dy;
        moveNode(id);
      });
      function end(ev, cancelled) {
        var d = state.drag;
        if (!d || d.id !== id || d.pid !== ev.pointerId) return;
        state.drag = null;
        root.classList.remove("is-dragging"); g.classList.remove("dragging");
        try { g.releasePointerCapture(ev.pointerId); } catch (e) { /* ignore */ }
        if (d.moved) persist();
        else if (!cancelled) { g.focus({ preventScroll: true }); togglePin(id); }
        var over = document.elementFromPoint(ev.clientX, ev.clientY);
        if (!over || !g.contains(over)) { if (state.hover === id) { state.hover = null; update(); } }
      }
      g.addEventListener("pointerup", function (ev) { end(ev, false); });
      g.addEventListener("pointercancel", function (ev) { end(ev, true); });
      g.addEventListener("pointerenter", function () { if (!state.drag) { state.hover = id; update(); } });
      g.addEventListener("pointerleave", function () {
        if (state.drag && state.drag.id === id) return;
        if (state.hover === id) { state.hover = null; update(); }
      });
      g.addEventListener("focus", function () {
        var kb = true;
        try { kb = g.matches(":focus-visible"); } catch (e) { kb = true; }
        if (kb) { state.focus = id; update(); }
      });
      g.addEventListener("blur", function () { if (state.focus === id) { state.focus = null; update(); } });
      g.addEventListener("keydown", function (ev) {
        var k = ev.key, step = NUDGE;
        if (k === "Enter" || k === " ") { ev.preventDefault(); state.focus = id; togglePin(id); return; }
        var mv = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[k];
        if (mv) { ev.preventDefault(); pos[id].x += mv[0]; pos[id].y += mv[1]; moveNode(id); persist(); }
      });
    }
    bg.addEventListener("click", function () { unpin(); });
    root.addEventListener("keydown", function (ev) { if (ev.key === "Escape") unpin(); });
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && state.pinned && !root.contains(document.activeElement)) unpin();
    });
    resetBtn.addEventListener("click", function () {
      nodes.forEach(function (n) { pos[n.id] = { x: initial[n.id].x, y: initial[n.id].y }; });
      storageSet(storeKey, null);
      saved = {}; userMoved = false;
      nodes.forEach(function (n) { clampPos(n.id); });
      placeAll();
    });

    measure();
    update();
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(measure).catch(function () {});

    // Test hook (harmless in production): exposes state for scripted checks.
    el.__dag = { pos: pos, size: size, state: state, svg: svg, edgeEls: edgeEls, nodeEls: nodeEls,
      pin: function (id) { state.pinned = id; update(); }, setMode: setMode };
  }

  function register() { window.CP.register("dag.graph", render); }
  if (window.CP && typeof window.CP.register === "function") register();
  else document.addEventListener("DOMContentLoaded", function () {
    if (window.CP && typeof window.CP.register === "function") register();
  });
})();
