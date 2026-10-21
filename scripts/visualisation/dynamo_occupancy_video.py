"""
PMD-025 Stage 2 -- render the 24-hour kommun occupancy video of the DYNAMO synthetic
population of Sweden from Stage 1's tables (dynamo_hourly_occupancy.py) and the DeSO 2018
polygons dissolved to kommun. Never reads the population.

Swedish counterpart of the render half of Siesta's municipality_ratio_video.py (same visual
language, no code imported). Differences: landscape 1920x1080 layout with the map on the left
at full height, a Stockholm-Uppsala inset map (bounding box of the kommuner in laen 01 and 03),
and the clock / colourbar / legend / event log / box-plot inset in a right-hand column.

Timing (PMD-026). Stage 1 samples hour k at k:30, so the transition hour_from=h -> hour_to=h+1
is a move at the (h+1):00 boundary. (a) Colours: at clock time T the map shows the linear
interpolation between the two k:30 samples that bracket T (T in [h:00, h:30) -> (h-1):30..h:30;
T in [h:30, (h+1):00) -> h:30..(h+1):30), cyclically over the day; the box plot uses the same
weights. (b) Lines: each transition's rise/fall envelope (8 + 92 frames) peaks exactly on the
frame of its boundary (h+1):00, i.e. it is spawned 8 frames (4 min) before the boundary and has
faded out 92 frames (46 min) after it, on the same frame where the event log switches to the
hour-(h+1) event. Consecutive boundaries are 120 frames apart and the lifespan is 100, so a
transition is live only on [boundary-8, boundary+92) and the next one starts at boundary+112:
at most one transition is live on any frame. The video loops, so frame indices are taken modulo
TOTAL_FRAMES: the transition peaking on frame 0 (START_HOUR:00, i.e. 04->05) WRAPS -- its first
8 rise frames are the last 8 frames of the video (04:56-04:59), keeping the loop seamless.
Every frame is therefore a pure function of its index, so each worker builds the figure once
and then, per frame, only updates the artists. Frames are rendered in parallel with
multiprocessing and encoded with ffmpeg (libx264, yuv420p, 60 fps).

Usage:
  .venv/bin/python scripts/visualisation/dynamo_occupancy_video.py [--workers N]
      [--smoke-frames N | --single-frame F] [--stills] [--no-encode] [paths...]
"""
import argparse
import json
import os
import subprocess
import textwrap
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.collections import LineCollection, PatchCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from shapely.geometry import box  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RELEASE = REPO / 'data/dynamo-full-2020-v0.2.1-joint'
DEFAULT_VIDEO_DIR = RELEASE / 'output/video'
DEFAULT_POLYGONS = REPO / 'data/dynamo-ab-2020-v0.1.0/deso_shapefile/DeSO_2018.gpkg'
FFMPEG = '/opt/homebrew/bin/ffmpeg'

FPS = 60
FRAMES_PER_HOUR = 120
TOTAL_FRAMES = 24 * FRAMES_PER_HOUR
START_HOUR = 5
ARC_RISE_FRAMES = 8
ARC_FALL_FRAMES = 92
ARC_LIFESPAN = ARC_RISE_FRAMES + ARC_FALL_FRAMES
FLOW_FLOOR = 50
FLOW_ALPHA_CAP = 250
CATEGORY_COLORS = {'education': '#c98500', 'work': '#199e70'}
INSET_LAEN = ('01', '03')

FIG_W, FIG_H, DPI = 19.2, 10.8, 100  # 1920 x 1080
BG = 'black'
EDGE = '#5a5a5a'
MUTED = '#c3c2b7'
TICK = '#898781'
N_RESIDENT_BINS = 8
EVENT_WRAP_WIDTH = 50
STILL_TIMES = ['0700', '0800', '1000', '1630', '0300', '0704']  # 0704: extra still kept from PMD-025
CHECK_TIMES = ['0556', '0600', '0620', '0756', '0800', '0820']  # PMD-026 timing check frames (check_HHMM.png)


def frame_of(hhmm):
    h, m = int(hhmm[:2]), int(hhmm[2:])
    return ((h - START_HOUR) % 24) * FRAMES_PER_HOUR + m * 2


def colour_weights(f):
    """(k0, k1, t): blend (1 - t) * sample[k0] + t * sample[k1] of the k:30 samples bracketing frame f."""
    clock = (START_HOUR * FRAMES_PER_HOUR + f) % TOTAL_FRAMES   # frames since 00:00
    s = (clock - FRAMES_PER_HOUR // 2) % TOTAL_FRAMES             # frames since 00:30 (sample 0)
    k0 = s // FRAMES_PER_HOUR
    return k0, (k0 + 1) % 24, (s % FRAMES_PER_HOUR) / FRAMES_PER_HOUR


def live_transition(f):
    """(hour_from, local_frame) of the transition whose envelope covers frame f, or None.

    The transition hour_from=h peaks on the frame of clock time (h+1):00 and is spawned
    ARC_RISE_FRAMES before it; wraps modulo TOTAL_FRAMES (see module docstring)."""
    g = (f + ARC_RISE_FRAMES) % TOTAL_FRAMES
    local = g % FRAMES_PER_HOUR
    if local >= ARC_LIFESPAN:
        return None
    boundary_hour = (START_HOUR + g // FRAMES_PER_HOUR) % 24
    return (boundary_hour - 1) % 24, local


def envelope(local_frame):
    if local_frame < ARC_RISE_FRAMES:
        return local_frame / ARC_RISE_FRAMES
    t = local_frame - ARC_RISE_FRAMES
    if t < ARC_FALL_FRAMES:
        return 1.0 - t / ARC_FALL_FRAMES
    return 0.0


def geom_to_path(geom):
    polys = list(geom.geoms) if geom.geom_type == 'MultiPolygon' else [geom]
    verts, codes = [], []
    for poly in polys:
        for ring in [poly.exterior, *poly.interiors]:
            c = np.asarray(ring.coords)[:, :2]
            rc = np.full(len(c), MplPath.LINETO, dtype=np.uint8)
            rc[0] = MplPath.MOVETO
            rc[-1] = MplPath.CLOSEPOLY
            verts.append(c)
            codes.append(rc)
    return MplPath(np.concatenate(verts), np.concatenate(codes))


# ---------------------------------------------------------------------------------------------
# Data (loaded once in the parent; workers rebuild the figure from it in their initializer)
# ---------------------------------------------------------------------------------------------

def load_data(video_dir: Path, polygons: Path):
    occ = pl.read_parquet(video_dir / 'kommun_hourly_occupancy.parquet').sort('hour', 'kommun')
    kommuner = occ.filter(pl.col('hour') == 0)['kommun'].to_list()
    n_k = len(kommuner)
    assert occ.height == 24 * n_k
    pct = occ['pct_change'].to_numpy().reshape(24, n_k)
    occupancy = occ['occupants'].to_numpy().reshape(24, n_k).astype(float)
    residents = occ.filter(pl.col('hour') == 0)['residents'].to_numpy()

    flows = pl.read_parquet(video_dir / 'kommun_hourly_flows.parquet')
    assert flows.height == 0 or flows['count'].min() >= FLOW_FLOOR
    with open(video_dir / 'event_log.json') as fh:
        events = json.load(fh)

    deso = gpd.read_file(polygons)
    assert str(deso.crs).upper().endswith('3006'), deso.crs
    kom = deso[['kommunkod', 'geometry']].dissolve('kommunkod')
    if len(kom) != n_k or set(kom.index) != set(kommuner):
        raise SystemExit(f'STOP: {len(kom)} dissolved kommun polygons vs {n_k} population kommuner; '
                         f'only in polygons: {sorted(set(kom.index) - set(kommuner))}, '
                         f'only in population: {sorted(set(kommuner) - set(kom.index))}')
    kom = kom.loc[kommuner]
    centroids = kom.geometry.centroid
    centers = np.column_stack([centroids.x.values, centroids.y.values])
    k_lut = {k: i for i, k in enumerate(kommuner)}

    inset_mask = np.array([k[:2] in INSET_LAEN for k in kommuner])
    ix0, iy0, ix1, iy1 = kom[inset_mask].total_bounds
    pad = 0.03 * max(ix1 - ix0, iy1 - iy0)
    inset_ext = (ix0 - pad, iy0 - pad, ix1 + pad, iy1 + pad)

    # per-hour line segments (origin/dest centroid), colour, base alpha
    flows_by_hour = {}
    for h in range(24):
        fh = flows.filter(pl.col('hour_from') == h).sort('count')  # big flows drawn on top
        o = np.array([k_lut[k] for k in fh['origin_kommun'].to_list()], dtype=int)
        d = np.array([k_lut[k] for k in fh['dest_kommun'].to_list()], dtype=int)
        cnt = fh['count'].to_numpy()
        rgb = np.array([to_rgba(CATEGORY_COLORS[c]) for c in fh['category'].to_list()]).reshape(-1, 4)
        base = np.clip((cnt - FLOW_FLOOR) / (FLOW_ALPHA_CAP - FLOW_FLOOR), 0.0, 1.0)
        segs = np.stack([centers[o], centers[d]], axis=1) if len(o) else np.zeros((0, 2, 2))
        flows_by_hour[h] = {'segs': segs, 'rgb': rgb, 'base': base, 'dest': centers[d] if len(d) else np.zeros((0, 2))}

    main_geoms = kom.geometry.simplify(250, preserve_topology=True)
    ibox = box(*inset_ext)
    in_inset = kom.geometry.intersects(ibox).values
    inset_geoms = kom.geometry.simplify(60, preserve_topology=True)
    return {
        'kommuner': kommuner, 'pct': pct, 'occupancy': occupancy, 'residents': residents,
        'events': events, 'flows_by_hour': flows_by_hour, 'centers': centers,
        'main_paths': [geom_to_path(g) for g in main_geoms],
        'inset_paths': [geom_to_path(g) for g, m in zip(inset_geoms, in_inset) if m],
        'inset_idx': np.nonzero(in_inset)[0],
        'outline_main': geom_to_path(kom.geometry.union_all().simplify(250)),
        'bounds': kom.total_bounds, 'inset_ext': inset_ext,
    }


# ---------------------------------------------------------------------------------------------
# Figure (built once per worker)
# ---------------------------------------------------------------------------------------------

class Renderer:
    def __init__(self, D):
        self.D = D
        self.cmap = LinearSegmentedColormap.from_list('ratio_diverging', ['#3987e5', '#000000', '#e66767'], N=256)
        self.norm = TwoSlopeNorm(vmin=-100.0, vcenter=0.0, vmax=100.0)
        fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG)
        self.fig = fig
        fig.text(0.015, 0.955, 'Spatio-temporally explicit synthetic population of Sweden',
                 fontsize=24, color='white', ha='left', va='center')

        # --- main map (left, full height) -------------------------------------------------
        minx, miny, maxx, maxy = D['bounds']
        pad = (maxy - miny) * 0.01
        ax = fig.add_axes([0.005, 0.075, 0.255, 0.845])
        ax.set_facecolor(BG)
        ax.set_xlim(minx - pad, maxx + pad)
        ax.set_ylim(miny - pad, maxy + pad)
        ax.set_aspect('equal', anchor='C')
        ax.axis('off')
        self.ax = ax
        self.main_coll = PatchCollection([PathPatch(p) for p in D['main_paths']], cmap=self.cmap, norm=self.norm,
                                         edgecolors='#cccccc', linewidths=0.08, zorder=2)
        ax.add_collection(self.main_coll)
        ax.add_patch(PathPatch(D['outline_main'], facecolor='none', edgecolor=EDGE, linewidth=0.7, zorder=3))
        ix0, iy0, ix1, iy1 = D['inset_ext']
        ax.add_patch(Rectangle((ix0, iy0), ix1 - ix0, iy1 - iy0, facecolor='none', edgecolor='white',
                               linewidth=1.0, zorder=6))

        # --- Stockholm-Uppsala inset -------------------------------------------------------
        iax = fig.add_axes([0.255, 0.075, 0.40, 0.845])
        iax.set_facecolor(BG)
        iax.set_xlim(ix0, ix1)
        iax.set_ylim(iy0, iy1)
        iax.set_aspect('equal', anchor='C')
        iax.set_xticks([])
        iax.set_yticks([])
        for s in iax.spines.values():
            s.set_color('white')
            s.set_linewidth(1.0)
        self.iax = iax
        self.inset_coll = PatchCollection([PathPatch(p) for p in D['inset_paths']], cmap=self.cmap, norm=self.norm,
                                          edgecolors='#cccccc', linewidths=0.25, zorder=2)
        iax.add_collection(self.inset_coll)
        iax.text(0.015, 0.985, 'Stockholm–Uppsala (län 01 + 03)', transform=iax.transAxes, ha='left', va='top',
                 fontsize=14, color=MUTED, zorder=7,
                 bbox=dict(facecolor=BG, edgecolor='none', alpha=0.6, pad=3))

        # --- flow lines (one LineCollection + one scatter per map) -------------------------
        self.lines_main = LineCollection([], linewidths=0.6, zorder=4)
        self.lines_inset = LineCollection([], linewidths=1.0, zorder=4)
        ax.add_collection(self.lines_main)
        iax.add_collection(self.lines_inset)
        self.dots_main = ax.scatter([], [], s=6, linewidths=0, zorder=5)
        self.dots_inset = iax.scatter([], [], s=14, linewidths=0, zorder=5)
        for a in (ax, iax):  # scatter() may autoscale; re-pin
            a.set_autoscale_on(False)

        # --- right column ------------------------------------------------------------------
        X0 = 0.675
        self.clock = fig.text(0.985, 0.955, '00:00', ha='right', va='center', fontsize=56, fontweight='bold',
                              family='monospace', color='white')

        cax = fig.add_axes([X0, 0.78, 0.30, 0.022])
        sm = plt.cm.ScalarMappable(cmap=self.cmap, norm=self.norm)
        cbar = fig.colorbar(sm, cax=cax, orientation='horizontal')
        ticks = [-100.0, -50.0, 0.0, 50.0, 100.0]
        cbar.set_ticks(ticks)
        cbar.set_ticklabels([f'{v:+.0f}%' if v != 0 else '0%' for v in ticks])
        cbar.ax.xaxis.set_tick_params(color='white', labelsize=13)
        plt.setp(cbar.ax.get_xticklabels(), color='white')
        cbar.outline.set_edgecolor('#3a3a3a')
        cax.set_title('population change from residents (%)', color='white', fontsize=14, pad=8)

        handles = [
            Line2D([0], [0], color=CATEGORY_COLORS['education'], lw=3, label='home ↔ university'),
            Line2D([0], [0], color=CATEGORY_COLORS['work'], lw=3, label='home ↔ work'),
            Rectangle((0, 0), 1, 1, facecolor='none', edgecolor='white', label='inset area'),
        ]
        fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(X0, 0.70), fontsize=13, facecolor=BG,
                   edgecolor='#3a3a3a', labelcolor='white', framealpha=0.7, ncol=3, columnspacing=1.2,
                   handlelength=1.6)

        ev_ax = fig.add_axes([X0, 0.42, 0.30, 0.175])
        ev_ax.set_facecolor(BG)
        for s in ev_ax.spines.values():
            s.set_color('#3a3a3a')
        ev_ax.set_xticks([])
        ev_ax.set_yticks([])
        ev_ax.set_xlim(0, 1)
        ev_ax.set_ylim(0, 1)
        ev_ax.set_title('event log', fontsize=13, color=MUTED, pad=4, loc='left')
        self.ev_h_in = 0.175 * FIG_H
        self.NOW_FS, self.NEXT_FS, self.NOW_Y = 12.5, 11.5, 0.93
        self.now_text = ev_ax.text(0.03, self.NOW_Y, '', fontsize=self.NOW_FS, color='white', va='top', ha='left',
                                   family='monospace')
        self.next_text = ev_ax.text(0.03, 0.4, '', fontsize=self.NEXT_FS, color='#8a8a8a', va='top', ha='left',
                                    family='monospace')

        # box plot inset: residents (x, log) vs occupants (y, log)
        res = D['residents']
        log_res = np.log10(res)
        self.bin_edges = np.linspace(log_res.min(), log_res.max(), N_RESIDENT_BINS + 1)
        self.bin_idx = np.clip(np.digitize(log_res, self.bin_edges[1:-1]), 0, N_RESIDENT_BINS - 1)
        self.bin_centers = (self.bin_edges[:-1] + self.bin_edges[1:]) / 2
        self.bin_width = (self.bin_edges[1] - self.bin_edges[0]) * 0.7
        lo = np.log10(np.clip(D['occupancy'], 1, None))
        self.y_min, self.y_max = float(lo.min()), float(lo.max())
        self.y_pad = (self.y_max - self.y_min) * 0.05
        self.x_ticks = list(range(int(np.floor(self.bin_edges[0])), int(np.ceil(self.bin_edges[-1])) + 1))
        self.y_ticks = list(range(int(np.floor(self.y_min)), int(np.ceil(self.y_max)) + 1))
        self.box_ax = fig.add_axes([X0 + 0.035, 0.12, 0.265, 0.215])

        fig.text(0.5, 0.012,
                 'Blue kommuner have emptied out; red have filled up; black is balanced with its resident population '
                 'in Dynamo v0.2.1 (SCB register 2020).\n'
                 f'Lines show kommun-to-kommun movement of at least {FLOW_FLOOR} people; '
                 f'opacity scales with volume, saturating at {FLOW_ALPHA_CAP}+.',
                 ha='center', va='bottom', fontsize=13, color=MUTED, linespacing=1.4)

    def _boxplot(self, occ):
        b = self.box_ax
        b.clear()
        b.set_facecolor(BG)
        for s in b.spines.values():
            s.set_color('#3a3a3a')
        lo = np.log10(np.clip(occ, 1, None))
        data = [lo[self.bin_idx == i] for i in range(N_RESIDENT_BINS)]
        bp = b.boxplot(data, positions=self.bin_centers, widths=self.bin_width, patch_artist=True, showfliers=False)
        for box in bp['boxes']:
            box.set(facecolor='#184f95', edgecolor='#86b6ef', linewidth=0.9)
        for el in ('whiskers', 'caps'):
            for ln in bp[el]:
                ln.set(color='#86b6ef', linewidth=0.9)
        for m in bp['medians']:
            m.set(color='#e66767', linewidth=1.2)
        b.set_xlim(self.bin_edges[0] - 0.05, self.bin_edges[-1] + 0.05)
        b.set_ylim(self.y_min - self.y_pad, self.y_max + self.y_pad)
        b.set_xticks(self.x_ticks)
        b.set_xticklabels([f'$10^{{{v}}}$' for v in self.x_ticks], fontsize=11, color=TICK)
        b.set_yticks(self.y_ticks)
        b.set_yticklabels([f'$10^{{{v}}}$' for v in self.y_ticks], fontsize=11, color=TICK)
        b.tick_params(colors=TICK, length=3)
        b.set_xlabel('residents', fontsize=11, color=TICK, labelpad=1)
        b.set_ylabel('occupants', fontsize=11, color=TICK, labelpad=1)
        b.set_title('residents vs occupants per kommun (log-log)', fontsize=13, color=MUTED, pad=4)

    def _events(self, now, nxt):
        now_w = textwrap.fill(now, EVENT_WRAP_WIDTH)
        self.now_text.set_text(now_w)
        n_lines = now_w.count('\n') + 1
        box_pt = self.ev_h_in * 72
        y = self.NOW_Y - n_lines * self.NOW_FS * 1.2 / box_pt - 0.08
        self.next_text.set_position((0.03, y))
        self.next_text.set_text(textwrap.fill('next: ' + nxt, EVENT_WRAP_WIDTH))

    def render(self, f, out_path):
        D = self.D
        h = (START_HOUR + f // FRAMES_PER_HOUR) % 24
        local = f % FRAMES_PER_HOUR
        minute = local // 2

        k0, k1, t = colour_weights(f)
        vals = (1 - t) * D['pct'][k0] + t * D['pct'][k1]
        self.main_coll.set_array(vals)
        self.inset_coll.set_array(vals[D['inset_idx']])
        self._boxplot((1 - t) * D['occupancy'][k0] + t * D['occupancy'][k1])
        self.clock.set_text(f'{h:02d}:{minute:02d}')
        self._events(D['events']['current_text_by_hour'][h], D['events']['next_text_by_hour'][h])

        live = live_transition(f)
        fl = D['flows_by_hour'][live[0]] if live else None
        if live and len(fl['segs']):
            rgba = fl['rgb'].copy()
            rgba[:, 3] = envelope(live[1]) * fl['base']
            segs, dest = fl['segs'], fl['dest']
        else:
            rgba, segs, dest = np.zeros((0, 4)), np.zeros((0, 2, 2)), np.zeros((0, 2))
        for lc, sc in ((self.lines_main, self.dots_main), (self.lines_inset, self.dots_inset)):
            lc.set_segments(segs)
            lc.set_colors(rgba)
            sc.set_offsets(dest)
            sc.set_facecolors(rgba)
        self.fig.savefig(out_path, facecolor=BG, dpi=DPI)


_R = None
_FRAMES_DIR = None


def _init_worker(D, frames_dir):
    global _R, _FRAMES_DIR
    _R = Renderer(D)
    _FRAMES_DIR = frames_dir


def _render_one(f):
    _R.render(f, _FRAMES_DIR / f'frame_{f:04d}.png')
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--video-dir', type=Path, default=DEFAULT_VIDEO_DIR,
                    help='directory holding Stage 1 outputs; frames/, stills and the mp4 are written here')
    ap.add_argument('--polygons', type=Path, default=DEFAULT_POLYGONS)
    ap.add_argument('--output', type=Path, default=None, help='mp4 path (default <video-dir>/sweden_residents_ratio.mp4)')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--smoke-frames', type=int, default=None, help='render only the first N frames, no encode')
    g.add_argument('--single-frame', type=int, default=None, help='render exactly frame F, no encode')
    g.add_argument('--stills', action='store_true',
                   help=f'render still_HHMM.png for {STILL_TIMES} and check_HHMM.png for {CHECK_TIMES} only')
    ap.add_argument('--no-encode', action='store_true')
    args = ap.parse_args()
    out_mp4 = args.output or args.video_dir / 'sweden_residents_ratio.mp4'
    frames_dir = args.video_dir / 'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    D = load_data(args.video_dir, args.polygons)
    print(f'data loaded: {len(D["kommuner"])} kommuner, inset extent {np.round(D["inset_ext"]).tolist()} '
          f'({len(D["inset_idx"])} kommun polygons drawn in inset) [{time.time() - t0:.1f}s]')

    if args.single_frame is not None or args.stills:
        r = Renderer(D)
        if args.stills:
            for hhmm in STILL_TIMES:
                p = args.video_dir / f'still_{hhmm}.png'
                r.render(frame_of(hhmm), p)
                print(f'{p} (frame {frame_of(hhmm)})')
            for hhmm in CHECK_TIMES:
                p = args.video_dir / f'check_{hhmm}.png'
                r.render(frame_of(hhmm), p)
                print(f'{p} (frame {frame_of(hhmm)})')
        else:
            p = frames_dir / f'frame_{args.single_frame:04d}.png'
            r.render(args.single_frame, p)
            print(p)
        return

    n_frames = TOTAL_FRAMES if args.smoke_frames is None else min(TOTAL_FRAMES, args.smoke_frames)
    t1 = time.time()
    if args.workers <= 1:
        _init_worker(D, frames_dir)
        for f in range(n_frames):
            _render_one(f)
    else:
        with Pool(args.workers, initializer=_init_worker, initargs=(D, frames_dir)) as pool:
            done = 0
            for _ in pool.imap_unordered(_render_one, range(n_frames), chunksize=8):
                done += 1
                if done % 240 == 0:
                    print(f'  {done}/{n_frames} frames [{time.time() - t1:.0f}s]', flush=True)
    dt = time.time() - t1
    print(f'rendered {n_frames} frames with {args.workers} worker(s) in {dt:.1f}s '
          f'({n_frames / dt:.1f} frames/s)')

    if args.smoke_frames is not None or args.no_encode:
        return
    t2 = time.time()
    subprocess.run([
        FFMPEG, '-y', '-loglevel', 'error', '-stats',
        '-framerate', str(FPS), '-i', str(frames_dir / 'frame_%04d.png'),
        '-frames:v', str(TOTAL_FRAMES),
        '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(out_mp4),
    ], check=True)
    print(f'encoded {out_mp4} in {time.time() - t2:.1f}s; total {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
