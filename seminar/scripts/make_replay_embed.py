#!/usr/bin/env python3
"""The Model 1 vs Model 2a replay of ../abm for slide Replay of siesta_seminar.tt.md.

Takes abm's own deck wrapper (abm/docs/presentations/model_2a_report_assets/replay_embed.html, written by
abm/code/deck_model_2a_embed.py) and only moves its <base> so the app's files resolve from seminar/, where the deck
HTML lives: seminar/ -> ../../abm/apps/sir_replay_ensemble/. The app and its data stay in ../abm.

  python3 -I scripts/make_replay_embed.py
"""
from pathlib import Path

SEM = Path(__file__).resolve().parents[1]
ABM = SEM.parents[1] / 'abm'
src = (ABM / 'docs/presentations/model_2a_report_assets/replay_embed.html').read_text()
old = '<base href="../../apps/sir_replay_ensemble/">'
assert src.count(old) == 1, 'abm replay_embed.html changed: no single <base> to move'
# Inside the deck the page is an about:srcdoc document: the deep link (#r=m1_m2a&...&t=864) cannot be written into its
# URL, so the app opens on its first replay. Open the right one through the app's own controls instead.
OPEN = """<script>
// seminar deck: open replay m1_m2a at t = 864 (Fri 22 May 12:00, first heat day) through the app's own controls
(() => {
  const want = 'm1_m2a', t0 = 864, $ = (id) => document.getElementById(id);
  let phase = 0, tries = 0;
  const tick = () => {
    if (++tries > 400) return;
    const sel = $('replaySel'), sl = $('slider');
    if (phase === 0 && sel && [...sel.options].some((o) => o.value === want)) {
      if (sel.value !== want) { sel.value = want; sel.onchange && sel.onchange({ target: sel }); }
      phase = 1;
    } else if (phase === 1 && sl && +sl.max > t0 && sel.value === want) {
      sl.value = t0; sl.oninput && sl.oninput({ target: sl }); return;
    }
    setTimeout(tick, 100);
  };
  addEventListener('load', tick);
})();
</script>
"""
s = src.replace(old, '<base href="../../abm/apps/sir_replay_ensemble/">')
assert s.count('</body>') == 1
out = SEM / 'assets' / 'replay_embed.html'
out.write_text(s.replace('</body>', OPEN + '</body>'))
print(out, out.stat().st_size)
