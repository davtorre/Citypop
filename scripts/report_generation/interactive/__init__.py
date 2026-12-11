"""Interactive (Plotly + SVG) report package for RPM-006.

Payload modules (payload_io, payload_validation, payload_dag) each return a list
of section dicts (brief RPM-006 Sec.7.1); build_interactive_report.py assembles
them with the css/ and js/ assets into template.html.
"""
