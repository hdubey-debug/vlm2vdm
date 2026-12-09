"""Shared toolkit of the paper's figure scripts (paper/figures/fig*.py).

  style   house style: setup() (Inter everywhere, sizes, widths, no top/right spines), palette, markers, TEXT_W, COL_W
  vn      every number from VERIFIED_NUMBERS.json and every array from verify/out/figdata, logged per figure
  glyphs  frame ticks (filled = inside the evidence span) and the evidence span (gold bracket over a wash)
  save    exact-size PDF with Title-only metadata, layout check, 300 / 600 dpi PNG previews from the PDF

Usage in a figure script (run as /usr/bin/python3 -B paper/figures/figN_name.py):
  from vdmfig import style, vn, glyphs, save
  style.setup()                    # before creating any figure
  ...
  save.save(fig, "figN_name", style.TEXT_W, height)
  vn.write_log("figN_name")
"""
