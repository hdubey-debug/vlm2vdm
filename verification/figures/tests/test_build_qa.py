"""Tests of qa_wrapper/build_qa.py, the page that shows each figure at its printed size next to body text.

Why these matter: the wrapper exists to judge a figure at true size, so \\includegraphics must carry no width option
(one would rescale the figure and every font in it, and the QA page would lie); a 6.875 in figure must span both
columns (figure*) and a 3.25 in one sit in a column (figure); a figure whose PDF does not exist yet must be named on
the page, not dropped silently; and the page renderer finds each figure's page through the aux file, so that parse
must read the hyperref form of \\newlabel. The offline Tectonic cache has no bold typewriter font (the first build
halted on it), so the document must not ask for \\texttt.
These tests do not run TeX; the end-to-end build runs on a compute node (see the module docstring).
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "qa_wrapper"))

import build_qa  # noqa: E402

PLACED = [("figA_wide", "fig/figA_wide.pdf", (6.875, 2.4)), ("figB_col", "fig/suppl/figB_col.pdf", (3.25, 1.2))]


def test_figures_are_placed_at_natural_size_in_the_right_float():
    doc = build_qa.document(PLACED, [])
    assert "\\includegraphics{fig/figA_wide.pdf}" in doc
    assert "\\includegraphics{fig/suppl/figB_col.pdf}" in doc
    assert "\\includegraphics[" not in doc                       # no width, scale or height option anywhere
    wide = doc.index("\\includegraphics{fig/figA_wide.pdf}")
    col = doc.index("\\includegraphics{fig/suppl/figB_col.pdf}")
    assert doc.rfind("\\begin{figure*}[t]", 0, wide) > doc.rfind("\\begin{figure}[t]", 0, wide)
    assert doc.rfind("\\begin{figure}[t]", 0, col) > doc.rfind("\\begin{figure*}[t]", 0, col)
    assert "\\label{qa:figA_wide}" in doc and "\\label{qa:figB_col}" in doc


def test_missing_figures_are_named_on_the_page():
    doc = build_qa.document(PLACED, ["fig9_missing"])
    assert "Skipped (no PDF yet):} fig9\\_missing" in doc


def test_document_avoids_the_typewriter_font():
    assert "\\texttt" not in build_qa.document(PLACED, ["fig9_missing"])


def test_label_pages_reads_the_hyperref_aux_form(tmp_path):
    aux = tmp_path / "qa_xetex.aux"
    aux.write_text("\\newlabel{qa:fig2_method}{{1}{2}{Dummy caption for fig2\\_method (QA page).\\relax }"
                   "{figure.caption.1}{}}\n"
                   "\\newlabel{qa:fig2_method@cref}{{[figure][1][]1}{[1][1][]2}}\n"     # cleveref's twin label
                   "\\newlabel{qa:figS1_lora_drift}{{2}{5}{Dummy caption}{figure.caption.2}{}}\n"
                   "\\newlabel{other:label}{{3}{9}{x}{y}{}}\n")
    assert build_qa.label_pages(str(aux)) == {"fig2_method": 2, "figS1_lora_drift": 5}
