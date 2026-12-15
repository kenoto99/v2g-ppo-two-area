"""Fill the three IEEE Access resubmission forms (Word) from the LaTeX response letter.

Usage: python scripts/fill_ieee_forms.py <response_template.docx> <byline_form.docx> <checklist.docx> <outdir>

The response text is taken from manuscript/response_to_reviewers.tex: every \\rc{...}{concern} block with its
\\resp and \\act paragraphs. Macros are resolved from results_macros.tex / verify_macros.tex, cross-references
from access.aux, and the remaining LaTeX markup is reduced to plain text.
"""
import copy, os, re, sys
import docx
from docx.shared import RGBColor

MS = os.path.join(os.path.dirname(__file__), "..", "manuscript")
MID = "Access-2026-56544"
TITLE = ("Two-Time-Scale Coordination of Vehicle-to-Grid Voltage Support and Frequency Reserve "
         "in a Two-Area System Using Proximal Policy Optimization")
AUTHORS = ["Sontaya Manmai", "Prakasit Prabpal", "Yuttana Kongjeen", "Kulsomsap Yenchamchalit",
           "Somchat Sonasang", "Kritphon Phanrattanachai", "Krischonme Bhumkittipich"]

# ---------------------------------------------------------------- LaTeX -> text
macros = {}
for f in ("results_macros.tex", "verify_macros.tex"):
    for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}", open(os.path.join(MS, f)).read()):
        macros[m.group(1)] = m.group(2)
labels = {}
for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{(.*?)\}\{\d+\}", open(os.path.join(MS, "access.aux")).read()):
    labels[m.group(1)] = re.sub(r"\\mbox\s*", "", m.group(2)).replace("{", "").replace("}", "").strip()


def tex2txt(s):
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = re.sub(r"\\(eqref)\{([^}]*)\}", lambda m: "(" + labels.get(m.group(2), "?") + ")", s)
    s = re.sub(r"\\ref\{([^}]*)\}", lambda m: labels.get(m.group(1), "?"), s)
    for _ in range(3):
        s = re.sub(r"\\([A-Za-z]+)(?![A-Za-z])(\{\})?", lambda m: macros[m.group(1)] if m.group(1) in macros else m.group(0), s)
    s = re.sub(r"\\(textbf|emph|textit|texttt|url|mbox|text|mathrm|textcolor\{[^}]*\})\{", "{", s)
    for _ in range(4):
        s = re.sub(r"\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\%", "%").replace("\\_", "_").replace("\\&", "&").replace("\\,", " ").replace("~", " ")
    s = s.replace("``", "\u201c").replace("''", "\u201d").replace("`", "\u2018").replace("---", "\u2014").replace("--", "\u2013")
    s = s.replace("$\\pm$", "\u00b1").replace("\\pm", "\u00b1").replace("$\\times$", "\u00d7").replace("\\times", "\u00d7")
    s = s.replace("\\cdot", "\u00b7").replace("\\delta", "\u03b4").replace("\\rho", "\u03c1").replace("\\kappa", "\u03ba")
    s = s.replace("\\tau_d", "\u03c4d").replace("\\tau", "\u03c4").replace("\\max", "max").replace("\\min", "min")
    s = s.replace("\\le", "\u2264").replace("\\ge", "\u2265").replace("\\pi", "\u03c0").replace("\\ ", " ")
    s = re.sub(r"\\(par|noindent|medskip|smallskip|itshape|normalfont|bfseries|large|footnotesize|small)\b", "", s)
    s = re.sub(r"\^\{?([^{}$ ]+)\}?", lambda m: {"2": "\u00b2", "-9": "\u207b\u2079", "-10": "\u207b\u00b9\u2070", "-15": "\u207b\u00b9\u2075"}.get(m.group(1), "^" + m.group(1)), s)
    s = s.replace("_i", "i").replace("_d", "d").replace("$", "")
    s = re.sub(r"\\[A-Za-z]+", "", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" ?\n ?", " ", s)
    return s.strip()


src = open(os.path.join(MS, "response_to_reviewers.tex")).read()
body = src[src.index("\\begin{document}"):]
# opening letter: paragraphs between "Dear Dr." and "\section*{Reviewer 1}"
intro = body[body.index("We thank you for the detailed"):body.index("\\section*{Reviewer 1}")]
intro_pars = []
for chunk in re.split(r"\n\s*\n", intro):
    chunk = chunk.strip()
    if not chunk:
        continue
    if chunk.startswith("\\begin{enumerate}") or chunk.startswith("\\end{enumerate}"):
        for it in re.split(r"\\item ", chunk)[1:]:
            intro_pars.append("\u2022 " + tex2txt(it))
        continue
    if "\\item" in chunk:
        for it in re.split(r"\\item ", chunk):
            if it.strip() and not it.strip().startswith("\\begin"):
                intro_pars.append("\u2022 " + tex2txt(it))
        continue
    intro_pars.append(tex2txt(chunk))
# concern blocks
blocks = []
pat = re.compile(r"\\rc\{([^}]*)\}\{", re.S)
pos = [m.start() for m in pat.finditer(body)]
ends = pos[1:] + [body.index("\\section*{Changes not prompted")]
for a, b in zip(pos, ends):
    blk = body[a:b]
    m = pat.match(blk)
    i = m.end(); depth = 1
    while depth:
        if blk[i] == "{": depth += 1
        elif blk[i] == "}": depth -= 1
        i += 1
    concern = blk[m.end():i - 1]
    rest = blk[i:]
    resp = rest[rest.index("\\resp") + 5:rest.index("\\act")]
    act = rest[rest.index("\\act") + 4:]
    act = re.sub(r"\\section\*.*", "", act, flags=re.S)
    title = m.group(1)
    rev = "1" if "1." in title or "soundness" in title.lower() else "2"
    blocks.append(dict(title=title, rev=rev, concern=tex2txt(concern), resp=tex2txt(resp), act=tex2txt(act)))
unprompted = body[body.index("\\section*{Changes not prompted"):]
unprompted = unprompted[unprompted.index("}") + 1:unprompted.index("We thank the reviewers again")]
unprompted = tex2txt(unprompted)
closing = tex2txt(body[body.index("We thank the reviewers again"):body.index("\\end{document}")])
print(f"{len(blocks)} concern blocks, {len(intro_pars)} intro paragraphs")

# ---------------------------------------------------------------- helpers for Word


def set_runs(par, parts):
    """parts: list of (text, bold, rgb or None). Keeps the paragraph's style, replaces runs."""
    for r in list(par.runs):
        r._element.getparent().remove(r._element)
    for text, bold, rgb in parts:
        r = par.add_run(text); r.bold = bold; r.font.name = "Calibri"; r.font.size = docx.shared.Pt(11)
        if rgb: r.font.color.rgb = RGBColor(*rgb)
    return par


def insert_after(par, parts, template=None, page_break=False):
    new = copy.deepcopy((template or par)._element)
    par._element.addnext(new)
    p = docx.text.paragraph.Paragraph(new, par._parent)
    pPr = p._element.pPr
    if pPr is not None and not page_break:
        for el in pPr.findall(docx.oxml.ns.qn("w:pageBreakBefore")):
            pPr.remove(el)
    return set_runs(p, parts)


GREEN = (0x00, 0x80, 0x00)

# ---------------------------------------------------------------- 1. response to reviewers
tpl_resp, tpl_byline, tpl_check, outdir = sys.argv[1:5]
os.makedirs(outdir, exist_ok=True)
d = docx.Document(tpl_resp)
P = d.paragraphs
set_runs(P[0], [("Original Manuscript ID: ", True, None), (MID, False, None)])
set_runs(P[1], [("Original Article Title: ", True, None), ("\u201c" + TITLE + "\u201d", False, None)])
set_runs(P[8], [("Dear Dr. Xu, dear Reviewers,", False, None)])
set_runs(P[11], [("We are uploading (a) our point-by-point response to the comments (below) (response to reviewers, under "
                  "\u201cAuthor\u2019s Response Files\u201d), (b) an updated manuscript in which every addition or change since the "
                  "submitted version is highlighted in colour by the reviewer whose comment prompted it (blue = Reviewer 1, "
                  "orange = Reviewer 2, purple = both, green = other author edits; deleted text is not shown) (as "
                  "\u201cHighlighted PDF\u201d), and (c) a clean updated manuscript without highlights (\u201cMain Manuscript\u201d, "
                  "LaTeX source and PDF).", False, None)])
set_runs(P[15], [("Kritphon Phanrattanachai (submitting author), on behalf of all authors; corresponding author: "
                  "Krischonme Bhumkittipich (krischonme.b@en.rmutt.ac.th)", False, None)])
# summary of changes after the uploading paragraph (P11), before "Best regards"
anchor = P[11]
anchor = insert_after(anchor, [("", False, None)])
anchor = insert_after(anchor, [("Summary of the changes. ", True, None), (intro_pars[0], False, None)])
for t in intro_pars[1:]:
    anchor = insert_after(anchor, [(t, False, None)])
anchor = insert_after(anchor, [("Changes not prompted by a specific comment. ", True, None), (unprompted, False, None)])
# concern blocks: replace the six template blocks (P30..P58) by ours
first = P[30]
# remove template blocks P30..P58
for p in P[30:59]:
    p._element.getparent().remove(p._element)
for p_ in P[18:29]:          # surplus empty paragraphs of the template
    p_._element.getparent().remove(p_._element)
anchor = P[29]
tmpl = P[30]   # detached element, used as formatting template
for i, b in enumerate(blocks):
    n = b["title"].replace("Comment ", "")
    label = f"Reviewer#{b['rev']}, {('Technical soundness remark' if 'soundness' in b['title'].lower() else 'Concern # ' + n.split('.')[-1])}: "
    anchor = insert_after(anchor, [(label, True, GREEN), (b["concern"], False, None)], tmpl, page_break=(i == 0))
    anchor = insert_after(anchor, [("Author response: ", True, None), (b["resp"], False, None)], tmpl)
    anchor = insert_after(anchor, [("Author action: ", True, None), (b["act"], False, None)], tmpl)
    anchor = insert_after(anchor, [("", False, None)], tmpl)
anchor = insert_after(anchor, [(closing, False, None)], tmpl)
out1 = os.path.join(outdir, "IEEE-Access-Response-to-Reviewers_Access-2026-56544.docx")
d.save(out1)

# ---------------------------------------------------------------- 2. byline change form (no change)
d = docx.Document(tpl_byline)
P = d.paragraphs
set_runs(P[0], [("Original Manuscript ID: ", True, None), (MID, False, None)])
set_runs(P[1], [("Original Article Title: ", True, None), ("\u201c" + TITLE + "\u201d", False, None)])
authors = ", ".join(AUTHORS[:-1]) + ", and " + AUTHORS[-1]
set_runs(P[18], [("Original Author List: ", True, None), (authors + " (seven authors; corresponding author: Krischonme Bhumkittipich).", False, None)])
set_runs(P[20], [("Updated Author List: ", True, None), (authors + " (unchanged: same seven authors in the same order).", False, None)])
set_runs(P[22], [("Justification for Changes: ", True, None),
                 ("No change to the authorship or to the order of authors is requested. The only differences in the author "
                  "block of the resubmitted manuscript are typographical: the given name of the fourth author is spelled "
                  "\u201cKulsomsap\u201d (previously \u201cKulsomsup\u201d), as in her institutional records and ORCID profile, her "
                  "biography and affiliation line were updated to her current position, author photographs are now in "
                  "grayscale, and ORCID iDs were added for the six authors who have one. All authors have approved the "
                  "resubmitted version.", False, None)])
out2 = os.path.join(outdir, "Request-for-Byline-Change_Access-2026-56544.docx")
d.save(out2)

# ---------------------------------------------------------------- 3. resubmission checklist
d = docx.Document(tpl_check)
t = d.tables[0]
notes = {
    1: "Done. Every comment of both reviewers and the AE's letter was addressed; the point-by-point response lists the concern, the response and the action for each.",
    2: "Done. The manuscript was proofread in full after the rewrite; the highlighted PDF also records grammatical changes.",
    3: "Done. All equations are numbered display equations in IEEE style; the nomenclature table (Table 1) defines every symbol and unit.",
    4: "Done. References are in IEEE style; five indirectly related references were removed and three added (two suggested by Reviewer 2, one on delayed EV frequency control).",
    5: "Not applicable (no video).",
    6: "Uploaded as \u201cAuthor's Response Files\u201d: IEEE-Access-Response-to-Reviewers_Access-2026-56544.docx (and PDF).",
    7: "Uploaded as \u201cHighlighted PDF\u201d: Manuscript_v4_highlighted_by_reviewer.pdf (additions coloured by reviewer; deletions not shown).",
    8: "Uploaded: Supplementary_Material.pdf (S1 to S8: reproducibility, learning curves, verification details, surrogates, vehicle-level model, degradation model, assumptions, droop stability).",
    9: "Uploaded as \u201cMain Manuscript\u201d: LaTeX_source_v4.zip (IEEE Access template, biographies and grayscale photos included).",
    10: "Uploaded as \u201cMain Manuscript \u2013 PDF\u201d: Manuscript_v4_clean.pdf (23 pages, double column, single spaced).",
}
from docx.oxml.ns import qn
W14 = "http://schemas.microsoft.com/office/word/2010/wordml"
for r, txt in notes.items():
    cell = t.rows[r].cells[1]
    # tick the content-control check box (w14:checked = 1, glyph U+2612) and drop the empty spacer paragraphs
    for sdt in ([] if r == 5 else cell._element.iter(qn("w:sdt"))):   # the video row stays unticked (not applicable)
        for chk in sdt.iter("{%s}checked" % W14):
            chk.set("{%s}val" % W14, "1")
        for tnode in sdt.iter(qn("w:t")):
            if tnode.text and "\u2610" in tnode.text:
                tnode.text = tnode.text.replace("\u2610", "\u2612")
    pars = cell.paragraphs
    for p_ in pars[1:]:
        p_._element.getparent().remove(p_._element)
    note = pars[0]
    set_runs(note, [(txt, False, None)])
    for r_ in note.runs:
        r_.font.size = docx.shared.Pt(8)
    note.alignment = docx.enum.text.WD_ALIGN_PARAGRAPH.LEFT
    # note below the box: move the paragraph after the sdt
    sdt = cell._element.find(qn("w:sdt"))
    if sdt is not None:
        sdt.addnext(note._element)
out3 = os.path.join(outdir, "Resubmission-Checklist_Access-2026-56544.docx")
d.save(out3)
print("written:", out1, out2, out3, sep="\n  ")
