#!/bin/bash
# Highlighted PDF for the resubmission: additions coloured by the reviewer whose comment prompted them,
# deleted text not shown. Blue = Reviewer 1, orange = Reviewer 2, purple = both, green = other author edits.
# Usage: ./build_diff_reviewers.sh [submitted-sources-folder]
set -e
cd "$(dirname "$0")"
BASE=${1:-../manuscript_submitted}
mkdir -p diffrev
python3 - "$BASE" <<'PY'
import re, sys, subprocess, os
BASE = sys.argv[1]
# anchors in the revised text (regex, applied in order of first appearance) -> tag
MAP = {
 "sec_abstract": [(r"\\begin\{abstract\}", "RB")],
 "sec_intro_methods": [
  (r"Electric vehicles \(EVs\) connected", "RA"),
  (r"The\nbroader literature on storage flexibility|The broader literature on storage flexibility", "R2"),
  (r"Three gaps follow from this survey", "R1"),
  (r"This paper addresses these gaps", "RB"),
  (r"The contributions are as follows", "RB"),
  (r"The remainder of the paper is organized", "RA"),
  (r"\\caption\{Nomenclature", "R1"),
  (r"\\caption\{Acronyms", "R1"),
  (r"\\section\{System Model\}", "RA"),
  (r"\\begin\{figure\*\}\[!t\]\n\\centering\n\\input\{figures/fig_architecture|\\label\{fig:architecture\}", "R1"),
  (r"\\subsection\{Distribution Feeders\}", "R1"),
  (r"The Baran--Wu data carry no thermal", "R2"),
  (r"\\subsection\{Daily Profiles", "RA"),
  (r"\\subsection\{Aggregated EV Fleet\}", "R2"),
  (r"The model is energy-consistent in the", "R1"),
  (r"\\emph\{Terminal-energy requirement", "R2"),
  (r"\\subsection\{Two-Area Load-Frequency", "RB"),
  (r"\\section\{Control Problem", "RB"),
  (r"\\subsection\{Reward\}", "RB"),
  (r"\\subsection\{PPO Training\}", "R2"),
  (r"\\subsection\{Benchmark Controllers\}", "R2"),
  (r"\\subsection\{Evaluation Protocol", "R2"),
 ],
 "sec_results": [
  (r"\\section\{Results and Discussion\}", "RB"),
  (r"\\subsection\{Training Behavior\}", "R2"),
  (r"\\subsection\{Performance on Held-Out", "RB"),
  (r"\\subsection\{Network-Aware Reserve", "RB"),
  (r"\\subsection\{Regulation Energy", "R1"),
  (r"\\subsection\{Operation Over Consecutive", "R2"),
  (r"\\subsection\{Vehicle-Level", "R2"),
  (r"\\subsection\{Raw-Action", "R2"),
  (r"\\subsection\{Operating Behavior", "RA"),
  (r"\\subsection\{Out-of-Distribution", "R2"),
  (r"\\subsection\{Robustness", "R2"),
  (r"\\subsection\{Reward Ablation", "R2"),
  (r"\\subsection\{Battery Degradation\}", "R2"),
  (r"\\subsection\{Limitations\}", "RB"),
  (r"\\section\{Conclusion\}", "RB"),
  (r"\\section\*\{Data and Code", "RA"),
  (r"\\section\*\{Use of Artificial", "RA"),
 ],
}
for f, anchors in MAP.items():
    s = open(f"{f}.tex").read()
    missing = []
    for rx, tag in anchors:
        m = re.search(rx, s)
        if not m:
            missing.append(rx); continue
        s = s[:m.start()] + "\\revtag{%s}\n" % tag + s[m.start():]
    if missing:
        print("WARNING anchors not found in", f, missing)
    open(f"diffrev/{f}_tagged.tex", "w").write(s)
    out = subprocess.run(["latexdiff", "--math-markup=0", "--exclude-textcmd=section,subsection,caption",
                          "--exclude-safecmd=revtag", f"{BASE}/{f}.tex", f"diffrev/{f}_tagged.tex"],
                         capture_output=True, text=True).stdout
    out = re.sub(r"%DIF PREAMBLE EXTENSION.*?%DIF END PREAMBLE EXTENSION ADDED BY LATEXDIFF\n", "", out, flags=re.S)
    for k in ("\\DIFaddbeginFL","\\DIFaddendFL","\\DIFdelbeginFL","\\DIFdelendFL","\\DIFaddbegin","\\DIFaddend","\\DIFdelbegin","\\DIFdelend"):
        out = out.replace(k, "")
    out = out.replace("\\DIFaddFL","\\DIFadd").replace("\\DIFdelFL","\\DIFdel")
    for w in ("textbf","emph","textit"):
        out = re.sub(r"\\%s\{\\(DIFadd|DIFdel)\{([^{}]*)\}\}" % w, lambda m: "\\%s{\\%s{%s}}" % (m.group(1), w, m.group(2)), out)
    # deleted text is not shown: remove \DIFdel{...} groups (brace-balanced)
    def strip_del(t):
        res = []; i = 0; key = "\\DIFdel{"
        while True:
            j = t.find(key, i)
            if j < 0: res.append(t[i:]); break
            res.append(t[i:j]); k = j + len(key); depth = 1
            while k < len(t) and depth:
                if t[k] == "\\": k += 2; continue
                if t[k] == "{": depth += 1
                elif t[k] == "}": depth -= 1
                k += 1
            i = k
        return "".join(res)
    out = strip_del(out)
    out = re.sub(r"\\mbox\{%DIFAUXCMD\n\}\\hskip0pt%DIFAUXCMD\n", "", out)   # empty leftovers of deleted citations
    open(f"diffrev/{f}.tex", "w").write(out)
print("diff files written")
PY
cp access.tex diffrev/access_rev.tex
sed -i 's/\\input{sec_\(abstract\|intro_methods\|results\).tex}/\\input{diffrev\/sec_\1.tex}/' diffrev/access_rev.tex
cat > diffrev/legend.tex <<'EOT'
\noindent\fbox{\parbox{0.96\columnwidth}{\footnotesize\textbf{Markup of this highlighted copy.} Text added or changed since the submitted version is coloured by the review that prompted it: {\color{revR1}blue = Reviewer~1}, {\color{revR2}orange = Reviewer~2}, {\color{revRB}purple = both reviewers}, {\color{revRA}green = other edits by the authors}. Deleted text is not shown; the response document lists every change. Changed equations, and the tables and figures regenerated from the new experiments, are left in black.}}\par\medskip
EOT
# legend box removed at the authors' request (colour key is given in the response letter)
sed 's/\\newcommand/\\providecommand/' $BASE/results_macros.tex > diffrev/old_macros.tex
cat > diffrev/preamble_rev.tex <<'EOT'
\definecolor{revR1}{rgb}{0.00,0.35,0.80}
\definecolor{revR2}{rgb}{0.85,0.37,0.00}
\definecolor{revRB}{rgb}{0.55,0.10,0.65}
\definecolor{revRA}{rgb}{0.00,0.50,0.25}
\gdef\revcur{RA}
\newcommand{\revtag}[1]{\gdef\revcur{#1}}
\newcommand{\DIFadd}[1]{{\color{rev\revcur}#1}}
\newcommand{\DIFdel}[1]{}
EOT
sed -i "s/\\\\input{results_macros.tex}/\\\\input{results_macros.tex}\n\\\\input{diffrev\/old_macros.tex}\n\\\\input{diffrev\/preamble_rev.tex}/" diffrev/access_rev.tex
mkdir -p /tmp/msdiff_rev
for i in 1 2 3; do pdflatex -interaction=nonstopmode -output-directory=/tmp/msdiff_rev diffrev/access_rev.tex >/dev/null 2>&1 || true; done
cp /tmp/msdiff_rev/access_rev.pdf diffrev/ 2>/dev/null || echo "no pdf"
echo "errors: $(grep -c '^!' /tmp/msdiff_rev/access_rev.log)"
ls -la diffrev/access_rev.pdf
