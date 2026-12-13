#!/bin/bash
# Tracked-changes PDFs: submitted version (default ../manuscript_submitted; pass another folder as $1) vs current.
# diff/access_diff.pdf   : additions blue, deletions red strikethrough (authors' convention)
# (a soul/\hl yellow variant was tried and does not survive citations and display math inside changed blocks)
set -e
cd "$(dirname "$0")"
BASE=${1:-../manuscript_submitted}
mkdir -p diff
for f in sec_abstract sec_intro_methods sec_results; do
  latexdiff --math-markup=0 --exclude-textcmd="section,subsection,caption" \
    $BASE/$f.tex $f.tex > diff/$f.tex 2>/dev/null
  python3 - "diff/$f.tex" <<'PY'
import re,sys
p=sys.argv[1]; s=open(p).read()
s=re.sub(r"%DIF PREAMBLE EXTENSION.*?%DIF END PREAMBLE EXTENSION ADDED BY LATEXDIFF\n", "", s, flags=re.S)
for k in ("\\DIFaddbeginFL","\\DIFaddendFL","\\DIFdelbeginFL","\\DIFdelendFL","\\DIFaddbegin","\\DIFaddend","\\DIFdelbegin","\\DIFdelend"): s=s.replace(k,"")
s=s.replace("\\DIFaddFL","\\DIFadd").replace("\\DIFdelFL","\\DIFdel")
# the class's \textbf cannot take a \DIFadd/\DIFdel argument: swap the nesting
for w in ("textbf","emph","textit"):
    s=re.sub(r"\\%s\{\\(DIFadd|DIFdel)\{([^{}]*)\}\}" % w, lambda m: "\\%s{\\%s{%s}}" % (m.group(1), w, m.group(2)), s)
open(p,"w").write(s)
PY
done
for mode in diff; do
  cp access.tex diff/access_$mode.tex
  sed -i 's/\\input{sec_\(abstract\|intro_methods\|results\).tex}/\\input{diff\/sec_\1.tex}/' diff/access_$mode.tex
  if [ $mode = diff ]; then
    cat > diff/diffpreamble_$mode.tex <<'EOT'
\usepackage{ulem}\normalem
\providecommand{\DIFadd}[1]{{\color{blue}#1}}
\providecommand{\DIFdel}[1]{{\color{red}\sout{#1}}}
EOT
  else
    cat > diff/diffpreamble_$mode.tex <<'EOT'
\usepackage{ulem}\normalem
\usepackage{soul}\sethlcolor{yellow}
\providecommand{\DIFadd}[1]{\hl{#1}}
\providecommand{\DIFdel}[1]{{\color{red}\scriptsize\sout{#1}}}
EOT
  fi
  # macros of the submitted version that no longer exist are still referenced inside deleted text
  sed 's/\\newcommand/\\providecommand/' $BASE/results_macros.tex > diff/old_macros.tex
  sed -i "s/\\\\input{results_macros.tex}/\\\\input{results_macros.tex}\n\\\\input{diff\/old_macros.tex}\n\\\\input{diff\/diffpreamble_$mode.tex}/" diff/access_$mode.tex
  mkdir -p /tmp/msdiff_$mode
  for i in 1 2 3; do pdflatex -interaction=nonstopmode -output-directory=/tmp/msdiff_$mode diff/access_$mode.tex >/dev/null 2>&1 || true; done
  cp /tmp/msdiff_$mode/access_$mode.pdf diff/ 2>/dev/null || echo "no pdf for $mode"
  echo "$mode errors: $(grep -c '^!' /tmp/msdiff_$mode/access_$mode.log)"
done
ls -la diff/*.pdf
