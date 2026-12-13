#!/bin/bash
# Build the manuscript from the generated tables, macros and figures of the repository.
set -e
cd "$(dirname "$0")"
cp ../results/tex/table_*.tex . && cp ../results/tex/macros.tex results_macros.tex && cp ../results/tex/verify_macros.tex verify_macros.tex 2>/dev/null || true
mkdir -p figures && cp ../figures/*.pdf figures/
pdflatex -interaction=nonstopmode -output-directory=/tmp/msbuild_aux access.tex >/dev/null 2>&1 || true
mkdir -p /tmp/msbuild_aux
for i in 1 2 3; do pdflatex -interaction=nonstopmode -output-directory=/tmp/msbuild_aux access.tex >/dev/null || true; done
cp /tmp/msbuild_aux/access.pdf access.pdf; cp /tmp/msbuild_aux/access.log access.log; cp /tmp/msbuild_aux/access.aux access.aux
for f in supplementary response_to_reviewers cover_letter; do
  for i in 1 2; do pdflatex -interaction=nonstopmode -output-directory=/tmp/msbuild_aux $f.tex >/dev/null || true; done
  cp /tmp/msbuild_aux/$f.pdf $f.pdf; cp /tmp/msbuild_aux/$f.log $f.log
done
echo "errors: access $(grep -c '^!' access.log) supplementary $(grep -c '^!' supplementary.log) response $(grep -c '^!' response_to_reviewers.log) cover $(grep -c '^!' cover_letter.log)"
grep -c "LaTeX Warning: Reference" access.log || true
