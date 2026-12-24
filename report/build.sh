#!/bin/bash
# Build the report: ./build.sh  ->  report.pdf (IEEE format)
# Needs MATLAB and tectonic. "./build.sh text" skips MATLAB and only compiles.
set -e
cd "$(dirname "$0")"
MATLAB=${MATLAB:-/Applications/MATLAB_R2026b.app/bin/matlab}
[ "$1" = text ] || "$MATLAB" -batch make_report_inputs
tectonic main.tex
mv main.pdf report.pdf

# Local version with student numbers, only for Ninova.
[ ! -f report_ninova.tex ] || tectonic report_ninova.tex
