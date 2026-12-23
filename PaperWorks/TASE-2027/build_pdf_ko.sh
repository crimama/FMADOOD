#!/bin/sh
# Build main_ko.pdf (and supplementary_ko.pdf if present) with LuaLaTeX in a private temporary directory,
# replace the output PDF(s), and remove all temporary build files afterward.
set -eu
root=$(pwd)
out=$(mktemp -d "${TMPDIR:-/tmp}/latex-tase-ko.XXXXXX")
cleanup() {
    rm -rf "$out"
    rm -f "$root"/*.aux "$root"/*.bbl "$root"/*.blg "$root"/*.log \
          "$root"/*.out "$root"/*.synctex.gz "$root"/*.fls \
          "$root"/*.fdb_latexmk "$root"/*.toc "$root"/*.lof "$root"/*.lot
}
trap cleanup EXIT

latex=${LUALATEX:-lualatex}
bib=${BIBTEX:-bibtex}
flags=${LATEX_FLAGS:--interaction=nonstopmode -halt-on-error -file-line-error}
TEXINPUTS="$out:$root:${TEXINPUTS:-}"
export TEXINPUTS

run_latex() {
    if ! $latex $flags -output-directory="$out" "$1.tex" >"$out/$1.pass.out" 2>&1; then
        tail -n 40 "$out/$1.pass.out" >&2
        echo "LaTeX failed for $1.tex" >&2
        exit 1
    fi
}
run_bibtex() {
    if ! (cd "$out" && BIBINPUTS="$root:" BSTINPUTS="$root:" $bib "$1") >"$out/$1.bibtex.out" 2>&1; then
        cat "$out/$1.bibtex.out" >&2
        echo "BibTeX failed for $1" >&2
        exit 1
    fi
}

targets="main_ko"
if [ -f "$root/supplementary_ko.tex" ]; then
    targets="main_ko supplementary_ko"
fi

for name in $targets; do
    run_latex "$name"
done
for name in $targets; do
    run_bibtex "$name"
done
for pass in 1 2 3; do
    for name in $targets; do
        run_latex "$name"
    done
done
for name in $targets; do
    cp "$out/$name.pdf" ".$name.pdf.tmp"
    mv ".$name.pdf.tmp" "$name.pdf"
done
echo "Wrote $(for name in $targets; do printf '%s.pdf ' "$name"; done)"
