export max_print_line ?= 10000
export TEXMFVAR ?= /tmp/texmf-var
export TEXMFCACHE ?= /tmp/texmf-cache
export XDG_CACHE_HOME ?= /tmp/cache

# IEEE T-ASE (IEEEtran.cls, IEEEtran.bst and IEEEabrv.bib are bundled).
PDFLATEX ?= pdflatex
LUALATEX ?= lualatex
BIBTEX ?= bibtex
LATEX_FLAGS ?= -interaction=nonstopmode -halt-on-error -file-line-error
export PDFLATEX LUALATEX BIBTEX LATEX_FLAGS

SOURCES := main.tex $(wildcard supplementary.tex) preamble.tex main.bib $(wildcard sec/*.tex) $(wildcard tables/*.tex)
SOURCES_KO := main_ko.tex $(wildcard supplementary_ko.tex) preamble_ko.tex main.bib $(wildcard sec_ko/*.tex) $(wildcard tables_ko/*.tex)

.PHONY: all ko clean check-encoding

all:
	python3 scripts/check_encoding.py $(SOURCES)
	sh build_pdf.sh

# Korean version (LuaLaTeX): main_ko.pdf and supplementary_ko.pdf
ko:
	python3 scripts/check_encoding.py $(SOURCES_KO)
	sh build_pdf_ko.sh

check-encoding:
	python3 scripts/check_encoding.py $(SOURCES)

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.synctex.gz *.fls *.fdb_latexmk *.toc *.lof *.lot
