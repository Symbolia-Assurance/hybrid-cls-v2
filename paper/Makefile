# Makefile for Hybrid CLS-v2 Technical Paper (arXiv-ready LaTeX)

TEX      := paper.tex
BIB      := references.bib
PDF      := paper.pdf
PDFLATEX := $(shell command -v pdflatex 2>/dev/null)
BIBTEX   := $(shell command -v bibtex 2>/dev/null)

.PHONY: all pdf check clean distclean

all: pdf

pdf: $(TEX) $(BIB)
ifeq ($(strip $(PDFLATEX)),)
	@echo "ERROR: pdflatex not found in PATH."
	@echo "Install TeX Live (e.g., 'brew install --cask mactex-no-gui' or 'apt install texlive-latex-extra texlive-science') and re-run 'make pdf'."
	@exit 1
endif
ifeq ($(strip $(BIBTEX)),)
	@echo "ERROR: bibtex not found in PATH."
	@echo "Install TeX Live bibtex tools and re-run 'make pdf'."
	@exit 1
endif
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TEX)
	$(BIBTEX) paper
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TEX)
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TEX)
	@echo "Built $(PDF) successfully."

check: $(TEX) $(BIB)
	@python3 -c 'import re, sys; tex = open("$(TEX)").read(); bib = open("$(BIB)").read(); \
		opens = re.findall(r"\\begin\{([^}]+)\}", tex); closes = re.findall(r"\\end\{([^}]+)\}", tex); \
		assert opens == closes or sorted(opens) == sorted(closes), f"Unbalanced envs: {len(opens)} vs {len(closes)}"; \
		cites = {k.strip() for m in re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex) for k in m.split(",")}; \
		entries = set(re.findall(r"@\w+\{([^,\s]+),", bib)); \
		missing = sorted(cites - entries); \
		assert not missing, f"Missing BibTeX keys: {missing}"; \
		print(f"PASS: {len(opens)} balanced LaTeX environments, {len(cites)}/{len(entries)} BibTeX citations resolved.")'

clean:
	rm -f paper.aux paper.bbl paper.blg paper.log paper.out paper.toc paper.lof paper.lot paper.fls paper.fdb_latexmk

distclean: clean
	rm -f $(PDF)
