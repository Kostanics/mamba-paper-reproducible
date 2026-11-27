NAME = 2312.00752v2

BUILD_DIR = build
FIG_DIR = fig
SRC_DIR = src

PDF_TARGET = $(BUILD_DIR)/$(NAME).pdf

ifeq ($(OS), Windows_NT)
	PYTHON = python
	MKBUILD = if not exist build mkdir build
	RMDIR = if exist $(1) rmdir /s /q $(1)
	CP = copy /Y
else
	PYTHON = python3
	MKBUILD = mkdir -p build
	RMDIR = rm -rf $(1)
	CP = cp -f
endif

.PHONY: all figures pdf typst html clean install-deps help

all: figures pdf
	@echo "Build complete! Target generated: $(PDF_TARGET)"

figures:
	$(PYTHON) scripts/generate_plots.py

pdf: figures
	$(MKBUILD)
	@if command -v latexmk >/dev/null 2>&1; then \
		echo "Compiling via latexmk..."; \
		latexmk -pdf -interaction=nonstopmode -synctex=1 -outdir=$(BUILD_DIR) main.tex; \
		$(CP) $(BUILD_DIR)/main.pdf $(PDF_TARGET); \
	elif command -v pdflatex >/dev/null 2>&1; then \
		echo "Compiling via pdflatex..."; \
		pdflatex -interaction=nonstopmode -output-directory=$(BUILD_DIR) main.tex; \
		$(CP) $(BUILD_DIR)/main.pdf $(PDF_TARGET); \
	elif command -v typst >/dev/null 2>&1; then \
		echo "Compiling via typst..."; \
		typst compile --root . src/paper.typ $(PDF_TARGET); \
	else \
		echo "Neither latexmk, pdflatex, nor typst found. Please install a TeX distribution or Typst."; \
	fi

typst: figures
	$(MKBUILD)
	typst compile --root . src/paper.typ $(PDF_TARGET)

html:
	$(MKBUILD)
	pandoc src/paper.md -s -o $(BUILD_DIR)/mamba-paper.html --mathjax --citeproc --bibliography=src/bibliography.bib

install-deps:
	$(PYTHON) -m pip install -r requirements.txt

clean:
	-$(call RMDIR,build)

help:
	@echo "Available targets:"
	@echo "  make all          - Generate all figures and compile full 36-page paper PDF"
	@echo "  make figures      - Generate empirical plots dynamically via Python matplotlib"
	@echo "  make pdf          - Compile LaTeX document (2312.00752v2.pdf) via latexmk/pdflatex"
	@echo "  make typst        - Compile standalone 2-column paper preview via Typst"
	@echo "  make html         - Compile paper to HTML via Pandoc"
	@echo "  make clean        - Remove build artifacts"
