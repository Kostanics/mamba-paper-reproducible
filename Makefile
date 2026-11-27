NAME = mamba-paper

BUILD_DIR = build
FIGURES_DIR = figures
TABLES_DIR = build/tables

PDF_TARGET = $(BUILD_DIR)/$(NAME).pdf
HTML_TARGET = $(BUILD_DIR)/$(NAME).html

ifeq ($(OS), Windows_NT)
	PYTHON = python
	MKBUILD = if not exist build mkdir build
	MKFIG = if not exist figures mkdir figures
	RMDIR = if exist $(1) rmdir /s /q $(1)
	RMFILE = if exist $(1) del /f /q $(1)
else
	PYTHON = python3
	MKBUILD = mkdir -p build
	MKFIG = mkdir -p figures
	RMDIR = rm -rf $(1)
	RMFILE = rm -f $(1)
endif

.PHONY: all figures tables pdf html clean install-deps help

all: figures tables pdf html
	@echo "Build complete! Artifacts in $(BUILD_DIR)/"

figures:
	$(MKFIG)
	$(PYTHON) scripts/generate_plots.py
	$(PYTHON) scripts/generate_diagrams.py

tables:
	$(MKBUILD)
	$(PYTHON) scripts/generate_tables.py

pdf: figures tables
	$(MKBUILD)
	typst compile --root . src/paper.typ $(PDF_TARGET)
	@echo "PDF compiled to $(PDF_TARGET)"

html: figures tables
	$(MKBUILD)
	pandoc src/paper.md -s -o $(HTML_TARGET) --math-method=mathjax --citeproc --bibliography=src/bibliography.bib
	@echo "HTML compiled to $(HTML_TARGET)"

install-deps:
	$(PYTHON) -m pip install -r requirements.txt

clean:
	-$(call RMDIR,build)
	-$(call RMDIR,figures)

help:
	@echo "Available targets:"
	@echo "  make all          - Generate all code assets, build PDF and HTML"
	@echo "  make figures      - Generate empirical plots and architecture diagrams with Python"
	@echo "  make tables       - Generate benchmark tables from data"
	@echo "  make pdf          - Compile academic 2-column paper to PDF"
	@echo "  make html         - Compile paper to HTML"
	@echo "  make install-deps - Install Python requirements"
	@echo "  make clean        - Remove build and generated figure directories"
