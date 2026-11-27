ORIGINAL_NAME = 2312.00752v2
GOST_NAME = mamba-gost

BUILD_DIR = build
FIG_DIR = fig
SRC_DIR = src

ORIGINAL_TARGET = $(BUILD_DIR)/$(ORIGINAL_NAME).pdf
GOST_TARGET = $(BUILD_DIR)/$(GOST_NAME).pdf

ifeq ($(OS), Windows_NT)
	PYTHON = python
	MKBUILD = if not exist build mkdir build
	RMDIR = if exist $(1) rmdir /s /q $(1)
	CP = copy /Y
	LATEXMK = latexmk -pdf -interaction=nonstopmode -synctex=1 -outdir=$(BUILD_DIR)
	TYPST = typst compile --root .
else
	PYTHON = python3
	MKBUILD = mkdir -p build
	RMDIR = rm -rf $(1)
	CP = cp -f
	LATEXMK = latexmk -pdf -interaction=nonstopmode -synctex=1 -outdir=$(BUILD_DIR)
	TYPST = typst compile --root .
endif

.PHONY: all figures original gost clean install-deps help

all: figures original gost
	@echo "=========================================================="
	@echo "Build successful! Generated artifacts:"
	@echo "  1) Original paper (arXiv): $(ORIGINAL_TARGET)"
	@echo "  2) GOST 7.32-2017 report:  $(GOST_TARGET)"
	@echo "=========================================================="

figures:
	$(PYTHON) scripts/generate_plots.py

# Сборка 1: Полное соответствие оригинальной статье (arXiv:2312.00752v2, 36 страниц)
original: figures
	$(MKBUILD)
	-$(LATEXMK) main.tex
	-$(CP) $(BUILD_DIR)\main.pdf $(ORIGINAL_TARGET) 2>nul || $(CP) $(BUILD_DIR)/main.pdf $(ORIGINAL_TARGET)

# Сборка 2: Статья, оформленная по ГОСТ 7.32-2017
gost: figures
	$(MKBUILD)
	$(TYPST) src/paper_gost.typ $(GOST_TARGET)

clean:
	-$(call RMDIR,build)

install-deps:
	$(PYTHON) -m pip install -r requirements.txt

help:
	@echo "Available make targets:"
	@echo "  make all       - Build BOTH versions (1: Original arXiv paper, 2: GOST 7.32-2017 report)"
	@echo "  make original  - Build 1) Full original paper (36 pages, arXiv style)"
	@echo "  make gost      - Build 2) Paper formatted according to GOST 7.32-2017"
	@echo "  make figures   - Generate all empirical plots and figures dynamically via Python"
	@echo "  make clean     - Clean build directory"
