# Mamba: Полная воспроизводимая сборка научной статьи (arXiv:2312.00752v2)

[![Build and Release Paper](https://github.com/Kostanics/mamba-paper-reproducible/actions/workflows/release.yml/badge.svg)](https://github.com/Kostanics/mamba-paper-reproducible/actions/workflows/release.yml)
[![GitHub Release](https://img.shields.io/github/v/release/Kostanics/mamba-paper-reproducible)](https://github.com/Kostanics/mamba-paper-reproducible/releases)

Репозиторий воспроизводимой сборки оригинальной научной статьи:  
**«Mamba: Linear-Time Sequence Modeling with Selective State Spaces»**  
*Albert Gu (Carnegie Mellon University), Tri Dao (Princeton University & Together AI)*  
**arXiv:2312.00752v2 [cs.LG] 31 May 2024** (36 страниц).

Проект реализован в соответствии с требованиями и структурой курса кроссплатформенной разработки (референс: [true-grue/kisport](https://github.com/true-grue/kisport)).

---

## Соответствие оригиналу 2312.00752v2.pdf

Генерируемый файл **полностью соответствует оригиналу как по содержанию, так и по оформлению**:
- **36 страниц** оригинального текста статьи и всех приложений.
- Аутентичная 1-колоночная верстка препринта arXiv с классическими шрифтами (`libertine`, `zi4`, `newtxmath`).
- Все математические формулы, теоремы, леммы и доказательства.
- Все алгоритмические листинги (Algorithm 1: S4, Algorithm 2: S6, Algorithm 1 Fused Selective Scan).
- Все 15 таблиц (результаты бенчмарков, абляции, гиперпараметры).
- Все 10 векторных фигур и диаграмм (архитектура, иерархия памяти GPU SRAM/HBM, графики масштабирования, аудио, геномика).
- Полная библиографическая база (116 источников).
- Приложения (Appendices A, B, C, D, E).

---

## Архитектура проекта

```
.
├── .github/
│   └── workflows/
│       └── release.yml          # CI/CD воркфлоу сборки статьи и релиза в GitHub Releases
├── fig/                         # Иллюстрации и векторные графики статьи
├── scripts/
│   ├── generate_plots.py        # Генерация эмпирических графиков (Matplotlib)
│   ├── generate_diagrams.py     # Генерация архитектурных диаграмм
│   └── generate_tables.py       # Экспорт таблиц
├── src/                         # Исходные тексты разделов LaTeX
│   ├── abstract.tex             # Аннотация
│   ├── intro.tex                # Раздел 1: Введение
│   ├── background.tex           # Раздел 2: State Space Models
│   ├── method.tex               # Раздел 3: Selective State Space Models
│   ├── experiments.tex          # Раздел 4: Empirical Evaluation
│   ├── discussion.tex           # Раздел 5: Discussion
│   ├── conclusion.tex           # Раздел 6: Conclusion
│   ├── synthetic.tex            # Эксперименты по синтетическим задачам
│   ├── dna.tex                  # Эксперименты по геномике (DNA)
│   ├── ablations.tex            # Абляции
│   ├── related.tex              # Обзор литературы
│   └── appendix.tex             # Приложения A, B, C, D, E
├── main.tex                     # Главный файл документа LaTeX
├── main.bbl                     # Скомпилированная библиография
├── biblio.bib                   # Исходная база BibTeX (116 цитирований)
├── Makefile                     # Управление сборкой через Make
├── requirements.txt             # Зависимости Python (matplotlib, numpy)
└── README.md
```

---

## Генерация элементов кодом во время сборки

Графики статьи синтезируются Python-скриптом во время выполнения `make figures`:
- `fig/induction.pdf` — экстраполяция длины для задачи Induction Heads.
- `fig/ssm_scan.pdf` — сравнение времени сканирования SSM vs FlashAttention-2 vs свертка.
- `fig/mamba_inference.pdf` — пропускная способность инференса на GPU A100.
- `fig/pile_2k.pdf`, `fig/pile_8k.pdf` — законы масштабирования на The Pile.
- `fig/dna_scaling.pdf`, `fig/dna_length.pdf` — масштабирование на данных генома человека HG38.
- `fig/youtubemix.pdf` — претрейнинг на аудиоданных YouTubeMix.

---

## Сборка статьи

### Команды Makefile

```bash
make figures   # Генерация графиков кодом через Python matplotlib
make pdf       # Сборка полного PDF-документа статьи (36 страниц)
make all       # Полная сборка (figures + pdf)
make clean     # Очистка временных файлов сборки
```

---

## CI/CD и релизы

В репозитории настроен автоматический пайплайн GitHub Actions:
- Запускается при каждом коммите в `main` или отправке тега версии `v*`.
- Устанавливает окружение Python и TeX Live со всеми необходимыми пакетами.
- Запускает генерацию графиков `make figures`.
- Собирает оригинальный документ `2312.00752v2.pdf` (все 36 страниц).
- Публикует собранный PDF статьи в **[GitHub Releases](https://github.com/Kostanics/mamba-paper-reproducible/releases)**.
