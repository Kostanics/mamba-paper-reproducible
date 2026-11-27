# Mamba: Reproducible Scientific Paper Build System

[![Build and Release Paper](https://github.com/Kostanics/mamba-paper-reproducible/actions/workflows/release.yml/badge.svg)](https://github.com/Kostanics/mamba-paper-reproducible/actions/workflows/release.yml)
[![GitHub Release](https://img.shields.io/github/v/release/Kostanics/mamba-paper-reproducible)](https://github.com/Kostanics/mamba-paper-reproducible/releases)

Воспроизводимый проект сборки научной статьи: **«Mamba: Linear-Time Sequence Modeling with Selective State Spaces»** (Albert Gu, Tri Dao, Carnegie Mellon University & Princeton University / Together AI, arXiv:2312.00752, декабрь 2023).

Проект вдохновлен архитектурой и принципами репозитория [true-grue/kisport](https://github.com/true-grue/kisport).

---

## Особенности проекта

- **Полная воспроизводимость через `Make`**: сборка всех графиков, диаграмм, таблиц и итогового документа одной командой `make all`.
- **Генерация контента кодом**: все графические и табличные элементы не вставлены готовыми бинарными файлами, а компилируются динамически из Python-скриптов во время сборки (`scripts/generate_plots.py`, `scripts/generate_diagrams.py`, `scripts/generate_tables.py`).
- **Все возможные типы вставок**:
  - Математические формулы непрерывных и дискретных SSM, селективных параметров, аппаратного сканирования.
  - Аналитические графики (пропускная способность инференса vs длина контекста, законы масштабирования / scaling laws, потребление памяти KV-кэша).
  - Архитектурные схемы (структура блоков Transformer vs Mamba, иерархия памяти GPU HBM $\leftrightarrow$ SRAM).
  - Сравнительные таблицы результатов на бенчмарках (LAMBADA, PIQA, HellaSwag, WinoGrande, ARC-e, ARC-c) и асимптотической сложности.
  - Алгоритмический псевдокод ядра аппаратного сканирования (Algorithm 1: Fused Selective Scan).
  - Библиографический список (BibTeX).
- **CI/CD на GitHub Actions**: автоматическая сборка при каждом пуше в ветку `main` и создании тегов, с автоматической публикацией PDF в **GitHub Releases**.

---

## Архитектура проекта

```
.
├── .github/
│   └── workflows/
│       └── release.yml          # CI/CD воркфлоу сборки и публикации релиза
├── scripts/
│   ├── generate_plots.py        # Генерация графиков (Matplotlib)
│   ├── generate_diagrams.py     # Генерация схем архитектуры и памяти
│   └── generate_tables.py       # Генерация таблиц бенчмарков (Typst/MD/CSV)
├── src/
│   ├── paper.typ                # Исходный текст статьи в Typst (2-колоночный IEEE-стиль)
│   ├── paper.md                 # Markdown-версия статьи для Pandoc
│   └── bibliography.bib         # Библиографическая база BibTeX
├── figures/                     # Каталог генерируемых векторных изображений (в gitignore)
├── build/                       # Каталог готовых артефактов (PDF, HTML, таблицы)
├── Makefile                     # Сценарий автоматизации сборки
├── requirements.txt             # Зависимости Python
└── README.md
```

---

## Сборка статьи

### Предварительные требования

1. **Python 3.10+**: `pip install -r requirements.txt`
2. **Make**: `make` (GNU Make)
3. **Typst**: `typst` (для компиляции академического 2-колоночного PDF)
4. **Pandoc** *(опционально)*: для сборки веб-версии HTML

### Команды сборки

| Команда | Описание |
| :--- | :--- |
| `make all` | Полная сборка: генерация всех графиков, схем, таблиц, сборка PDF и HTML |
| `make figures` | Генерация всех иллюстраций кодом (`figures/*.png`, `figures/*.pdf`) |
| `make tables` | Экспорт таблиц в Typst, Markdown и CSV (`build/tables/*`) |
| `make pdf` | Компиляция 2-колоночной статьи в `build/mamba-paper.pdf` |
| `make html` | Компиляция статьи в веб-версию `build/mamba-paper.html` |
| `make clean` | Очистка всех сгенерированных файлов и каталогов |

---

## CI/CD и релизы

В репозитории настроен GitHub Actions workflow [release.yml](.github/workflows/release.yml).

При пуше в ветку `main` или отправке тега версии (например, `git tag v1.0.0 && git push --tags`):
1. Разворачивается окружение Ubuntu c Python и Typst.
2. Выполняются скрипты генерации всех графиков и схем.
3. Запускается `make all`.
4. Скомпилированный PDF статьи публикуется в **GitHub Releases** и загружается в артефакты сборки.

---

## Ссылка на оригинал

- **Оригинальная статья**: [Mamba: Linear-Time Sequence Modeling with Selective State Spaces (Albert Gu, Tri Dao, arXiv:2312.00752)](https://arxiv.org/abs/2312.00752)
- **Google Scholar**: [Mamba Citations & Publications](https://scholar.google.com/scholar?q=Mamba%3A+Linear-Time+Sequence+Modeling+with+Selective+State+Spaces)
