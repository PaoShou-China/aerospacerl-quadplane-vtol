# manuscript/

Self-contained LaTeX project for the TAES submission. This directory must compile on its own.

```text
manuscript/
├── main.tex
├── references.bib
├── IEEEtaes.cls
├── main.pdf
├── images/
│   ├── authors/      # Author photographs for the biography environment
│   └── figures/      # Manuscript figures
├── tables/           # Reusable table snippets (example: ablation_table.tex)
├── supplementary/    # Supplemental derivations and additional experiments
└── submission/       # Cover letter, response to reviewers, submission checklist
```

## Compilation

```bash
cd manuscript
latexmk -pdf main.tex
```

Single-pass alternative (run in this order):

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The document uses `\bibliographystyle{IEEEtran}` with `references.bib`, so `bibtex` is required; `biber` is not used.

Compilation writes `main.pdf` in this directory; auxiliary files (`*.aux`, `*.log`, `*.out`, `*.bbl`, `*.fls`, `*.synctex`) are generated and excluded by the repository `.gitignore`. No separate `build/` directory is used by default.

## Path rules

- `\graphicspath{{images/figures/}{images/authors/}}`.
- `\includegraphics` uses graphic names only (for example `1.png` or `Donghe.jpg`); paths are resolved through `\graphicspath`, so files must stay in `images/figures/` or `images/authors/`.
- Do not move research management documents or experiment scripts into this directory.

## Status

The manuscript is a working draft: placeholder text is marked `XXX`, and unverified items are marked `[TO VERIFY]`. Do not treat either marker as final content.
