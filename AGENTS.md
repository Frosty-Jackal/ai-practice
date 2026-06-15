# AGENTS.md

Guide for AI agents (and future contributors) working in this repository.

## Project

This is the LaTeX source for **"IPF: Intelligent Pig Farm — Pig Health
Monitoring in Complex Environments"**, a course report for the Sichuan
University *Artificial Intelligence Practice 2026* course, typeset in the
ICML 2025 paper template. The paper documents a YOLOv8-based detector
(DACN-YOLO), two lightweight blocks (SPHead, FLConv), an acoustic-visual
cough detection pipeline, and an AHP-based multimodal health-evaluation
layer, with a three-layer farm/edge/web prototype.

Authors are pinned in `main.tex` — **do not change them** without
explicit user confirmation:
- Youwei Yv, Qiyou Wu, Rui Hou (equal contribution)
- Corresponding: Xuefeng Zhang, Junjie Hu

## Build

```bash
latexmk -pdf main.tex          # one-shot full build (recommended)
latexmk -C                     # clean intermediate files (keeps .pdf)
```

The repo ships a `.latexmkrc` that forces `bibtex` to run on every fresh
build (`$bibtex_use = 2`) and tolerates the non-zero pdflatex exit code
of the first pass (`$warnings_as_errors = 0`). Without these settings,
`latexmk` will return exit code 12 with "Latex failed to resolve 41
citations" on a clean checkout — that's a misleading error; the real
problem is the missing `.bbl`.

Fallback manual chain:
```bash
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Verify the build:
```bash
pdfinfo main.pdf | grep Pages           # target: 13
grep -c '^!' main.log                   # target: 0
grep -c 'undefined' main.log            # target: 0
```

## Source Layout

Top-level `*.tex` files are concatenated by `main.tex` in this order:

| File | Section | Notes |
|---|---|---|
| `main.tex` | document scaffold | title, authors, keywords, `\input{}` list, packages |
| `00_abstract.tex` | Abstract | ~250 words, must mirror headline numbers in §5 |
| `01_introduction.tex` | §1 Introduction | background, limitations, 5-item contribution list |
| `02_related_work.tex` | §2 Related Work | CV pig ID, behavior, disease, lightweight + multimodal |
| `03_method.tex` | §3 Method | **largest section** — DACN-YOLO / SPHead+FLConv / cough / AHP |
| `04_system.tex` | §4 System Architecture | three-layer deployment + per-pig pipeline |
| `05_experiments.tex` | §5 Experiments | dataset, impl details, main table, ablation, qualitative |
| `06_conclusion.tex` | §6 Conclusion | recap + future work |
| `07_backmatter.tex` | unnumbered | Accessibility / Software & Data / Acknowledgements / Impact |
| `appendix.tex` | Appendix A/B/C | AHP matrices, extra training curves, UI screenshots |

The `\appendix` block lives **after** `\bibliography{}` in `main.tex`,
which is the standard ICML pattern.

Old template stubs `01_electronic_submission.tex`,
`02_format_of_paper.tex`, `03_backmatter.tex` have been removed in
favor of the section-named files above.

## Assets

- `figures/` — all figures referenced by `\includegraphics{}`.
  `\graphicspath{{figures/}}` is set in `main.tex`, so figures are
  referenced by filename only.
- `figures/train2_*.{png,jpg}` — training outputs copied from
  `material/code/train2/`. These reproduce the best-performing run
  (custom pig dataset, includes the `channel` class).
- `figures/train_baseline_*.png` — COCO128 baseline run, used in
  Appendix B for comparison.
- `figures/{system_arch,app_demo,dataset_overview,wiou_loss,results_table,training_curves_grid}.png`
  — extracted from the project presentation deck via
  `pdftoppm -r 200 "material/人工智能实践——*.pdf" figures/slide -f N -l N`
  and then renamed by semantic content.

## Bibliography

`example_paper.bib` was rebuilt from scratch — the 8 ICML sample
references (`langley00`, `mitchell80`, etc.) are gone. Current entries
group into: YOLO family, IoU losses, attention / deformable conv,
lightweight networks, audio features (CQT, MFCC, HOG), classical ML,
AHP, pig identification/behavior/health, and industry/ASF context.
Add new entries at the bottom of the matching `% ---------- ... ----------`
block.

## Material Folder

`material/` is **read-only reference material** provided by the course
team and is excluded from version control via `.gitignore`. It contains:
- `人工智能实践——面向复杂环境的的猪只健康监测平台.pdf` (19-page
  presentation deck, the canonical source for figures, results, and
  system description)
- `申报书.pdf` (20-page project proposal, the canonical source for the
  literature review and the four research sub-tasks)
- `code/train{,2,4,6}/` (YOLOv8 training outputs; `train2/` is the
  reference run, `train6/` is an empty failed run — do not cite)

When extending the paper, treat these as the authoritative ground
truth and pull numbers/figures from them — do not invent values.

## Conventions

- **Language**: English throughout. Chinese terms from the source
  materials are translated; Chinese policy documents are cited with
  romanized titles plus a `note =` field giving the original.
- **Model naming**: the detector is **DACN-YOLO**, the end-to-end
  system is **IPF**. Stay consistent across sections.
- **Numbers**: every quantitative claim in prose should match
  Table 1 in `05_experiments.tex` (the main comparison) or the
  proposal/presentation source. Do not round inconsistently.
- **Placeholders**: AHP weights in Appendix A are illustrative and
  explicitly marked "TBD by expert panel survey". The acoustic-visual
  cough detection branch has no empirical numbers yet — describe
  architecture only; empirical results live in §6 Future Work.
- **Live demo URL**: a previous deployment at `server.57u.tech:48600`
  has been decommissioned. Do **not** reintroduce any URL into the
  paper; describe the system as a prototype rig validated in-house.

## Common Pitfalls

1. **`\theHalgorithm` redefinition.** `main.tex` declares this with
   `\providecommand` because `\usepackage{algorithm}` also defines it.
   If you switch to `\newcommand`, the build will fail with
   "Command \theHalgorithm already defined."
2. **First `latexmk` pass exits non-zero on a clean checkout.** That's
   the missing-`.bbl` issue described above; the included `.latexmkrc`
   is what makes the standard `latexmk -pdf main.tex` workflow succeed.
3. **`material/` is gitignored.** Anything you generate from it that
   you want under version control must be copied into `figures/` or
   into the repo root first.
4. **PDFs are gitignored** (`*.pdf` in `.gitignore`). `main.pdf` is a
   build artifact, not a source file.
