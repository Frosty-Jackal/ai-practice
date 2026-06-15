# latexmk configuration for the IPF paper
# Lets `latexmk -pdf main.tex` complete the full pdflatex+bibtex+pdflatex+pdflatex
# chain even when the first pdflatex pass returns a non-zero exit code due to
# undefined references (which is normal — bibtex has not run yet).

$pdf_mode      = 1;             # generate PDF directly via pdflatex
$bibtex_use    = 2;             # always run bibtex, even when .bbl is missing
$max_repeat    = 7;             # allow extra pdflatex re-runs for cross-refs
$pdflatex      = 'pdflatex -interaction=nonstopmode -file-line-error %O %S';
$warnings_as_errors = 0;        # don't fail on unresolved-ref warnings during first pass
