# Environment

Validated on Windows using Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, Matplotlib 3.9.2. Core versions remain pinned in `environment/requirements.txt`. PDF comparison uses PyMuPDF; the separate audit environment used Python 3.14 with PyMuPDF 2.1. TeX builds used MiKTeX/pdfTeX and latexmk 4.88. Wolfram Language is optional for figure reproduction but required for symbolic reruns.

```console
python -m venv .venv
.venv\Scripts\python -m pip install -r environment/validation-requirements.txt
.venv\Scripts\python code/figure-reproduction/verify_data.py
.venv\Scripts\python code/figure-reproduction/run_reproduction.py
```

From `paper/`, build in this order because the two documents cross-reference each other:

```console
latexmk -pdf -synctex=1 -interaction=nonstopmode -halt-on-error manuscript.tex
latexmk -pdf -synctex=1 -interaction=nonstopmode -halt-on-error appendix.tex
latexmk -pdf -synctex=1 -interaction=nonstopmode -halt-on-error manuscript.tex
```

PDFs stay beside their sources. A first build can report missing external labels until both auxiliary files exist; the final build must have no undefined labels. Known small layout warnings are reported in the validation record. Do not treat a successful build alone as validation of numerical data.

The safe runner writes below `code/figure-reproduction/generated/`. On Windows, prefer a short checkout path; a path near the platform limit may affect auxiliary instrumentation. Keep environments and caches out of the public repository.

For an existing numerical environment without PyMuPDF, install only the core requirements there and use `run_reproduction.py --pdf-python PATH` to select an interpreter with PyMuPDF. This split-interpreter arrangement was tested; installing the combined requirements into a newly created environment was not independently tested.
