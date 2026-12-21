"""Prints fedai's run-time dependencies, read from its pyproject.toml, one per line, for `pip install -r`.

Left out: fedai itself (installed editable from its clone), torch and torchvision (they come from the cluster's
PyTorch module on Roihu and from the LAIF container on Lumi, and pip must not replace them), and the notebook
servers (only needed to edit fedai's notebooks).

    python requirements.py /path/to/fedai/pyproject.toml > requirements.txt
"""
import re, sys, tomllib

SKIP = {'fedai', 'torch', 'torchvision', 'notebook', 'jupyterlab'}
deps = tomllib.load(open(sys.argv[1], 'rb'))['project']['dependencies']
for d in deps:
    if re.split(r'[\s<>=!~\[;@]', d)[0].lower() not in SKIP:
        print(d)
