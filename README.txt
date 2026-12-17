Hi! This repository is an implementation of the EPED Saarelma-Connor Adapted Pedestal Evolver (ESCAPE).

ESCAPE is a model for the tokamak pedestal and involves the Saarelma-Connor model implemented in https://doi.org/10.1088/1741-4326/ad4b3e
and paired with EPEDNN. 

This model physically targets ELMy H-mode plasmas.

This code was created by John Anthony Labbate (john.a.labbate@columbia.edu) and Andrew Oak Nelson. Enjoy!

Installation (Python 3.12 recommended)
---------------------------------------
Use Python 3.12. ESCAPE requires Python >= 3.11.
Newer Python releases may not yet be supported by juliacall/PythonCall, required for EPED1.

1. Create and activate a Python 3.12 environment, using either conda or venv.

   Option A - conda:
       conda create -n escape python=3.12
       conda activate escape

   Option B - venv (needs a Python 3.12 interpreter already installed, e.g. python3.12):
       python3.12 -m venv ~/venvs/escape
       source ~/venvs/escape/bin/activate      # Windows: ~/venvs/escape/Scripts/activate
       pip install --upgrade pip

2. Install netCDF4 if your system does not have it:
       pip install netCDF4
   With conda, you can use the conda-forge build instead (it brings in the HDF5/netCDF C libraries):
       conda install -c conda-forge netcdf4

3. Clone (with submodules) and install:
       git clone --recurse-submodules https://github.com/jlabbate15/ESCAPE.git
       cd ESCAPE
       pip install -e .                 # escape + numpy, scipy, matplotlib
       pip install -e ".[eped1]"        # also juliacall + juliapkg, for epednn_model='EPED1'
       pip install -e ".[epednn_sparc]" # also tensorflow, for epednn_model='EPED_SPARC' or 'EPED_SCOPING'
       pip install -e ".[oft]"          # also OpenFUSIONToolkit, for g-file loading in escape.helpers
       pip install -e ".[eped1,epednn_sparc,oft]" # all of the above
   If you cloned without --recurse-submodules, fetch the epednn_mit submodule with:
       git submodule update --init

4. (Optional) Use the environment in Jupyter notebooks. With the environment active, register it as a kernel:
       pip install ipykernel
       python -m ipykernel install --user --name escape --display-name "Python (escape)"
   Then open a notebook (Jupyter Lab/Notebook or VS Code) and choose the "Python (escape)" kernel
   (Kernel > Change Kernel, or the kernel picker in the top right of VS Code).
   To remove the kernel later:
       jupyter kernelspec uninstall escape

EPED1 needs no further setup: the first ESCAPE run with epednn_model='EPED1' downloads
Julia (if needed), EPEDNN.jl and its Julia dependencies automatically (a few minutes,
once per environment).

EPEDNN models
-------------
Choose the model with epednn_model:
- 'EPED1'        - EPED1 neural network from EPEDNN.jl (Julia, through juliacall). Needs the [eped1] extra.
- 'EPED_SPARC'   - EPED neural network trained for SPARC, from epednn_mit (TensorFlow). Needs the
                   [epednn_sparc] extra.
- 'EPED_SCOPING' - EPED neural network for scoping studies, from epednn_mit (TensorFlow). Needs the
                   [epednn_sparc] extra.
The two epednn_mit models (code and pre-trained weights) come from the git submodule at
dependencies/epednn_mit (https://github.com/aaronkho/epednn_mit), not from pip. The submodule
follows that repository's 'scoping_model' branch, because the scoping model is not yet on its main
branch; the SPARC model is on both. The weights are in
    dependencies/epednn_mit/src/epednn_mit/models/sparc/epednn_mit_sparc_*.pkl
    dependencies/epednn_mit/src/epednn_mit/models/scoping/epednn_mit_scoping_*.pkl
To update the submodule to the latest commit on that branch:
    git submodule update --init --remote dependencies/epednn_mit

Only editable (-e) installs are supported: ESCAPE finds dependencies/epednn_mit
relative to its source files. Then import with, e.g.:
    from escape.ESCAPE.ESCAPE_solve import ESCAPE_solve

Install separately when needed:
- OpenFUSIONToolkit              - g-file loading in escape.helpers (or use the [oft] extra above;
                                   PyPI wheels exist for macOS arm64/x86_64 and Linux)
- omfit-classes, uncertainties   - profile loading in escape.helpers
