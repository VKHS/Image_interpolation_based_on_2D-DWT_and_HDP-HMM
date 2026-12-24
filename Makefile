# Shortcuts for the commands of docs/07 and docs/19.  PYTHON=python3.13 make check

PYTHON ?= python

.PHONY: help install lock test matlab check files figures all docker

help:           ## this list
	@grep -E '^[a-z]+: .*##' $(MAKEFILE_LIST) | sed -E 's/:[^#]*## /\t/' | expand -t 12

install:        ## the package with everything for experiments and tests
	$(PYTHON) -m pip install -e "python[experiments]"

lock:           ## the exact package versions behind the stored results
	$(PYTHON) -m pip install -r python/requirements-lock.txt

test:           ## Python tests
	$(PYTHON) -m pytest python/tests -q

matlab:         ## MATLAB tests under Octave
	octave --no-gui --eval "cd matlab; setup_paths; exit(~run_all_tests())"

check:          ## recompute a random sample of every stored result and compare (SEED=5 for another one)
	$(PYTHON) python/scripts/reproduce.py check --seed $(or $(SEED),0)

files:          ## checksums of the stored files
	$(PYTHON) python/scripts/reproduce.py files

figures:        ## every figure and table from the stored results
	$(PYTHON) python/scripts/reproduce.py figures

all:            ## every experiment from scratch (hours)
	$(PYTHON) python/scripts/reproduce.py all

docker:         ## the environment as a container, and the check inside it
	docker build -t dwt-hdphmm . && docker run --rm dwt-hdphmm
