# The environment of the stored results: Python 3.13 with the locked packages, a C compiler, Graphviz and Octave.
#
#   docker build -t dwt-hdphmm .
#   docker run --rm dwt-hdphmm                                      # recompute a sample of every stored result and compare
#   docker run --rm dwt-hdphmm python -m pytest python/tests -q     # the Python tests
#   docker run --rm dwt-hdphmm octave --no-gui --eval "cd matlab; setup_paths; exit(~run_all_tests())"
#   docker run --rm -v "$PWD/results:/work/results" dwt-hdphmm python python/scripts/reproduce.py all
FROM python:3.13-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev git graphviz octave \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /work
COPY python/requirements-lock.txt python/requirements-lock.txt
RUN python -m pip install --no-cache-dir -r python/requirements-lock.txt
COPY . .
ENV PYTHONPATH=/work/python PYTHONUNBUFFERED=1
CMD ["python", "python/scripts/reproduce.py", "check"]
