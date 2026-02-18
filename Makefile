PY ?= python
SHELL := /bin/bash
CONFIG ?= configs/full.yaml

.PHONY: setup data train eval report all clean

setup:
	$(PY) -m pip install -r requirements.txt

data:
	PYTHONPATH=src $(PY) -m wikiqa_hybrid.cli_data --config $(CONFIG)

train: data
	PYTHONPATH=src $(PY) -m wikiqa_hybrid.cli_train --config $(CONFIG)

eval: data
	PYTHONPATH=src $(PY) -m wikiqa_hybrid.cli_eval --config $(CONFIG)

report: eval
	PYTHONPATH=src $(PY) -m wikiqa_hybrid.cli_report --config $(CONFIG)

all: data train eval report

clean:
	rm -rf artifacts data/processed data/interim
