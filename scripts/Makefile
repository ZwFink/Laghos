PYTHON ?= python3
LAGHOS_RUNS ?= /p/vast1/fink12/weak-scale-plots/laghos/runs
LAGHOS_SUMMARY ?= $(LAGHOS_RUNS)/weak-scaling-highorder-summary.csv
LAGHOS_OUT ?= $(abspath ../weak-scaling-highorder-results)
LAGHOS_SPEEDUP_CACHE ?= $(LAGHOS_OUT)/.plot-weak-scale-speedup-horizontal-stacked-cache.pkl
LAGHOS_COMPILE_CACHE ?= $(LAGHOS_OUT)/.plot-weak-scale-compilations-per-rank-median-iqr-cache.pkl

.PHONY: all weak-scale-speedup-horizontal-stacked weak-scale-compilations-per-rank-median-iqr weak-scale-jit-overhead-faceted laghos-all laghos-runtime laghos-speedup laghos-speedup-horizontal-stacked laghos-compilations-per-rank laghos-compilations-per-rank-median-iqr laghos-jit-overhead laghos-jit-overhead-faceted clean

all: weak-scale-speedup-horizontal-stacked weak-scale-compilations-per-rank-median-iqr weak-scale-jit-overhead-faceted

weak-scale-speedup-horizontal-stacked:
	$(PYTHON) plot-weak-scale-speedup-horizontal-stacked.py --no-legend

weak-scale-compilations-per-rank-median-iqr:
	$(PYTHON) plot-weak-scale-compilations-per-rank-median-iqr.py

weak-scale-jit-overhead-faceted:
	$(PYTHON) plot-weak-scale-jit-overhead-faceted.py

laghos-all: laghos-runtime laghos-speedup laghos-speedup-horizontal-stacked laghos-compilations-per-rank laghos-compilations-per-rank-median-iqr laghos-jit-overhead laghos-jit-overhead-faceted

laghos-runtime:
	$(PYTHON) plot-weak-scale-runtime.py --input $(LAGHOS_SUMMARY) --output $(LAGHOS_OUT)/weak-scale-runtime

laghos-speedup:
	$(PYTHON) plot-weak-scale-speedup.py --input $(LAGHOS_SUMMARY) --output $(LAGHOS_OUT)/weak-scale-speedup

laghos-speedup-horizontal-stacked:
	$(PYTHON) plot-weak-scale-speedup-horizontal-stacked.py --input $(LAGHOS_SUMMARY) --output $(LAGHOS_OUT)/weak-scale-speedup-horizontal-stacked --no-legend --cache-path $(LAGHOS_SPEEDUP_CACHE)

laghos-compilations-per-rank:
	$(PYTHON) plot-weak-scale-compilations-per-rank.py --input $(LAGHOS_RUNS) --output $(LAGHOS_OUT)/weak-scale-compilations-per-rank

laghos-compilations-per-rank-median-iqr:
	$(PYTHON) plot-weak-scale-compilations-per-rank-median-iqr.py --input $(LAGHOS_RUNS) --output $(LAGHOS_OUT)/weak-scale-compilations-per-rank-median-iqr --cache-path $(LAGHOS_COMPILE_CACHE)

laghos-jit-overhead:
	$(PYTHON) plot-weak-scale-jit-overhead.py --input $(LAGHOS_RUNS) --output $(LAGHOS_OUT)/weak-scale-jit-overhead --cache both

laghos-jit-overhead-faceted:
	$(PYTHON) plot-weak-scale-jit-overhead-faceted.py --input $(LAGHOS_RUNS) --output $(LAGHOS_OUT)/weak-scale-jit-overhead-faceted

clean:
	rm -rf plots
