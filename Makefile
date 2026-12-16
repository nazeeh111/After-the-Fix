PYTHON ?= python3
OUT ?= work/reproduction
BUNDLE ?=
BUNDLE_ARG = $(if $(BUNDLE),--bundle "$(BUNDLE)",)

.PHONY: quick test verify verify-extras replay replay-all sizing analyze diagnostics figures paper smoke data extra-tables exhibits reproduce replay-extras

quick:
	"$(PYTHON)" scripts/compare.py

data:
	"$(PYTHON)" scripts/check_data.py --out "$(OUT)/inventory.csv"
	cmp results/inventory.csv "$(OUT)/inventory.csv"

test:
	"$(PYTHON)" -m unittest discover -s tests -v
	"$(PYTHON)" tests/check_lock.py

verify:
	"$(PYTHON)" -m aft.verify pilot
	"$(PYTHON)" -m aft.verify confirm

verify-extras:
	"$(PYTHON)" -m aft.verify_replication
	"$(PYTHON)" -m extension.verify --root results/qwen
	"$(PYTHON)" -m aft.matched replay
	"$(PYTHON)" -m aft.streams verify

replay-extras:
	"$(PYTHON)" -m aft.replicate replay --task add --seed 5001
	"$(PYTHON)" -m aft.replicate replay --task route --seed 6001
	"$(PYTHON)" -m aft.matched replay
	"$(PYTHON)" -m extension.verify --root results/qwen --retrain-first
	"$(PYTHON)" -m aft.streams replay --task add --seed 1001
	"$(PYTHON)" -m aft.streams replay --task route --seed 2001

replay:
	"$(PYTHON)" -m aft.replay

replay-all:
	"$(PYTHON)" -m aft.replay results/confirm/add/* results/confirm/route/*

sizing:
	"$(PYTHON)" -m aft.sizing --out "$(OUT)/lock.json"
	cmp results/lock.json "$(OUT)/lock.json"

analyze:
	"$(PYTHON)" -m aft.analyze --out "$(OUT)/tables"
	cmp results/tables/repairs.csv "$(OUT)/tables/repairs.csv"
	cmp results/tables/contrasts.csv "$(OUT)/tables/contrasts.csv"

diagnostics: analyze
	"$(PYTHON)" -m aft.exact --out "$(OUT)/tables"
	"$(PYTHON)" -m aft.diagnostics --out "$(OUT)/tables"
	"$(PYTHON)" -m aft.caps --out "$(OUT)/tables"
	diff -r results/tables "$(OUT)/tables"

figures: analyze
	"$(PYTHON)" -m aft.figures --tables "$(OUT)/tables" --out "$(OUT)/figures"

extra-tables:
	"$(PYTHON)" scripts/rebuild_extras.py --out "$(OUT)"

exhibits: diagnostics extra-tables
	"$(PYTHON)" scripts/exhibits.py --tables "$(OUT)/tables" --out "$(OUT)/numbers.tex"
	"$(PYTHON)" scripts/supplement.py --results "$(OUT)" --out "$(OUT)/supplement.tex"
	cmp paper/numbers.tex "$(OUT)/numbers.tex"
	cmp paper/supplement.tex "$(OUT)/supplement.tex"

reproduce: quick data test sizing replay exhibits figures
	diff -r paper/figures "$(OUT)/figures"

paper:
	"$(PYTHON)" scripts/build.py $(BUNDLE_ARG)

smoke:
	"$(PYTHON)" -m aft.run smoke --out "$(OUT)/smoke"
	"$(PYTHON)" -m aft.verify smoke --root "$(OUT)/smoke"
