.PHONY: install data run test bench analyze clean

install:
	pip install -r requirements.txt

data:
	python scripts/prepare_dataset.py

run:
	python -m flask --app cloudspark.app run --host 0.0.0.0 --port 8000

test:
	python tests/test_smoke.py

bench:
	python bench/run_bench.py --dataset data/store/datasets/seed/raw.csv --format csv

analyze:
	python bench/analyze.py

clean:
	rm -rf data/store data/logs data/cloudspark.db bench/results/*.csv bench/results/*.png
