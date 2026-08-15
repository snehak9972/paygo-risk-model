.PHONY: install data train lift dashboard test all clean

install:
	pip install -r requirements.txt

data:
	python src/generate_data.py --n_customers 8000 --seed 42

train:
	python src/train_model.py

lift:
	python src/lift_analysis.py

test:
	pytest tests/ -v

all: data train lift test

clean:
	rm -rf outputs/*.json outputs/*.csv
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
