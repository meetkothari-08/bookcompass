.PHONY: install data experiments tradeoff galaxy notebook app test lint format all

install:            ## install the package with app + dev extras
	pip install -e ".[app,dev]"

data:               ## raw CSVs -> data/processed/*.csv.gz
	python -m bookcompass.data

experiments:        ## tune + evaluate all models -> reports/
	python -m bookcompass.experiments

tradeoff:           ## accuracy cost of the adventurousness dial -> reports/
	python -m bookcompass.experiments --tradeoff

galaxy:             ## rebuild the Book Galaxy map -> data/processed/book_map.csv.gz
	python -m bookcompass.galaxy

notebook:           ## re-execute the EDA notebook in place
	jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_and_error_analysis.ipynb

app:                ## launch the Streamlit app
	streamlit run app.py

test:
	pytest -q

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

all: data experiments tradeoff galaxy test
