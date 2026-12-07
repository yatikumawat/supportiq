.PHONY: install data train-ml train-dl train eval-rag test lint run docker
install:
	pip install -r requirements-dev.txt
data:
	python -m supportiq.data.generate
train-ml:
	python -m supportiq.ml.train
train-dl:
	python -m supportiq.dl.train
train: data train-ml train-dl
eval-rag:
	python -m supportiq.rag.evaluate
test:
	python -m pytest -q
lint:
	ruff check .
run:
	uvicorn supportiq.api.main:app --reload
docker:
	docker build -t supportiq . && docker run -p 8000:8000 supportiq
