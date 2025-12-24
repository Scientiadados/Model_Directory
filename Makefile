.PHONY: help install test train inference clean docker-build docker-run

help: ## Mostra esta mensagem de ajuda
	@echo "Comandos disponíveis:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Instala dependências com Poetry
	poetry install

install-dev: ## Instala dependências incluindo dev
	poetry install --with dev

test: ## Executa testes
	pytest tests/ -v

test-cov: ## Executa testes com cobertura
	pytest tests/ --cov=src --cov-report=html --cov-report=term

train: ## Treina modelo (local)
	python Models/train.py --config config/local.yaml

train-prod: ## Treina modelo (produção)
	python Models/train.py --config config/prod.yaml

inference-batch: ## Executa inferência em batch (ajuste INPUT conforme necessário)
	python Models/inference.py --mode batch --input data/03-features/test.csv

inference-realtime: ## Executa inferência em tempo real (ajuste INPUT conforme necessário)
	python Models/inference.py --mode realtime --input '{"feature1": 1, "feature2": 2}'

clean: ## Limpa arquivos temporários
	find . -type d -name __pycache__ -exec rm -r {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -r {} + 2>/dev/null || true
	rm -rf .pytest_cache .coverage htmlcov dist build

docker-build: ## Constrói imagem Docker
	docker build -t ml-project .

docker-run: ## Executa container Docker (treinamento)
	docker run -v $(PWD)/data:/app/data \
	           -v $(PWD)/models:/app/models \
	           -v $(PWD)/config:/app/config \
	           ml-project

docker-compose-up: ## Inicia serviços com docker-compose
	docker-compose up

docker-compose-down: ## Para serviços do docker-compose
	docker-compose down

setup: ## Configuração inicial do projeto
	python -m venv venv
	@echo "Ambiente virtual criado. Ative com:"
	@echo "  source venv/bin/activate  # Linux/Mac"
	@echo "  venv\\Scripts\\activate  # Windows"
	@echo "Depois execute: make install"

