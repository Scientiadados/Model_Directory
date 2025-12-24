# ML Project Directory Structure

Estrutura organizada para projetos de Machine Learning com separação clara de responsabilidades, configuração flexível e pipelines modulares.

## 📁 Estrutura do Projeto

```
model_directory/
├── app/               # Camada de aplicação - ponto de entrada principal
│   ├── main.py       # Classe principal: MLApplication
│   └── example_usage.py  # Exemplos de uso programático
│
├── config/              # Arquivos de configuração
│   ├── local.yaml      # Configuração para desenvolvimento
│   └── prod.yaml       # Configuração para produção
│
├── data/               # Gerenciamento do ciclo de vida dos dados
│   ├── 01-raw/        # Dados brutos da fonte
│   ├── 02-preprocessed/  # Datasets limpos
│   ├── 03-features/   # Features engenheiradas
│   └── 04-predictions/  # Saídas do modelo
│
├── Models/           # Scripts CLI (consumem a camada app/)
│   ├── train.py     # Orquestra o pipeline completo de treinamento
│   └── inference.py # Executa predições em batch ou tempo real
│
├── notebooks/        # Apenas para exploração
│   └── (EDA e análise - NÃO lógica de produção)
│
├── src/             # Código core e pipelines ML (módulos reutilizáveis)
│   ├── pipelines/    # Pipelines de produção (reutilizáveis e testáveis)
│   │   ├── feature_eng_pipeline.py   # Pipeline de feature engineering
│   │   ├── training_pipeline.py      # Pipeline completo de treinamento
│   │   └── inference_pipeline.py    # Pipeline de inferência (batch/streaming)
│   └── utils/        # Utilitários compartilhados
│       ├── config.py # Carregador de configuração
│       └── logger.py # Sistema de logging
│
├── tests/           # Testes automatizados
│   ├── test_app.py
│   ├── test_config_loader.py
│   └── test_pipelines.py
│
├── models/          # Modelos treinados salvos (criado automaticamente)
├── logs/            # Arquivos de log (criado automaticamente)
│
├── .github/         # Configurações do GitHub
│   └── workflows/   # GitHub Actions workflows
│       └── ci.yml   # Pipeline de CI/CD
│
├── scripts/         # Scripts auxiliares
│   ├── generate-requirements.sh    # Gera requirements.txt do Poetry
│   ├── generate-requirements.ps1   # Gera requirements.txt (PowerShell)
│   ├── publish-to-github.sh        # Script de ajuda para publicação
│   └── publish-to-github.ps1       # Script de ajuda (PowerShell)
│
├── Dockerfile       # Containerização
├── docker-compose.yml
├── .dockerignore    # Arquivos ignorados no build Docker
├── .gitignore       # Arquivos ignorados pelo Git
├── pyproject.toml   # Configuração Poetry e dependências
├── poetry.lock      # Lock file de dependências (gerado automaticamente)
├── env.example      # Exemplo de variáveis de ambiente
└── Makefile         # Comandos úteis
```

## 🚀 Início Rápido

### 1. Instalação

**Opção A: Usando Poetry (Recomendado)**

```bash
# Instalar Poetry (se ainda não tiver)
curl -sSL https://install.python-poetry.org | python3 -
# ou no Windows:
# (Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | python -

# Instalar dependências
poetry install

# Ativar ambiente virtual do Poetry
poetry shell

# Ou executar comandos dentro do ambiente Poetry
poetry run python Models/train.py --config config/local.yaml
```

**Opção B: Usando pip (alternativa)**

```bash
# Criar ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Instalar Poetry e usar para instalar dependências
pip install poetry
poetry install
```

### 2. Configuração

Copie o arquivo de exemplo de ambiente:
```bash
cp env.example .env
```

Edite os arquivos de configuração em `config/` conforme necessário:
- `config/local.yaml` - para desenvolvimento
- `config/prod.yaml` - para produção

### 3. Treinamento

```bash
# Treinar modelo com configuração local
python Models/train.py --config config/local.yaml

# Treinar modelo com configuração de produção
python Models/train.py --config config/prod.yaml

# Ou usando Poetry
poetry run python Models/train.py --config config/local.yaml
```

### 4. Inferência

```bash
# Inferência em batch
python Models/inference.py \
    --mode batch \
    --input data/03-features/test.csv \
    --output data/04-predictions/predictions.csv

# Inferência em tempo real
python Models/inference.py \
    --mode realtime \
    --input '{"feature1": 1, "feature2": 2}'

# Ou usando Poetry
poetry run python Models/inference.py --mode batch --input data/03-features/test.csv
```

## 🐳 Docker

### Build da imagem

```bash
docker build -t ml-project .
```

### Executar com Docker Compose

```bash
# Treinar modelo
docker-compose up ml-training

# Executar inferência
docker-compose up ml-inference
```

### Executar container individual

```bash
# Treinamento
docker run -v $(pwd)/data:/app/data \
           -v $(pwd)/models:/app/models \
           -v $(pwd)/config:/app/config \
           ml-project \
           python Models/train.py --config config/local.yaml
```

## 🧪 Testes

Execute os testes automatizados:

```bash
# Todos os testes
poetry run pytest tests/ -v

# Com cobertura
poetry run pytest tests/ --cov=src --cov-report=html --cov-report=term

# Teste específico
poetry run pytest tests/test_pipelines.py -v

# Ou usando Make
make test
make test-cov
```

**Testes disponíveis:**
- `test_app.py` - Testes da camada de aplicação (MLApplication)
- `test_config_loader.py` - Testes do carregador de configuração
- `test_pipelines.py` - Testes dos pipelines de produção

## 📝 Configuração

### Arquivos de Configuração (YAML)

Os arquivos em `config/` separam parâmetros do código:

- **local.yaml**: Configuração para desenvolvimento (debug ativado, logs detalhados)
- **prod.yaml**: Configuração para produção (otimizada, logs mínimos)

Principais seções:
- `data`: Caminhos dos diretórios de dados
- `model`: Configuração do modelo (nome, seed, splits)
- `training`: Parâmetros de treinamento (batch size, epochs, learning rate)
- `logging`: Configuração de logs
- `features`: Configuração de engenharia de features

### Variáveis de Ambiente

Copie `env.example` para `.env` e configure conforme necessário. As variáveis podem sobrescrever valores dos arquivos YAML.

## 🔧 Estrutura Modular

### Camada de Aplicação (`app/`)

A pasta `app/` contém a camada de aplicação principal que orquestra todas as operações:

- **`MLApplication`**: Classe principal que fornece interface unificada para treinamento e inferência

**Uso Programático:**
```python
from app.main import MLApplication

# Inicializar aplicação
app = MLApplication(config_path="config/local.yaml")

# Treinar modelo
model_path = app.train()

# Executar inferência
result = app.predict_batch("data/03-features/test.csv", "output.csv")
prediction = app.predict_realtime({"feature1": 1.0, "feature2": 2.0})
```

Veja `app/example_usage.py` para mais exemplos.

### Pipelines em `src/pipelines/`

A pasta `src/pipelines/` contém código de produção reutilizável e testável:

- **`FeatureEngineeringPipeline`**: 
  - Pipeline determinístico e reproduzível
  - Suporta feature engineering em treinamento e inferência
  - Salva/carrega artefatos (scalers, estatísticas)
  
- **`TrainingPipeline`**: 
  - Orquestra todo o processo de treinamento
  - Carrega dados, pré-processa, cria features, treina e avalia
  - Salva modelo e métricas
  - Tratamento robusto de erros e logging

- **`InferencePipeline`**: 
  - Predições batch e real-time
  - Validação de entrada
  - Tratamento gracioso de features faltantes
  - Estimativas de confiança
  - Suporte a streaming

**Características dos Pipelines:**
- ✅ Responsabilidade única e clara
- ✅ Testáveis independentemente
- ✅ Entradas e saídas padronizadas
- ✅ Tratamento robusto de erros
- ✅ Logging abrangente
- ✅ Configuráveis via arquivos YAML
- ✅ Sem dependências ocultas

**Hierarquia:**
```
Models/ (CLI) → app/ (Application Layer) → src/pipelines/ (Production Pipelines) → src/utils/ (Utilities)
```

### Utilitários em `src/utils/`

- **`config.py`**: Carregador de configurações YAML
- **`logger.py`**: Sistema de logging configurável

## 📊 Fluxo de Dados

```
01-raw/ → 02-preprocessed/ → 03-features/ → Model Training → 04-predictions/
```

1. **Raw Data**: Dados brutos da fonte
2. **Preprocessed**: Dados limpos (sem duplicatas, valores faltantes tratados)
3. **Features**: Features engenheiradas (escalonamento, seleção, etc.)
4. **Predictions**: Saídas do modelo

## 📚 Notebooks

A pasta `notebooks/` é destinada apenas para:
- Análise exploratória de dados (EDA)
- Experimentação
- Visualizações

**Importante**: Lógica de produção deve estar em `src/`, não em notebooks.

## 🛡️ Boas Práticas

1. **Separação de Configuração**: Use arquivos YAML para parâmetros
2. **Modularidade**: Código em `src/` deve ser reutilizável
3. **Testes**: Adicione testes para prevenir falhas silenciosas
4. **Logging**: Use o sistema de logging para rastreabilidade
5. **Reprodutibilidade**: Docker e Poetry garantem ambientes consistentes
6. **Versionamento**: Não commite dados ou modelos grandes (use `.gitignore`)

## 📦 Dependências

O projeto usa **Poetry** para gerenciamento de dependências. Todas as dependências estão definidas em `pyproject.toml`.

### Principais dependências:
- `numpy`: Operações numéricas
- `pandas`: Manipulação de dados
- `scikit-learn`: Machine Learning
- `pyyaml`: Leitura de configurações

### Dependências de desenvolvimento:
- `pytest`: Testes automatizados
- `pytest-cov`: Cobertura de testes

### Comandos úteis do Poetry:

```bash
# Instalar dependências
poetry install

# Adicionar nova dependência
poetry add nome-do-pacote

# Adicionar dependência de desenvolvimento
poetry add --group dev nome-do-pacote

# Atualizar dependências
poetry update

# Ver dependências
poetry show

# Gerar requirements.txt (se necessário para CI/CD)
poetry export -f requirements.txt --output requirements.txt --without-hashes
```

**Nota**: O arquivo `poetry.lock` garante versões exatas e reprodutibilidade. É recomendado commitar este arquivo no repositório.

## 🔄 CI/CD

O projeto está preparado para integração contínua:
- **GitHub Actions**: Workflow configurado em `.github/workflows/ci.yml`
- Docker para ambientes consistentes
- Testes automatizados em múltiplas versões do Python (3.11, 3.12)
- Cobertura de código com Codecov
- Configuração separada por ambiente

### Executar CI Localmente

```bash
# Instalar act (GitHub Actions local)
# https://github.com/nektos/act

# Executar workflow
act push
```

## 📝 Scripts Auxiliares

O projeto inclui scripts úteis na pasta `scripts/`:

### Gerar requirements.txt

```bash
# Linux/Mac
./scripts/generate-requirements.sh

# Windows PowerShell
.\scripts\generate-requirements.ps1
```

### Publicar no GitHub

```bash
# Linux/Mac
./scripts/publish-to-github.sh

# Windows PowerShell
.\scripts\publish-to-github.ps1
```

## 📄 Licença

Este projeto está disponível para uso. Consulte o arquivo de licença ou entre em contato com os mantenedores para mais informações.

## 👥 Contribuindo

Contribuições são bem-vindas! Para contribuir:

1. Faça um fork do projeto
2. Crie uma branch para sua feature (`git checkout -b feature/nova-funcionalidade`)
3. Commit suas mudanças (`git commit -m 'feat: adiciona nova funcionalidade'`)
4. Push para a branch (`git push origin feature/nova-funcionalidade`)
5. Abra um Pull Request

**Convenções de Commit:**
- `feat:` Nova funcionalidade
- `fix:` Correção de bug
- `docs:` Documentação
- `test:` Testes
- `refactor:` Refatoração

## 📚 Recursos Adicionais

### Estrutura de Diretórios

- **`Models/`**: Scripts CLI para treinamento e inferência
- **`app/`**: Camada de aplicação que orquestra os pipelines
- **`src/pipelines/`**: Pipelines de produção reutilizáveis
- **`src/utils/`**: Utilitários compartilhados (config, logger)
- **`config/`**: Arquivos de configuração YAML
- **`data/`**: Estrutura organizada do ciclo de vida dos dados
- **`tests/`**: Testes automatizados
- **`scripts/`**: Scripts auxiliares para automação

### Comandos Make Disponíveis

```bash
make help          # Lista todos os comandos disponíveis
make install       # Instala dependências com Poetry
make test          # Executa testes
make train         # Treina modelo
make docker-build  # Constrói imagem Docker
```

Veja `Makefile` para a lista completa de comandos.

## 🔗 Links Úteis

- [Documentação Poetry](https://python-poetry.org/docs/)
- [Scikit-learn](https://scikit-learn.org/)
- [Pandas](https://pandas.pydata.org/)
- [GitHub Actions](https://docs.github.com/en/actions)

## ⭐ Se este projeto foi útil para você, considere dar uma estrela!

