# Script PowerShell para gerar requirements.txt a partir do Poetry
# Útil para CI/CD ou ambientes que não usam Poetry

poetry export -f requirements.txt --output requirements.txt --without-hashes

