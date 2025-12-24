#!/bin/bash
# Script para facilitar a publicação no GitHub

echo "🚀 Preparando projeto para publicação no GitHub..."
echo ""

# Verificar se git está inicializado
if [ ! -d ".git" ]; then
    echo "📦 Inicializando repositório Git..."
    git init
fi

# Verificar status
echo "📋 Status atual do Git:"
git status

echo ""
echo "📝 Próximos passos:"
echo "1. Adicione os arquivos: git add ."
echo "2. Faça o commit: git commit -m 'feat: initial commit'"
echo "3. Crie o repositório no GitHub (https://github.com/new)"
echo "4. Conecte: git remote add origin https://github.com/SEU_USUARIO/model_directory.git"
echo "5. Push: git push -u origin main"
echo ""
echo "📖 Para instruções detalhadas, veja PUBLISH.md"

