# Script PowerShell para facilitar a publicação no GitHub

Write-Host "🚀 Preparando projeto para publicação no GitHub..." -ForegroundColor Green
Write-Host ""

# Verificar se git está inicializado
if (-not (Test-Path ".git")) {
    Write-Host "📦 Inicializando repositório Git..." -ForegroundColor Yellow
    git init
}

# Verificar status
Write-Host "📋 Status atual do Git:" -ForegroundColor Cyan
git status

Write-Host ""
Write-Host "📝 Próximos passos:" -ForegroundColor Yellow
Write-Host "1. Adicione os arquivos: git add ."
Write-Host "2. Faça o commit: git commit -m 'feat: initial commit'"
Write-Host "3. Crie o repositório no GitHub (https://github.com/new)"
Write-Host "4. Conecte: git remote add origin https://github.com/SEU_USUARIO/model_directory.git"
Write-Host "5. Push: git push -u origin main"
Write-Host ""
Write-Host "📖 Para instruções detalhadas, veja PUBLISH.md" -ForegroundColor Cyan

