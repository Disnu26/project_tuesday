$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$cache = Join-Path $repoRoot 'models\cache'
$ollama = Join-Path $cache 'runtime\ollama.exe'
if (-not (Test-Path -LiteralPath $ollama -PathType Leaf)) {
    throw "Portable Ollama is missing at $ollama. See README.md for setup."
}

$env:OLLAMA_MODELS = Join-Path $cache 'weights'
$env:OLLAMA_HOST = '127.0.0.1:11434'
$env:OLLAMA_NO_CLOUD = '1'
$env:OLLAMA_MAX_LOADED_MODELS = '1'
$env:OLLAMA_NUM_PARALLEL = '1'
& $ollama serve
exit $LASTEXITCODE
