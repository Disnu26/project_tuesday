param([string]$Python = 'python')

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$cache = Join-Path $repoRoot 'models\cache\voice'
$venv = Join-Path $repoRoot '.venv'
$venvPython = Join-Path $venv 'Scripts\python.exe'
$release = 'https://github.com/k2-fsa/sherpa-onnx/releases/download'
$speaker = '3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx'
$whisper = 'sherpa-onnx-whisper-tiny.en.tar.bz2'
$wakeSpeech = 'vosk-model-small-en-us-0.15.zip'
$wake = 'sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2'

function Get-VoiceAsset($Url, $Path, $Sha256) {
    if ((Test-Path -LiteralPath $Path) -and (Get-FileHash -LiteralPath $Path).Hash -eq $Sha256) {
        return
    }

    $partial = "$Path.partial"
    curl.exe --fail --location --silent --show-error --retry 2 --output $partial $Url
    if ($LASTEXITCODE -ne 0) { throw "Model download failed for $Url" }
    if ((Get-FileHash -LiteralPath $partial).Hash -ne $Sha256) {
        throw "Model checksum mismatch for $Url"
    }
    Move-Item -LiteralPath $partial -Destination $Path -Force
}

if (-not (Test-Path -LiteralPath $venvPython)) {
    & $Python -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the voice virtual environment.' }
}
& $venvPython -m pip install --timeout 90 --disable-pip-version-check -r (Join-Path $repoRoot 'requirements-voice.txt')
if ($LASTEXITCODE -ne 0) { throw 'Could not install the voice dependencies.' }

New-Item -ItemType Directory -Force -Path $cache | Out-Null
Get-VoiceAsset "$release/speaker-recongition-models/$speaker" (Join-Path $cache $speaker) '53CAB20BA8F2EB2F6E2D89ECC18E88EF3222169B61B4419CBC13666744A4574B'
$archive = Join-Path $cache $whisper
Get-VoiceAsset "$release/asr-models/$whisper" $archive '2BD6CF965C8BB3E068EF9FA2191387EE63A9DFA2A4E37582A8109641C20005DD'
tar.exe -xf $archive -C $cache
if ($LASTEXITCODE -ne 0) { throw 'Could not extract the Whisper model.' }

$speechArchive = Join-Path $cache $wakeSpeech
Get-VoiceAsset "https://alphacephei.com/vosk/models/$wakeSpeech" $speechArchive '30F26242C4EB449F948E42CB302DD7A686CB29A3423A8367F99FF41780942498'
tar.exe -xf $speechArchive -C $cache
if ($LASTEXITCODE -ne 0) { throw 'Could not extract the backup wake model.' }

$wakeArchive = Join-Path $cache $wake
Get-VoiceAsset "$release/kws-models/$wake" $wakeArchive 'F170013B4716E41B62B9BFD809687C207CEF798EF9BC6534D524E17AF9B6561A'
tar.exe -xf $wakeArchive -C $cache
if ($LASTEXITCODE -ne 0) { throw 'Could not extract the wake-word model.' }

Write-Host 'Voice dependencies and local models are ready.'
