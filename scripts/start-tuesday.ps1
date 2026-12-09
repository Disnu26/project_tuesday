param(
    [switch]$InstallStartup,
    [switch]$RemoveStartup,
    [int]$Device = -1
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\pythonw.exe'
$startup = [Environment]::GetFolderPath('Startup')
if ($InstallStartup -or $RemoveStartup) {
    if (-not $startup) { throw 'Windows did not report a startup folder for this user.' }
    $shortcutPath = Join-Path $startup 'Project Tuesday.lnk'
}
if ($RemoveStartup) {
    if ($InstallStartup) { throw 'Choose one startup operation.' }
    if (Test-Path -LiteralPath $shortcutPath) { Remove-Item -LiteralPath $shortcutPath }
    Write-Host 'Tuesday will no longer start at sign-in.'
    return
}
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Project Python environment is missing. Run scripts/setup-voice.ps1 first.'
}
$arguments = '-m tuesday tray'
if ($Device -ge 0) { $arguments += " --device $Device" }

if ($InstallStartup) {
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($shortcutPath)
    $shortcut.TargetPath = $python
    $shortcut.Arguments = $arguments
    $shortcut.WorkingDirectory = $root
    $shortcut.Description = 'Project Tuesday local voice assistant'
    $shortcut.Save()
    Write-Host "Startup shortcut installed at $shortcutPath"
}

Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden
