$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$LogDir = Join-Path $ProjectDir "logs"
$BotStdout = Join-Path $LogDir "bot_stdout.log"
$BotStderr = Join-Path $LogDir "bot_stderr.log"
$OllamaStdout = Join-Path $LogDir "ollama_stdout.log"
$OllamaStderr = Join-Path $LogDir "ollama_stderr.log"
$Python = Join-Path $ProjectDir ".venv\Scripts\python.exe"
$BotScript = Join-Path $ProjectDir "bot.py"

function Read-DotEnvValue {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [string]$Default = ""
    )

    $EnvPath = Join-Path $ProjectDir ".env"
    if (-not (Test-Path -LiteralPath $EnvPath)) {
        return $Default
    }

    $Line = Get-Content -LiteralPath $EnvPath |
        Where-Object { $_ -match "^\s*$([regex]::Escape($Name))\s*=" } |
        Select-Object -Last 1
    if (-not $Line) {
        return $Default
    }

    $Value = ($Line -replace "^\s*$([regex]::Escape($Name))\s*=\s*", "").Trim()
    return $Value.Trim('"').Trim("'")
}

function Test-Ollama {
    param([string]$BaseUrl)
    try {
        Invoke-RestMethod -Uri "$BaseUrl/api/tags" -Method Get -TimeoutSec 5 | Out-Null
        return $true
    }
    catch {
        return $false
    }
}

function Wait-Ollama {
    param([string]$BaseUrl)
    for ($Index = 1; $Index -le 30; $Index++) {
        if (Test-Ollama -BaseUrl $BaseUrl) {
            return $true
        }
        Start-Sleep -Seconds 1
    }
    return $false
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python virtual environment was not found: $Python"
}

$OllamaBaseUrl = Read-DotEnvValue -Name "OLLAMA_BASE_URL" -Default "http://127.0.0.1:11434"
$EmbeddingModel = Read-DotEnvValue -Name "OLLAMA_EMBEDDING_MODEL" -Default "nomic-embed-text"

Write-Host "Project: $ProjectDir"
Write-Host "Ollama: $OllamaBaseUrl"
Write-Host "Embedding model: $EmbeddingModel"
Write-Host ""

if (-not (Test-Ollama -BaseUrl $OllamaBaseUrl)) {
    Write-Host "Starting Ollama server..."
    $OllamaCommand = (Get-Command "ollama.exe" -ErrorAction Stop).Source
    Start-Process `
        -FilePath $OllamaCommand `
        -ArgumentList "serve" `
        -WorkingDirectory $ProjectDir `
        -RedirectStandardOutput $OllamaStdout `
        -RedirectStandardError $OllamaStderr `
        -WindowStyle Hidden

    if (-not (Wait-Ollama -BaseUrl $OllamaBaseUrl)) {
        throw "Ollama did not start. Check logs: $OllamaStdout and $OllamaStderr"
    }
}
else {
    Write-Host "Ollama is already running."
}

$Models = Invoke-RestMethod -Uri "$OllamaBaseUrl/api/tags" -Method Get -TimeoutSec 10
$HasEmbeddingModel = $false
foreach ($Model in $Models.models) {
    if ($Model.name -eq $EmbeddingModel -or $Model.name -eq "$EmbeddingModel`:latest" -or $Model.model -eq $EmbeddingModel -or $Model.model -eq "$EmbeddingModel`:latest") {
        $HasEmbeddingModel = $true
        break
    }
}

if (-not $HasEmbeddingModel) {
    Write-Host "Model $EmbeddingModel was not found. Downloading..."
    & (Get-Command "ollama.exe" -ErrorAction Stop).Source pull $EmbeddingModel
}

Write-Host "Stopping old bot process from this project, if any..."
$BotProcesses = Get-CimInstance Win32_Process |
    Where-Object {
        $_.CommandLine -like "*bot.py*" -and
        (
            $_.CommandLine -like "*$ProjectDir*" -or
            $_.CommandLine -like "*$BotScript*" -or
            $_.ExecutablePath -ieq $Python
        ) -and
        $_.ProcessId -ne $PID
    }

foreach ($Process in $BotProcesses) {
    Stop-Process -Id $Process.ProcessId -Force -ErrorAction SilentlyContinue
}

Start-Sleep -Seconds 2
Remove-Item -LiteralPath $BotStdout, $BotStderr -Force -ErrorAction SilentlyContinue

Write-Host "Starting Telegram bot..."
Start-Process `
    -FilePath $Python `
    -ArgumentList "`"$BotScript`"" `
    -WorkingDirectory $ProjectDir `
    -RedirectStandardOutput $BotStdout `
    -RedirectStandardError $BotStderr `
    -WindowStyle Hidden

Start-Sleep -Seconds 5

$StartedBot = Get-CimInstance Win32_Process |
    Where-Object {
        $_.CommandLine -like "*bot.py*" -and
        (
            $_.CommandLine -like "*$ProjectDir*" -or
            $_.CommandLine -like "*$BotScript*" -or
            $_.ExecutablePath -ieq $Python
        )
    } |
    Select-Object -First 1

if (-not $StartedBot) {
    Write-Host ""
    Write-Host "Bot did not start. Last log lines:"
    if (Test-Path -LiteralPath $BotStderr) {
        Get-Content -LiteralPath $BotStderr -Tail 40
    }
    throw "Telegram bot process was not found."
}

Write-Host ""
Write-Host "All services are running."
Write-Host "Bot PID: $($StartedBot.ProcessId)"
Write-Host "Bot logs:"
Write-Host "  $BotStderr"
Write-Host "  $BotStdout"
Write-Host ""
Write-Host "You can close this window. Ollama and the bot will keep running in background."
