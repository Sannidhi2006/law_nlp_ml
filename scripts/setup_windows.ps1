param(
    [string]$LauncherPath = $env:LEGAL_LAUNCHER_FILE,
    [string]$InstallRoot,
    [switch]$ExtractOnly,
    [switch]$NoBrowser
)

# This script is embedded in RUN_ON_NEW_PC.txt by build_windows_launcher.py.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$archiveHash = '__ARCHIVE_SHA256__'
if (-not $InstallRoot) {
    $InstallRoot = Join-Path $env:LOCALAPPDATA ('LegalCaseIntelligence\releases\' + $archiveHash.Substring(0, 12))
}
$InstallRoot = [IO.Path]::GetFullPath($InstallRoot)
$logs = Join-Path $InstallRoot 'logs'
$state = Join-Path $InstallRoot '.setup'
$lock = $null
$backend = $null
$frontend = $null
$transcribing = $false

function Invoke-Python {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw ('Python command failed (exit ' + $LASTEXITCODE + '): ' + ($Arguments -join ' '))
    }
}

function Test-Python312 {
    param([string]$Candidate)
    if (-not $Candidate -or -not (Test-Path -LiteralPath $Candidate -PathType Leaf)) { return $false }
    try {
        & $Candidate -I -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32 else 1)' 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

function Get-Python312 {
    $runtime = Join-Path $env:LOCALAPPDATA 'LegalCaseIntelligence\runtime\Python312'
    $candidates = @(
        (Join-Path $runtime 'python.exe'),
        (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'),
        (Join-Path $env:ProgramFiles 'Python312\python.exe')
    )
    foreach ($registryPath in @(
        'HKCU:\Software\Python\PythonCore\3.12\InstallPath',
        'HKLM:\Software\Python\PythonCore\3.12\InstallPath'
    )) {
        if (Test-Path -LiteralPath $registryPath) {
            $directory = (Get-Item -LiteralPath $registryPath).GetValue('')
            if ($directory) { $candidates += Join-Path $directory 'python.exe' }
        }
    }
    $pythonCommand = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($pythonCommand -and $pythonCommand.Source -notmatch '\\WindowsApps\\') {
        $candidates += $pythonCommand.Source
    }
    $pyCommand = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($pyCommand) {
        try {
            $located = & $pyCommand.Source -3.12 -c 'import sys; print(sys.executable)' 2>$null
            if ($LASTEXITCODE -eq 0 -and $located) { $candidates += [string]($located | Select-Object -Last 1) }
        } catch { }
    }
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if (Test-Python312 $candidate) { return $candidate }
    }

    Write-Host '[1/7] Downloading and installing Python 3.12 for this user...'
    $installer = Join-Path $state 'python-3.12.10-amd64.exe'
    $url = 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe'
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        try {
            Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $installer -TimeoutSec 180
            break
        } catch {
            if ($attempt -eq 3) { throw }
            Write-Host ('Download interrupted; retrying (' + ($attempt + 1) + '/3)...')
            Start-Sleep -Seconds 2
        }
    }
    $signature = Get-AuthenticodeSignature -LiteralPath $installer
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'Python Software Foundation') {
        throw 'The Python installer signature could not be verified. Check your connection and Windows clock, then run again.'
    }
    $installerLog = Join-Path $logs 'python-install.log'
    $installerArguments = @(
        '/quiet', 'InstallAllUsers=0', 'Include_pip=1', 'Include_test=0',
        'Include_launcher=0', 'InstallLauncherAllUsers=0', 'PrependPath=0', 'Shortcuts=0',
        ('TargetDir="' + $runtime + '"'), '/log', ('"' + $installerLog + '"')
    )
    $installation = Start-Process -FilePath $installer -ArgumentList $installerArguments -Wait -PassThru -WindowStyle Hidden
    if ($installation.ExitCode -notin @(0, 3010)) {
        throw ('Python installation failed (exit ' + $installation.ExitCode + '). See ' + $installerLog)
    }
    $executable = Join-Path $runtime 'python.exe'
    if (-not (Test-Python312 $executable)) { throw 'Python 3.12 installation did not complete. See the python-install log.' }
    return $executable
}

function Expand-EmbeddedProject {
    if (-not $LauncherPath) { throw 'Run RUN_ON_NEW_PC.bat, or supply -LauncherPath to this script.' }
    $launcher = [IO.File]::ReadAllText([IO.Path]::GetFullPath($LauncherPath))
    $match = [regex]::Match($launcher, '(?ms)^# ARCHIVE-BEGIN\r?\n(.*?)^# ARCHIVE-END\s*$')
    if (-not $match.Success) { throw 'The embedded project is missing. Copy the complete launcher file again.' }
    $bytes = [Convert]::FromBase64String($match.Groups[1].Value)
    $hasher = [Security.Cryptography.SHA256]::Create()
    try { $actualHash = [BitConverter]::ToString($hasher.ComputeHash($bytes)).Replace('-', '').ToLowerInvariant() }
    finally { $hasher.Dispose() }
    if ($actualHash -ne $archiveHash) { throw 'The embedded project is damaged. Copy the launcher file again.' }
    if (Test-Path -LiteralPath (Join-Path $state 'source-ready')) { return }
    Add-Type -AssemblyName System.IO.Compression
    $memory = [IO.MemoryStream]::new($bytes)
    $zip = [IO.Compression.ZipArchive]::new($memory, [IO.Compression.ZipArchiveMode]::Read)
    try {
        $prefix = $InstallRoot.TrimEnd([char[]]'\/') + [IO.Path]::DirectorySeparatorChar
        foreach ($entry in $zip.Entries) {
            $destination = [IO.Path]::GetFullPath((Join-Path $InstallRoot $entry.FullName))
            if (-not $destination.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
                throw 'Invalid embedded archive path.'
            }
            if (-not $entry.Name) {
                [IO.Directory]::CreateDirectory($destination) | Out-Null
                continue
            }
            [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($destination)) | Out-Null
            $inputStream = $entry.Open()
            $outputStream = [IO.File]::Create($destination)
            try { $inputStream.CopyTo($outputStream) }
            finally { $outputStream.Dispose(); $inputStream.Dispose() }
        }
    } finally { $zip.Dispose(); $memory.Dispose() }
    [IO.File]::WriteAllText((Join-Path $state 'source-ready'), $archiveHash)
}

function Test-Artifact {
    param([string]$Name)
    $artifact = Join-Path $env:LEGAL_ARTIFACT_DIR ($Name + '.joblib')
    $checksum = Join-Path $env:LEGAL_ARTIFACT_DIR ($Name + '.sha256')
    if (-not (Test-Path -LiteralPath $artifact) -or -not (Test-Path -LiteralPath $checksum)) { return $false }
    $expected = [IO.File]::ReadAllText($checksum).Trim()
    return ((Get-FileHash -LiteralPath $artifact -Algorithm SHA256).Hash.ToLowerInvariant() -eq $expected)
}

function Get-FreePort {
    param([int]$First)
    for ($port = $First; $port -lt $First + 100; $port++) {
        $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $port)
        try { $listener.Start(); return $port }
        catch [Net.Sockets.SocketException] { }
        finally { $listener.Stop() }
    }
    throw ('No available local port near ' + $First)
}

function Wait-AppReady {
    param([Diagnostics.Process]$Process, [string]$Url, [switch]$Api)
    $deadline = [DateTime]::UtcNow.AddMinutes(3)
    while ([DateTime]::UtcNow -lt $deadline) {
        $Process.Refresh()
        if ($Process.HasExited) { throw ('A server stopped during startup. See logs in ' + $logs) }
        $response = $null
        try { $response = Invoke-RestMethod -Uri $Url -TimeoutSec 3 }
        catch { }
        if ($Api -and $response -and $response.status -eq 'ok') {
            if (-not $response.model_available -or -not $response.retrieval_available) {
                throw ('The server could not load its model/search index. See logs in ' + $logs)
            }
            return
        }
        if (-not $Api -and $response -eq 'ok') { return }
        Start-Sleep -Milliseconds 750
    }
    throw ('Server startup timed out. See logs in ' + $logs)
}

function Stop-OwnedServer {
    param([Diagnostics.Process]$Process)
    if ($null -ne $Process) {
        $Process.Refresh()
        if (-not $Process.HasExited) {
            # Include the child interpreter used by Windows virtual environments.
            & "$env:SystemRoot\System32\taskkill.exe" /PID $Process.Id /T /F 2>$null | Out-Null
        }
    }
}

try {
    if (-not [Environment]::Is64BitOperatingSystem -or [Environment]::OSVersion.Version.Major -lt 10) {
        throw 'This launcher requires 64-bit Windows 10 or Windows 11.'
    }
    [IO.Directory]::CreateDirectory($state) | Out-Null
    [IO.Directory]::CreateDirectory($logs) | Out-Null
    try {
        $lock = [IO.File]::Open((Join-Path $state 'running.lock'), [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
    } catch [IO.IOException] {
        Write-Host 'This setup/app is already running. Use its existing window.'
        $instancePath = Join-Path $state 'instance.json'
        if (Test-Path -LiteralPath $instancePath) {
            try {
                $instance = Get-Content -LiteralPath $instancePath -Raw | ConvertFrom-Json
                $response = Invoke-RestMethod -Uri ($instance.api_url + '/health') -TimeoutSec 3
                if ($response.status -eq 'ok' -and -not $NoBrowser) { Start-Process $instance.url }
            } catch { }
        }
        return
    }
    $session = Get-Date -Format 'yyyyMMdd-HHmmss'
    $setupLog = Join-Path $logs ('setup-' + $session + '-' + $PID + '.log')
    Start-Transcript -Path $setupLog | Out-Null
    $transcribing = $true
    Write-Host ''
    Write-Host 'AI-Based Legal Case Intelligence - automatic Windows setup'
    Write-Host ('Install folder: ' + $InstallRoot)
    Write-Host 'First run needs internet, several GB of free disk space, and time to build the CPU model.'
    Write-Host 'The case dataset download is about 511 MB; Python/packages are additional.'
    Write-Host 'Keep this window open. Rerun the same file if a download is interrupted.'
    Write-Host ''
    Expand-EmbeddedProject
    if ($ExtractOnly) {
        Write-Host ('Embedded project verified and extracted: ' + $InstallRoot)
        return
    }
    Set-Location -LiteralPath $InstallRoot
    $env:PYTHONNOUSERSITE = '1'
    $env:PYTHONUTF8 = '1'
    $env:PYTHONUNBUFFERED = '1'
    $env:LEGAL_DATA_DIR = Join-Path $InstallRoot 'data'
    $env:LEGAL_ARTIFACT_DIR = Join-Path $InstallRoot 'artifacts'
    $basePython = Get-Python312
    Write-Host ('[1/7] Python ready: ' + $basePython)
    $venvPython = Join-Path $InstallRoot '.venv\Scripts\python.exe'
    $dependenciesMarker = Join-Path $state 'dependencies-ready'
    $needsDependencies = -not (Test-Path -LiteralPath $dependenciesMarker)
    if (-not (Test-Python312 $venvPython)) {
        Invoke-Python $basePython @('-m', 'venv', (Join-Path $InstallRoot '.venv'))
        $needsDependencies = $true
    }
    if ($needsDependencies) {
        Write-Host '[2/7] Installing required Python packages...'
        Invoke-Python $venvPython @('-m', 'pip', 'install', '--upgrade', 'pip', 'setuptools', 'wheel')
        # Rebuild locally from the declared compatible ranges; do not require optional GPU/dev packages.
        Invoke-Python $venvPython @('-m', 'pip', 'install', '--prefer-binary', '-e', $InstallRoot)
        Invoke-Python $venvPython @('-m', 'pip', 'check')
        Invoke-Python $venvPython @('-c', 'import legal_intelligence.api, streamlit, spacy, pymupdf, sklearn')
        [IO.File]::WriteAllText($dependenciesMarker, $archiveHash)
    } else { Write-Host '[2/7] Required packages already installed.' }

    $database = Join-Path $env:LEGAL_DATA_DIR 'cases.sqlite3'
    $preparedMarker = Join-Path $state 'dataset-prepared'
    if (-not (Test-Path -LiteralPath $preparedMarker) -or -not (Test-Path -LiteralPath $database)) {
        Write-Host '[3/7] Downloading/verifying the official LeSICiN case data (about 511 MB)...'
        Invoke-Python $venvPython @('-m', 'legal_intelligence.cli', 'download')
        Write-Host '[4/7] Preparing cases and checking duplicate records. This can take several minutes...'
        Invoke-Python $venvPython @('-m', 'legal_intelligence.cli', 'prepare')
        [IO.File]::WriteAllText($preparedMarker, 'LeSICiN-6053791')
    } else {
        Write-Host '[3/7] Case data already downloaded.'
        Write-Host '[4/7] Case database already prepared.'
    }
    if (-not (Test-Artifact 'ipc_model') -or -not (Test-Path -LiteralPath (Join-Path $env:LEGAL_ARTIFACT_DIR 'ipc_model.json'))) {
        Write-Host '[5/7] Building the CPU prediction model. Please wait; no GPU is needed...'
        Invoke-Python $venvPython @('-m', 'legal_intelligence.cli', 'train')
    } else { Write-Host '[5/7] Prediction model already built and checksum verified.' }
    if (-not (Test-Artifact 'retrieval')) {
        Write-Host '[6/7] Building the case search index...'
        Invoke-Python $venvPython @('-m', 'legal_intelligence.cli', 'index')
    } else { Write-Host '[6/7] Search index already built and checksum verified.' }

    Write-Host '[7/7] Starting the app...'
    $backendPort = Get-FreePort 8000
    $frontendPort = Get-FreePort 8501
    $env:LEGAL_API_URL = 'http://127.0.0.1:' + $backendPort
    $url = 'http://127.0.0.1:' + $frontendPort
    $backend = Start-Process -FilePath $venvPython -WorkingDirectory $InstallRoot -WindowStyle Hidden -PassThru -ArgumentList @(
        '-m', 'uvicorn', 'legal_intelligence.api:app', '--host', '127.0.0.1', '--port', $backendPort
    ) -RedirectStandardOutput (Join-Path $logs ('backend-' + $session + '.out.log')) -RedirectStandardError (Join-Path $logs ('backend-' + $session + '.err.log'))
    Wait-AppReady $backend ($env:LEGAL_API_URL + '/health') -Api
    $frontend = Start-Process -FilePath $venvPython -WorkingDirectory $InstallRoot -WindowStyle Hidden -PassThru -ArgumentList @(
        '-m', 'streamlit', 'run', 'streamlit_app.py', '--server.address', '127.0.0.1',
        '--server.port', $frontendPort, '--server.headless', 'true', '--browser.gatherUsageStats', 'false'
    ) -RedirectStandardOutput (Join-Path $logs ('frontend-' + $session + '.out.log')) -RedirectStandardError (Join-Path $logs ('frontend-' + $session + '.err.log'))
    Wait-AppReady $frontend ($url + '/_stcore/health')
    @{ url = $url; api_url = $env:LEGAL_API_URL } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $state 'instance.json') -Encoding UTF8
    Write-Host ''
    Write-Host ('App ready: ' + $url) -ForegroundColor Green
    Write-Host ('Logs: ' + $logs)
    Write-Host 'Keep this window open while using the app. Press Ctrl+C here to stop it.'
    if (-not $NoBrowser) {
        try { Start-Process $url }
        catch { Write-Host ('Open this address in your browser: ' + $url) }
    }
    while ($true) {
        Start-Sleep -Seconds 2
        $backend.Refresh()
        $frontend.Refresh()
        if ($backend.HasExited -or $frontend.HasExited) {
            throw ('A server stopped. See the backend/frontend logs in ' + $logs)
        }
    }
} catch {
    Write-Host ''
    Write-Host ('Setup could not finish: ' + $_.Exception.Message) -ForegroundColor Red
    Write-Host ('Logs: ' + $logs)
    Write-Host 'Fix the reported problem and run the same launcher again. Completed steps are reused.'
    throw
} finally {
    try { Stop-OwnedServer $frontend } catch { }
    try { Stop-OwnedServer $backend } catch { }
    if ($transcribing) { Stop-Transcript | Out-Null }
    if ($null -ne $lock) { $lock.Dispose() }
}
