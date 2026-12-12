"""Build one transferable text/batch file containing the current application source."""

import base64
import hashlib
import io
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    files = [
        ROOT / name
        for name in (
            "pyproject.toml",
            "README.md",
            "RESEARCH_EVALUATION.md",
            "requirements.lock.txt",
            "streamlit_app.py",
        )
    ]
    files.extend(sorted((ROOT / "src" / "legal_intelligence").rglob("*.py")))
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            entry = zipfile.ZipInfo(path.relative_to(ROOT).as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, path.read_bytes())
    payload = stream.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    powershell = (ROOT / "scripts" / "setup_windows.ps1").read_text(encoding="utf-8")
    powershell = powershell.replace("__ARCHIVE_SHA256__", digest)
    command = (
        "$ErrorActionPreference='Stop'; try { "
        "$c=[IO.File]::ReadAllText($env:LEGAL_LAUNCHER_FILE); "
        "$a=$c.IndexOf(('# POWER'+'SHELL-BEGIN')); $b=$c.IndexOf(('# POWER'+'SHELL-END')); "
        "if($a -lt 0 -or $b -le $a){throw 'Incomplete launcher file'}; "
        "& ([scriptblock]::Create($c.Substring($a,$b-$a))) "
        "} catch { Write-Host $_.Exception.Message -ForegroundColor Red; exit 1 }"
    )
    header = "\n".join(
        [
            "@echo off",
            "rem COPY THIS ONE FILE TO THE OTHER WINDOWS PC.",
            "rem Rename RUN_ON_NEW_PC.txt to RUN_ON_NEW_PC.bat, then double-click it.",
            "rem Windows 10/11 64-bit. Internet needed for the first setup.",
            "rem Includes the app source; downloads Python, packages, and ~511 MB of case data.",
            "rem Builds the CPU model/search index automatically, then opens the app.",
            "rem First setup can take a long time. Later runs reuse the installed files.",
            "rem Keep the app window open. Press Ctrl+C in that window to stop the app.",
            "setlocal",
            'set "LEGAL_LAUNCHER_FILE=%~f0"',
            "title Legal Case Intelligence - Setup and Run",
            f'powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "{command}"',
            'set "LEGAL_LAUNCHER_EXIT=%ERRORLEVEL%"',
            'if not "%LEGAL_LAUNCHER_EXIT%"=="0" pause',
            "exit /b %LEGAL_LAUNCHER_EXIT%",
            "# POWERSHELL-BEGIN",
        ]
    )
    encoded = "\n".join(textwrap.wrap(base64.b64encode(payload).decode("ascii"), width=120))
    content = (
        header
        + "\n"
        + powershell.rstrip()
        + "\n# POWERSHELL-END\n# ARCHIVE-BEGIN\n"
        + encoded
        + "\n# ARCHIVE-END\n"
    )
    output = ROOT / "RUN_ON_NEW_PC.txt"
    output.write_bytes(content.replace("\r\n", "\n").replace("\n", "\r\n").encode("ascii"))
    print(f"Created {output.name}: {len(files)} embedded files, {output.stat().st_size:,} bytes")
    print(f"Embedded ZIP SHA-256: {digest}")


if __name__ == "__main__":
    build()
