<#
Downloads and verifies the GMDCSA-24 fall-detection dataset (version v2.1).
Dataset files are stored under datasets/ and are intentionally not committed to Git.
#>
[CmdletBinding()]
param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DownloadDir = Join-Path $ProjectRoot "datasets\downloads"
$ExtractDir = Join-Path $ProjectRoot "datasets\raw\GMDCSA24-v2.1"
$ArchivePath = Join-Path $DownloadDir "GMDCSA24_v2.1.zip"

$DownloadUrl = "https://zenodo.org/records/13354453/files/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-v2.1.zip?download=1"
$ExpectedMd5 = "3d36f2c5c1a666b99639e4e9fd843efb"
$ExpectedVideoCount = 160

New-Item -ItemType Directory -Force -Path $DownloadDir | Out-Null

if ($Force -and (Test-Path $ArchivePath)) {
    Remove-Item -LiteralPath $ArchivePath -Force
}

$downloadNeeded = $true
if (Test-Path $ArchivePath) {
    $existingHash = (Get-FileHash -LiteralPath $ArchivePath -Algorithm MD5).Hash.ToLowerInvariant()
    if ($existingHash -eq $ExpectedMd5) {
        Write-Host "Verified existing archive: $ArchivePath"
        $downloadNeeded = $false
    }
    elseif (-not $Force) {
        throw "Existing archive MD5 does not match the published checksum. Run again with -Force to download a fresh copy."
    }
}

if ($downloadNeeded) {
    Write-Host "Downloading GMDCSA-24 v2.1 (approximately 1.1 GB)..."
    & curl.exe --fail --location --retry 3 --retry-delay 5 --output $ArchivePath $DownloadUrl
    if ($LASTEXITCODE -ne 0) {
        throw "Dataset download failed. Check your internet connection and retry."
    }

    $downloadedHash = (Get-FileHash -LiteralPath $ArchivePath -Algorithm MD5).Hash.ToLowerInvariant()
    if ($downloadedHash -ne $ExpectedMd5) {
        Remove-Item -LiteralPath $ArchivePath -Force
        throw "Dataset checksum mismatch. The incomplete or altered archive was removed."
    }
    Write-Host "MD5 checksum verified."
}

if ($Force -and (Test-Path $ExtractDir)) {
    Remove-Item -LiteralPath $ExtractDir -Recurse -Force
}

$existingVideos = @()
if (Test-Path $ExtractDir) {
    $existingVideos = @(Get-ChildItem -LiteralPath $ExtractDir -Filter "*.mp4" -File -Recurse)
}

if ($existingVideos.Count -ne $ExpectedVideoCount) {
    if (Test-Path $ExtractDir) {
        if (-not $Force) {
            throw "The extraction folder exists but does not contain exactly $ExpectedVideoCount videos. Run with -Force to re-extract it."
        }
        Remove-Item -LiteralPath $ExtractDir -Recurse -Force
    }

    New-Item -ItemType Directory -Force -Path $ExtractDir | Out-Null
    Write-Host "Extracting dataset..."
    Expand-Archive -LiteralPath $ArchivePath -DestinationPath $ExtractDir -Force
}

$videoFiles = @(Get-ChildItem -LiteralPath $ExtractDir -Filter "*.mp4" -File -Recurse)
$csvFiles = @(Get-ChildItem -LiteralPath $ExtractDir -Filter "*.csv" -File -Recurse)
$subjectFolders = @(Get-ChildItem -LiteralPath $ExtractDir -Directory -Recurse | Where-Object { $_.Name -match "^Subject [1-4]$" })

if ($videoFiles.Count -ne $ExpectedVideoCount) {
    throw "Expected $ExpectedVideoCount MP4 files after extraction, found $($videoFiles.Count). Inspect the archive before continuing."
}
if ($csvFiles.Count -lt 8) {
    throw "Expected the subject ADL/Fall CSV descriptions. Found only $($csvFiles.Count) CSV files."
}
if ($subjectFolders.Count -ne 4) {
    throw "Expected four subject folders (Subject 1 to Subject 4), found $($subjectFolders.Count)."
}

$fallCount = @($videoFiles | Where-Object { $_.Directory.Name -ieq "Fall" }).Count
$adlCount = @($videoFiles | Where-Object { $_.Directory.Name -ieq "ADL" }).Count

if (($fallCount + $adlCount) -ne $ExpectedVideoCount) {
    throw "Videos are not all inside the expected Fall/ADL class folders. Found Fall=$fallCount, ADL=$adlCount."
}

Write-Host ""
Write-Host "GMDCSA24 dataset is ready."
Write-Host "Videos : $($videoFiles.Count)"
Write-Host "Fall folder videos: $fallCount"
Write-Host "ADL folder videos : $adlCount"
Write-Host "CSV files: $($csvFiles.Count)"
Write-Host "Extracted to: $ExtractDir"
Write-Host "Subject folders found: $($subjectFolders.Count)"
Write-Host "Do not commit datasets/ to Git."
