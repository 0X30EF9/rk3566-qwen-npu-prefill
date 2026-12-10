param(
    [switch]$NoBuild,
    [string]$BaseImage = $(if ($env:BASE_IMAGE) { $env:BASE_IMAGE } else { "ros:humble-ros-base" }),
    [string]$ImageName = $(if ($env:IMAGE_NAME) { $env:IMAGE_NAME } else { "rk3566-qwen-npu-prefill:dev" }),
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Command
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ContainerWorkspace = "/workspaces/rk3566-qwen-npu-prefill"

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Error "docker not found. Please install Docker Desktop first."
}

$needBuild = -not $NoBuild
if (-not $needBuild) {
    docker image inspect $ImageName *> $null
    if ($LASTEXITCODE -ne 0) { $needBuild = $true }
}

if ($needBuild) {
    Write-Host "[INFO] Building image $ImageName ..."
    docker build `
        --build-arg "BASE_IMAGE=$BaseImage" `
        --build-arg "USER_ID=1000" `
        --build-arg "GROUP_ID=1000" `
        -t $ImageName `
        -f (Join-Path $ProjectRoot "docker/Dockerfile") `
        $ProjectRoot
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$dockerArgs = @("run", "--rm")
if (-not [Console]::IsInputRedirected -and -not [Console]::IsOutputRedirected) {
    $dockerArgs += "-it"
}
$dockerArgs += @("-v", "${ProjectRoot}:${ContainerWorkspace}", "-w", $ContainerWorkspace, $ImageName)
if ($Command -and $Command.Count -gt 0) {
    $dockerArgs += $Command
} else {
    $dockerArgs += "/bin/bash"
}

& docker @dockerArgs
exit $LASTEXITCODE
