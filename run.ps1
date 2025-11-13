# Helper script to run Java AI application
param(
    [Parameter(Mandatory=$true)]
    [string]$Command,
    
    [Parameter(Mandatory=$false)]
    [string]$ImagePath = ""
)

$cmdArgs = if ($ImagePath) { "$Command $ImagePath" } else { $Command }

Write-Host "Running: mvn exec:java -Dexec.args=`"$cmdArgs`"" -ForegroundColor Cyan

mvn exec:java "-Dexec.args=$cmdArgs"
