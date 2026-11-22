# Paso 1: informacion del equipo, compilar, correr una prueba y validar contra sklearn.
# Ejecutar:  powershell -ExecutionPolicy Bypass -File .\paso1.ps1
Set-Location $PSScriptRoot
Start-Transcript -Path .\log_paso1.txt -Force | Out-Null
$ErrorActionPreference = "Continue"

$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$os  = Get-CimInstance Win32_OperatingSystem
$cs  = Get-CimInstance Win32_ComputerSystem
$info = @()
$info += "CPU: $($cpu.Name)"
$info += "Nucleos fisicos: $((Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum)"
$info += "Procesadores logicos: $((Get-CimInstance Win32_Processor | Measure-Object NumberOfLogicalProcessors -Sum).Sum)"
$info += "Frecuencia base (MHz): $($cpu.MaxClockSpeed)"
$info += "Cache L2 (KB): $($cpu.L2CacheSize)  Cache L3 (KB): $($cpu.L3CacheSize)"
$info += "RAM (GB): $([math]::Round($cs.TotalPhysicalMemory/1GB,1))"
$info += "Sistema operativo: $($os.Caption) $($os.Version)"
$info += "g++: $((& g++ --version 2>&1 | Select-Object -First 1))"
$mpi = if (Test-Path "C:\Computo\Bin\mpiexec.exe") { "C:\Computo\Bin\mpiexec.exe" } else { "mpiexec" }
$info += "MPI: $((& $mpi 2>&1 | Select-Object -First 1))"
$info += "curl: $((& curl.exe --version 2>&1 | Select-Object -First 1))"
$info += "Python (py): $((& py --version 2>&1))"
$info += "msmpi.dll en System32: $(Test-Path C:\Windows\System32\msmpi.dll)"
$info | Out-File -Encoding utf8 .\resultados\hardware_software.txt
$info | ForEach-Object { Write-Host $_ }

Remove-Item .\resultados\corridas_paso1.txt -ErrorAction SilentlyContinue
Write-Host "`n== Compilando =="
g++ -O2 -std=c++17 bolsa_palabras.cpp -I"C:\Computo\MPI_SDK\Include" -L"C:\Computo\MPI_SDK\Lib\x64" -lmsmpi -o bolsa_palabras.exe 2>&1
if (-not (Test-Path .\bolsa_palabras.exe)) { Write-Host "FALLO LA COMPILACION"; Stop-Transcript | Out-Null; exit 1 }
Write-Host "Compilacion OK"

$env:BOLSA_PERFIL = "1"
Write-Host "`n== Prueba con 1 proceso =="
& $mpi -n 1 .\bolsa_palabras.exe urls_shakespeare.txt salida_p1.csv 7 2>&1 | Tee-Object -FilePath .\resultados\corridas_paso1.txt -Append
Write-Host "`n== Prueba con 2 procesos =="
& $mpi -n 2 .\bolsa_palabras.exe urls_shakespeare.txt salida_p2.csv 7 --sin-descarga 2>&1 | Tee-Object -FilePath .\resultados\corridas_paso1.txt -Append
Write-Host "`n== Prueba con 4 procesos =="
& $mpi -n 4 .\bolsa_palabras.exe urls_shakespeare.txt salida_p4.csv 7 --sin-descarga 2>&1 | Tee-Object -FilePath .\resultados\corridas_paso1.txt -Append

Write-Host "`n== Prueba con 8 procesos =="
& $mpi -n 8 .\bolsa_palabras.exe urls_shakespeare.txt salida_p8.csv 7 --sin-descarga 2>&1 | Tee-Object -FilePath .\resultados\corridas_paso1.txt -Append

Write-Host "`n== Validacion contra sklearn =="
py scripts\validar_sklearn.py urls_shakespeare.txt salida_p4.csv 2>&1 | Tee-Object -FilePath .\resultados\corridas_paso1.txt -Append
Stop-Transcript | Out-Null
