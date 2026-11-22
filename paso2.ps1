# Paso 2: experimento de speed-up. Corre varias combinaciones de k (libros) y q (procesos)
# y guarda los resultados en resultados\resultados_experimento.csv
# Ejecutar:  powershell -ExecutionPolicy Bypass -File .\paso2.ps1
# Recomendado: cerrar otros programas pesados y dejar la laptop conectada mientras corre.
Set-Location $PSScriptRoot
$ErrorActionPreference = "Continue"
$mpi = if (Test-Path "C:\Computo\Bin\mpiexec.exe") { "C:\Computo\Bin\mpiexec.exe" } else { "mpiexec" }
$env:BOLSA_PERFIL = "1"
New-Item -ItemType Directory -Force .\resultados | Out-Null

Write-Host "== Compilando =="
Remove-Item .\bolsa_palabras.exe -ErrorAction SilentlyContinue
g++ -O2 -std=c++17 bolsa_palabras.cpp -I"C:\Computo\MPI_SDK\Include" -L"C:\Computo\MPI_SDK\Lib\x64" -lmsmpi -o bolsa_palabras.exe 2>&1
if (-not (Test-Path .\bolsa_palabras.exe)) { Write-Host "FALLO LA COMPILACION"; exit 1 }

$log = ".\resultados\corridas_experimento.txt"
$csv = ".\resultados\resultados_experimento.csv"
"" | Out-File $log -Encoding utf8
"k,q,corrida,bytes,vocabulario,t_serial_s,t_paralelo_s,speedup,coincide" | Out-File $csv -Encoding ascii

$listas = @( @{k=18; f="urls_k18.txt"}, @{k=12; f="urls_k12.txt"}, @{k=6; f="urls_shakespeare.txt"}, @{k=3; f="urls_k3.txt"} )
$qs = 1, 2, 4, 8, 16
$reps = 11
$corridas = 3
$primera = $true
$total = $listas.Count * $qs.Count * $corridas
$n = 0
foreach ($l in $listas) {
  foreach ($q in $qs) {
    for ($c = 1; $c -le $corridas; $c++) {
      $n++
      $argv = @($l.f, ".\salida_tmp.csv", $reps)
      if (-not $primera) { $argv += "--sin-descarga" }
      $primera = $false
      Write-Host ("[{0}/{1}] k={2} q={3} corrida={4}" -f $n, $total, $l.k, $q, $c)
      "### k=$($l.k) q=$q corrida=$c" | Out-File $log -Append -Encoding utf8
      $out = @(& $mpi -n $q .\bolsa_palabras.exe @argv 2>&1 | ForEach-Object { "$_" })
      $out | Out-File $log -Append -Encoding utf8
      $r = $out | Where-Object { $_ -match '^RESULTADO,' } | Select-Object -Last 1
      if ($r) {
        $f = $r.Split(',')   # RESULTADO,k,q,bytes,V,t_serial,t_par,speedup,coincide
        "$($f[1]),$($f[2]),$c,$($f[3]),$($f[4]),$($f[5]),$($f[6]),$($f[7]),$($f[8])" | Out-File $csv -Append -Encoding ascii
      } else {
        Write-Host "   (sin resultado: revisa resultados\corridas_experimento.txt)"
      }
    }
  }
}

Write-Host "`n== Salidas finales (CSV de la matriz) y validacion contra sklearn =="
& $mpi -n 4 .\bolsa_palabras.exe urls_shakespeare.txt matriz_bolsa_6_libros.csv 7 --sin-descarga 2>&1 | Out-File .\resultados\salida_final_6_libros.txt -Encoding utf8
& $mpi -n 4 .\bolsa_palabras.exe urls_k18.txt matriz_bolsa_18_libros.csv 7 --sin-descarga 2>&1 | Out-File .\resultados\salida_final_18_libros.txt -Encoding utf8
$v = @()
$v += "k=6:";  $v += (& py scripts\validar_sklearn.py urls_shakespeare.txt matriz_bolsa_6_libros.csv 2>&1 | ForEach-Object { "$_" })
$v += "k=18:"; $v += (& py scripts\validar_sklearn.py urls_k18.txt matriz_bolsa_18_libros.csv 2>&1 | ForEach-Object { "$_" })
$v | Out-File .\resultados\validacion_sklearn.txt -Encoding utf8
$v | ForEach-Object { Write-Host $_ }
Remove-Item .\salida_tmp.csv -ErrorAction SilentlyContinue
Write-Host "`nTERMINADO. Avisale a Claude."
