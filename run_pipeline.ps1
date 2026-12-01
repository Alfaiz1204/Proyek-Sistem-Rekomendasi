# Pipeline lengkap: data -> embedding konten -> eksperimen -> analisis -> grafik.
# Jalankan: powershell -ExecutionPolicy Bypass -File run_pipeline.ps1
#
# Tiap tahap punya progress bar sendiri. Perkiraan total sekitar 25 menit di RTX 4050.
# Aman diulang: tahap yang hasilnya sudah ada akan ditimpa, bukan ditumpuk.

$ErrorActionPreference = "Stop"

$PY = "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe"
if (-not (Test-Path $PY)) {
    throw "Python 3.10 64-bit tidak ditemukan di $PY. Python 3.8 32-bit tidak bisa dipakai."
}

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location (Join-Path $root "src")
$started = Get-Date

function Step($num, $name, $script, $argList) {
    Write-Host ""
    Write-Host ("=" * 70) -ForegroundColor DarkGray
    Write-Host "  TAHAP $num  $name" -ForegroundColor Cyan
    Write-Host ("=" * 70) -ForegroundColor DarkGray
    $t0 = Get-Date
    & $PY $script @argList
    if ($LASTEXITCODE -ne 0) { throw "$script gagal (exit $LASTEXITCODE)" }
    $mins = ((Get-Date) - $t0).TotalMinutes
    Write-Host ("  selesai dalam {0:N1} menit" -f $mins) -ForegroundColor Green
}

# Tahap 0 harus lebih dulu: daftar video berkonten dipakai tahap 1 untuk
# menyaring sebelum user disampel. Kalau dibalik, sequence-nya jadi bolong.
Step "0/10" "Ekstrak teks konten semua video (tanpa encoding, ~10 detik)" `
    "build_content.py" @("--texts-only", "--items-from", "nonexistent")

Step "1/10" "Sampling user dari user-video.json 3,18 GB, buang tontonan < 60 detik (~5 menit)" `
    "prepare_sequences.py" @()

Step "2/10" "Encoding konten: multilingual-E5 + PCA (~3 menit)" `
    "build_content.py" @()

Step "3/10" "Uji cepat dengan data sintetis (~1 menit)" `
    "smoke_test.py" @()

Step "4/10" "Tabel 2 pada setelan paper, delta_max=0.5 (~4 menit)" `
    "run_all.py" @("--rebuild-splits")

Step "5/10" "Sweep delta_max: 9 nilai x 3 seed (~7 menit)" `
    "sweep_delta.py" @()

# delta_max terbaik dibaca dari hasil sweep, bukan ditebak manual.
$best = & $PY -c @'
import json, pathlib
rows = json.loads((pathlib.Path("..") / "results" / "delta_sweep.json").read_text())
print(max(rows, key=lambda r: r["ndcg_total_mean"])["delta_max"])
'@
Write-Host ""
Write-Host "delta_max terbaik untuk metrik total: $best" -ForegroundColor Yellow

Step "6/10" "Tabel 2 pada delta_max=$best (~4 menit)" `
    "run_all.py" @("--max-delta-norm", $best, "--tag", "_terbaik")

Step "7/10" "Gambar 4 dan 5 lalu render semua grafik (~2 menit)" `
    "analysis.py" @("--max-delta-norm", $best)
& $PY plots.py
if ($LASTEXITCODE -ne 0) { throw "plots.py gagal (exit $LASTEXITCODE)" }

Step "8/10" "Studi kasus satu user, dari input sampai nilai metriknya (~1 menit)" `
    "case_study.py" @("--max-delta-norm", $best)

# Aset aplikasi Streamlit. Terjemahan di-cache, jadi setelah run pertama tahap 9
# hanya beberapa detik. export_app.py membaca results/all_runs*.json, karena itu
# harus dijalankan setelah tahap 4 dan 6.
Step "9/10" "Terjemahan judul video untuk aplikasi (~3 menit pertama kali)" `
    "translate_titles.py" @()

Step "10/10" "Latih dan ekspor model untuk aplikasi Streamlit (~1 menit)" `
    "export_app.py" @()

$total = ((Get-Date) - $started).TotalMinutes
Write-Host ""
Write-Host ("SELESAI dalam {0:N1} menit" -f $total) -ForegroundColor Green
Write-Host "Luaran di results\:" -ForegroundColor Green
Write-Host "  table2.md, table2_terbaik.md           tabel utama + uji bootstrap"
Write-Host "  delta_sweep.csv                        sweep delta_max"
Write-Host "  fig4_*.csv, fig5_*.csv                 data Gambar 4 dan 5"
Write-Host "  fig3_delta_sweep.png                   grafik"
Write-Host "  fig4_input_warm.png"
Write-Host "  fig5_gt_frequency.png"
Write-Host "  studi_kasus.md                         contoh satu user dari ujung ke ujung"
Write-Host ""
Write-Host "Aplikasi: app\assets\ diperbarui. Jalankan dari akar repo:" -ForegroundColor Green
Write-Host "  & `$PY -m streamlit run app/streamlit_app.py"
