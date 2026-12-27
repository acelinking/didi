$env:PYTHONIOENCODING = "utf-8"
$dir = "C:\Users\admin\Trae\Didi"
$py = Join-Path $dir ".venv\Scripts\python.exe"
$proc = Start-Process -FilePath $py -ArgumentList "-u","-m","uvicorn","didi_taxi.server:app","--host","0.0.0.0","--port","8100" -WorkingDirectory $dir -RedirectStandardOutput "$dir\didi.access.log" -RedirectStandardError "$dir\didi.log" -PassThru
$proc.WaitForExit()
