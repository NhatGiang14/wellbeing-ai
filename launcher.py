import subprocess
import sys
import os
import webbrowser
import time

current_dir = os.path.dirname(os.path.abspath(__file__))
app_path = os.path.join(current_dir, 'app.py')

process = subprocess.Popen(
    [sys.executable, '-m', 'streamlit', 'run', app_path,
     '--server.headless', 'true'],
    cwd=current_dir
)

time.sleep(3)
webbrowser.open('http://localhost:8501')
process.wait()