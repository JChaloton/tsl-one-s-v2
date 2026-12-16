"""Start a long TSL job detached and visible in the Jobs window/page: a thin wrapper of the shared ~/tools/jobwatch/jobrun.py.

usage: jobrun.py NAME [--what "..."] [--log work/x.log] [--env video_trim_gpu|whisper|...] -- CMD ARGS...
Runs in ~/tsl-one-s-v2; a CMD that is a .py file runs with the conda env (default video_trim_gpu); the env's CUDA
libraries are put on LD_LIBRARY_PATH (needed by whisper). Records: ~/.local/state/jobwatch/jobs/.
"""
import os, sys

H = os.path.expanduser('~/tsl-one-s-v2')
a = sys.argv[1:]
if '--' not in a:
    sys.exit(__doc__)
k = a.index('--')
opts = ['--conda' if x == '--env' else x for x in a[:k]]
if '--conda' not in opts:
    opts += ['--conda', 'video_trim_gpu']
os.execv(sys.executable, [sys.executable, os.path.expanduser('~/tools/jobwatch/jobrun.py')] + opts + ['--cwd', H] + a[k:])
