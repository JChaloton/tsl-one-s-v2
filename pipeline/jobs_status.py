"""The jobs view (what runs, how far it is, restarts, memory, GPU) is now the shared tool ~/tools/jobwatch, used by
every project. This project's own progress lines (matcher cycle, after-review update, checks) are in ../.jobwatch.py.

usage: jobs_status.py [--watch [S] | --json]     same as `~/tools/jobwatch/jobwatch.py`
review/serve.py imports collect() from here for its /jobs page.
"""
import os, sys

sys.path.insert(0, os.path.expanduser('~/tools/jobwatch'))
from jobwatch import collect, text, main  # noqa: E402,F401

if __name__ == '__main__':
    main(sys.argv[1:])
