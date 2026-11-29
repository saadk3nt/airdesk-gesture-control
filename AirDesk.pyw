"""Double-click this file to start AirDesk without a console window.
Messages and errors go to airdesk_data/airdesk.log."""
import os
import runpy
import sys

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
sys.path.insert(0, here)
runpy.run_path(os.path.join(here, "airdesk.py"), run_name="__main__")
