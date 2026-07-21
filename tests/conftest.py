import os
import sys

# Deliberate workaround, do not remove: without tests/ on sys.path, the
# cross-module test import `from test_pc_connect import ...` (used elsewhere
# in the suite) fails with ModuleNotFoundError, since pytest's default
# rootdir-relative import mode does not put tests/ itself on sys.path.
sys.path.insert(0, os.path.dirname(__file__))
