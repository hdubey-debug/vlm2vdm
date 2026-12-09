"""The tests run on an uninstalled checkout: the repository root is put on sys.path."""
import os
import sys

RELEASE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RELEASE_ROOT not in sys.path:
    sys.path.insert(0, RELEASE_ROOT)
