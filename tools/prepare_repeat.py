"""Create a fresh experiment copy without modifying delivered results."""
import argparse
import json
import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--destination', type=Path, required=True)
args = p.parse_args()
destination = args.destination.resolve()
if destination.exists():
    raise FileExistsError('Destination must be new; existing results will not be overwritten')
if destination.is_relative_to(root):
    raise ValueError('Choose a sibling directory, not a child of the source project')


def ignore(directory, names):
    relative = Path(directory).resolve().relative_to(root)
    omitted = {n for n in names if n.startswith('.venv') or n in {'__pycache__', '.pytest_cache', '.git'}}
    if relative == Path('.'):
        omitted |= {'experiments', 'reports', 'logs', 'docs'}
    if relative == Path('data'):
        omitted |= {'processed', 'datasets'}
    return omitted


shutil.copytree(root, destination, ignore=ignore)
(destination/'experiments').mkdir()
(destination/'reports').mkdir()
if (root/'experiments/release_gate.json').exists():
    shutil.copy2(root/'experiments/release_gate.json', destination/'experiments/release_gate.json')
print(destination)
