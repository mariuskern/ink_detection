"""Löscht alle .pt-Dateien im angegebenen Ordner und seinen Unterordnern."""

import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("ordner", type=Path, help="Ordner mit den Checkpoints")
parser.add_argument("--dry-run", action="store_true", help="Nur anzeigen, was gelöscht werden würde")
args = parser.parse_args()

ordner = args.ordner.absolute()

if not ordner.is_dir():
    parser.error(f"Kein gültiger Ordner: {ordner}")

if ordner.resolve(strict=True) != ordner:
    raise ValueError("Ordnerpfad enthält Symlinks oder Umwege")

for datei in ordner.rglob("*.pt"):
    if datei.is_symlink():
        continue

    if not datei.resolve(strict=True).is_relative_to(ordner):
        continue

    if datei.is_file():
        print(f"{'Würde löschen' if args.dry_run else 'Lösche'}: {datei}")
        if not args.dry_run:
            datei.unlink()
