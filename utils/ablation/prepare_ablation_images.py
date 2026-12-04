#!/usr/bin/env python3
"""Copy downloaded ablation results and merge resume backups into their iteration.

Example:
    python utils/ablation/prepare_ablation_images.py ./downloads/ablation ./downloads/ablation_prepared

The destination must not exist. Source files are never modified.
Backups only fill missing image files; current iteration files take precedence.
Only Python's standard library is needed (Python >= 3.10).
"""

import argparse
import re
import shutil
from collections import defaultdict
from pathlib import Path


# Matches backup_iteration_directories() in training/noisy_student.py.
BACKUP_RE = re.compile(r"(?P<iteration>[0-9]+)_backup_[0-9]{8}_[0-9]{6}_[0-9]{6}")


def find_backups(source):
    """Group backups by their numeric iteration path, within each ablation/seed."""
    groups = defaultdict(list)
    for iteration_dir in sorted((source / "noisy_student").glob("*/seed_*/iteration")):
        if not iteration_dir.is_dir():
            continue
        for backup in sorted(iteration_dir.iterdir()):
            match = BACKUP_RE.fullmatch(backup.name)
            if match and backup.is_dir():
                current = iteration_dir.relative_to(source) / match["iteration"]
                groups[current].append(backup)
    return groups


def merge_folder(source, destination):
    """Copy only missing files from a backup image folder recursively."""
    if not source.is_dir():
        return 0
    destination.mkdir(parents=True, exist_ok=True)
    copied = 0
    for file in sorted(source.rglob("*")):
        target = destination / file.relative_to(source)
        if file.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif file.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)
            copied += 1
    return copied


def prepare_ablation(source, destination):
    source = Path(source).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"Quellordner existiert nicht: {source}")
    if destination == source or destination.is_relative_to(source):
        raise ValueError("Der Zielordner muss ausserhalb des Quellordners liegen.")
    if destination.exists():
        raise ValueError(f"Zielordner existiert bereits. Bitte einen neuen Namen waehlen: {destination}")

    groups = find_backups(source)
    backup_paths = {backup for backups in groups.values() for backup in backups}

    def ignore_backups(directory, names):
        # Backups are merged from the original below, avoiding a redundant copy.
        return [name for name in names if Path(directory) / name in backup_paths]

    print(f"Kopiere Ablation nach: {destination}", flush=True)
    # Copy file contents independently; links in the result must not point back
    # into the original where merging could otherwise change source files.
    shutil.copytree(source, destination, ignore=ignore_backups)
    merged_files = 0
    for current, backups in sorted(groups.items()):
        target = destination / current
        target.mkdir(parents=True, exist_ok=True)

        # Current images always win; newest backups fill gaps first.
        for backup in sorted(backups, reverse=True):
            for folder in ("val_images", "prediction", "pseudo_label"):
                merged_files += merge_folder(backup / folder, target / folder)
        print(f"Zusammengefuehrt: {current} ({len(backups)} Backup(s))")

    print(f"Fertig. {len(groups)} Iteration(en), {merged_files} Datei-Kopien aus Backups. Ziel: {destination}")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Heruntergeladener gesamter Ablation-Ordner")
    parser.add_argument("destination", type=Path, help="Neuer Ordner fuer die vorbereitete Kopie")
    args = parser.parse_args()
    try:
        prepare_ablation(args.source, args.destination)
    except (OSError, ValueError, shutil.Error) as error:
        parser.exit(1, f"Fehler: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nAbgebrochen. Die Quelle ist unveraendert. Fuer einen neuen Lauf ein neues Ziel waehlen.\n")


if __name__ == "__main__":
    main()
