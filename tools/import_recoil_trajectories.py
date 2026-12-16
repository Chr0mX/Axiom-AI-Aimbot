#!/usr/bin/env python3
"""Import recoil trajectory data into ``user/weapon_profiles.json``.

    python tools/import_recoil_trajectories.py --source apex_recoil_trajectories.json [--dest user/weapon_profiles.json]
                                               [--force] [--dry-run]

Same logic as the Other page's "Recoil Patterns -> Import from JSON" button (core/recoil_import.py); see
docs/RECOIL_PATTERN.md.  Only auto and burst weapons are imported; the numbers are normalized units, so set
Aim > Recoil Pattern > Recoil Scale for your sensitivity afterwards.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from core.recoil_import import (IMPORT_MODES, MAX_STEPS, convert, run_import,  # noqa: E402,F401 - re-exported
                                summary)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", required=True, help="trajectory JSON file")
    ap.add_argument("--dest", default=None, help="profile file (default: user/weapon_profiles.json)")
    ap.add_argument("--force", action="store_true", help="replace recoil entries that already exist")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args(argv)
    res = run_import(args.source, args.dest, force=args.force, dry_run=args.dry_run)
    if res.error:
        print(f"Import failed: {res.error}", file=sys.stderr)
        return 2
    print(f"Importing {len(res.imports)} weapon(s):")
    for key, recoil in res.imports.items():
        print(summary(key, recoil))
    if res.skipped:
        print(f"Skipped {len(res.skipped)}:")
        for name, why in res.skipped:
            print(f"  {name}: {why}")
    if args.dry_run:
        print("Dry run: nothing written.")
    elif not res.imports:
        print("Nothing to write.")
    else:
        print(f"Written to {res.written}. Now set Aim > Recoil Pattern > Recoil Scale for your sensitivity.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
