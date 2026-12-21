"""Persistent user configuration and destination-plate usage state."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence


PLATE_ROWS = "ABCDEFGHIJKLMNOP"
PLATE_COLUMNS = range(1, 25)


def destination_geometry(plate_size=384):
    if int(plate_size) == 96:
        return "ABCDEFGH", range(1, 13)
    if int(plate_size) == 384:
        return PLATE_ROWS, PLATE_COLUMNS
    raise ValueError("Destination plate size must be 96 or 384.")


def destination_wells(plate_size=384, *, column_major=False) -> List[str]:
    rows, columns = destination_geometry(plate_size)
    if column_major:
        return ["{}{:02d}".format(row, column) for column in columns for row in rows]
    return ["{}{:02d}".format(row, column) for row in rows for column in columns]


def all_384_wells() -> List[str]:
    return destination_wells(384)


def load_json(path: Path, default: Dict) -> Dict:
    path = Path(path)
    if not path.exists():
        return dict(default)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return dict(default)
    return value if isinstance(value, dict) else dict(default)


def save_json(path: Path, value: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def plate_wells(state: Dict, plate_name: str) -> Dict[str, Dict]:
    plates = state.setdefault("plates", {})
    plate = plates.setdefault(plate_name, {"wells": {}})
    return plate.setdefault("wells", {})


def next_unused_wells(state: Dict, plate_name: str, count: int, plate_size=384) -> List[str]:
    used = plate_wells(state, plate_name)
    return [well for well in destination_wells(plate_size) if well not in used][: max(1, count)]


def unused_wells_from(state: Dict, plate_name: str, start_well: str, count: int, plate_size=384) -> List[str]:
    """Return unused wells at or after a user-selected destination starting well."""
    wells = destination_wells(plate_size)
    normalized = str(start_well).strip().upper()
    if normalized not in wells:
        raise ValueError("Destination starting well must be a valid {}-well position (A01–{}).".format(plate_size, wells[-1]))
    used = plate_wells(state, plate_name)
    if normalized in used:
        raise ValueError(
            "{} is already recorded as used on {}. Choose an unused starting well or start a fresh plate.".format(
                normalized, plate_name
            )
        )
    start = wells.index(normalized)
    result = [well for well in wells[start:] if well not in used][: max(1, count)]
    if len(result) < max(1, count):
        raise ValueError("Not enough unused wells remain at or after {} for {} destination wells.".format(normalized, count))
    return result


def occupied_destination_wells(state: Dict, plate_name: str, storage_items=(), ignore_ids=()):
    """Usage and reservations belonging to the current physical plate."""
    used = set(state.get("plates", {}).get(plate_name, {}).get("wells", {}))
    released = set(state.get("released_storage_reservations", {}).get(plate_name, []))
    ignored = set(ignore_ids) | released
    for item in storage_items:
        if item.get("destination_plate_name") == plate_name and item.get("id") not in ignored:
            used.update(item.get("destination_wells", []))
    return used


def clear_plate(state: Dict, plate_name: str, storage_items=()) -> bool:
    """Start a fresh plate, retaining stored runs but releasing old reservations."""
    plates = state.setdefault("plates", {})
    changed = plate_name in plates
    plates.pop(plate_name, None)
    reservations = {item["id"] for item in storage_items
                    if item.get("destination_plate_name") == plate_name and item.get("id")}
    if reservations:
        released = state.setdefault("released_storage_reservations", {})
        previous = set(released.get(plate_name, []))
        changed = changed or bool(reservations - previous)
        released[plate_name] = sorted(previous | reservations)
    if changed:
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    return changed


def edit_destination_well(state: Dict, plate_name: str, well: str, label: str, used: bool) -> None:
    """Edit a display label and usage without changing the physical well address."""
    well = well.strip().upper()
    if well not in all_384_wells():
        raise ValueError("Choose a valid destination well (A01–P24).")
    wells = plate_wells(state, plate_name)
    labels = state["plates"][plate_name].setdefault("labels", {})
    if label.strip():
        labels[well] = label.strip()
    else:
        labels.pop(well, None)
    if used:
        wells.setdefault(well, {"transfer_count": 0, "volume_nL": 0})
    else:
        wells.pop(well, None)
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()


def record_transfers(state: Dict, rows: Sequence[Dict[str, object]]) -> None:
    timestamp = datetime.now(timezone.utc).isoformat()
    for row in rows:
        plate_name = str(row["Destination Plate Name"])
        # A new synthesis explicitly reuses this plate name after deletion.
        deleted = state.get('deleted_plates', [])
        if plate_name in deleted:
            deleted.remove(plate_name)
        well = str(row["Destination Well"]).upper()
        volume_nl = int(row["Transfer Volume"])
        wells = plate_wells(state, plate_name)
        entry = wells.setdefault(well, {"transfer_count": 0, "volume_nL": 0})
        entry["transfer_count"] = int(entry.get("transfer_count", 0)) + 1
        entry["volume_nL"] = int(entry.get("volume_nL", 0)) + volume_nl
        entry["last_used_utc"] = timestamp
    state["updated_utc"] = timestamp


def normalize_recent_wells(values: Iterable[str]) -> List[str]:
    valid = set(all_384_wells())
    result = []
    for value in values:
        well = str(value).strip().upper()
        if well in valid and well not in result:
            result.append(well)
    return result


def create_run_output_directory(root: Path, when: Optional[datetime] = None) -> Path:
    """Create a unique date-and-time subfolder beneath the configured output root."""
    root = Path(root)
    timestamp = (when or datetime.now().astimezone()).strftime("%Y-%m-%d_%H-%M-%S")
    candidate = root / timestamp
    suffix = 2
    while candidate.exists():
        candidate = root / "{}_{:02d}".format(timestamp, suffix)
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate
