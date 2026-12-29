"""Precomputed-DFT pool: JSONL schema, loaders, deterministic splits, and the PoolIndex.

JSONL schema (one DFT calculation per line)
-------------------------------------------
Required fields
  id               int     unique within the file (alias: ``uid``). Lines whose id is null are
                           skipped, as are lines with ``ok: false`` or a non-null ``dropped``.
                           If NO line has an id, ids 1..N are assigned in file order.
  lattice          str     "fcc" or "sc"
  a                float   cubic lattice constant in angstrom (alias: ``a_angstrom``)
  atoms            list    [["El", [x, y, z]], ...]  or the string "El x y z; El x y z"
  pressure_GPa     float
  band_gap_eV      float
  magnetic_moment  float   absolute total moment per primitive cell
  band_width_eV    float
Optional fields (used for splits and breakdowns; everything else is ignored)
  key        compound group label used for splitting (default: "<lattice>|<atoms string>")
  structure  structure family, e.g. "perovskite" (default: geometric prototype)
  version    "original" | "same-column swap" | "neighbour swap" | "rearranged" | "normal" | ...
  host       host crystal label
  klass      chemistry class label (dft/ pilot pool), used for breakdowns only
  split      explicit split label ("train", "val", "test_id", "test_rearranged", "test_perovskite");
             overrides the rule-based split
Optional flags (dft/verify.py writes them)
  jump       true: QE switched electronic state next to this size. The line is skipped.
  twin       true: another entry of the same split has practically the same four outputs
  playable   false: must never be the hidden answer of a game
             An entry with ``twin: true`` or ``playable: false`` stays in candidate pools (its
             numbers are right) but is never drawn as the answer.

Files that load unchanged
  benchmark/private/v1/results.jsonl               (Crystal-Bench v1.0; no flags, no split labels)
  benchmark/private/v1/inputs.csv + results.jsonl  (through ``MasterPool.from_csv_results``)
  dft/run/pool.jsonl                               (pilot pool; explicit split labels and flags)

The pilot pool labels compounds train / test_id / test_rearranged / test_perovskite and has no
"val". ``with_splits`` then moves ``frac_val`` of the *train* compounds to "val" by the same hash
rule, so validation games and the forward-physics probe always have a split of their own.

The four outputs are rounded to 2 decimals on load (the precision Crystal-Bench publishes) and
``a`` goes through the same ``f"{a:.3f}"`` round trip that ``inputs.csv`` applies.

PoolIndex is a line-for-line port of ``crystals_mcp.PoolIndex`` that is built from rows in memory
instead of a CSV path. tests/test_masks_and_env.py checks it against the original.
"""
from __future__ import annotations

import argparse
import collections
import csv
import functools
import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

KEYS = ("pressure_GPa", "band_gap_eV", "magnetic_moment", "band_width_eV")

# --- verbatim from crystals_mcp.py -------------------------------------------------------------

VALENCE_E: dict[str, int] = {
    "H": 1,
    "Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1,
    "Be": 2, "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2,
    "Sc": 3, "Y": 3, "La": 3,
    "Ti": 4, "Zr": 4, "Hf": 4,
    "V": 5, "Nb": 5, "Ta": 5,
    "Cr": 6, "Mo": 6, "W": 6,
    "Mn": 7, "Tc": 7, "Re": 7,
    "Fe": 8, "Ru": 8, "Os": 8,
    "Co": 9, "Rh": 9, "Ir": 9,
    "Ni": 10, "Pd": 10, "Pt": 10,
    "Cu": 11, "Ag": 11, "Au": 11,
    "Zn": 12, "Cd": 12, "Hg": 12,
    "B": 3, "Al": 3, "Ga": 3, "In": 3, "Tl": 3,
    "C": 4, "Si": 4, "Ge": 4, "Sn": 4, "Pb": 4,
    "N": 5, "P": 5, "As": 5, "Sb": 5, "Bi": 5,
    "O": 6, "S": 6, "Se": 6, "Te": 6,
    "F": 7, "Cl": 7, "Br": 7, "I": 7,
}

PROTOTYPE_MAP: dict[tuple[str, int, tuple[tuple[float, float, float], ...]], str] = {
    ("fcc", 2, ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))): "rocksalt",
    ("fcc", 2, ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25))): "zincblende",
    ("fcc", 3, ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25), (0.5, 0.5, 0.5))): "halfheusler",
    ("fcc", 3, ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25), (0.75, 0.75, 0.75))): "fluorite",
    ("sc", 2, ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))): "cscl",
    ("sc", 5, ((0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0), (0.5, 0.5, 0.5))): "perovskite",
}

FCC_BASIS = ((0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))


def _nn_frac(lattice: str, positions: list[tuple[float, float, float]]) -> float:
    shifts = FCC_BASIS if lattice == "fcc" else ((0.0, 0.0, 0.0),)
    best2 = float("inf")
    n = len(positions)
    for i in range(n):
        x1, y1, z1 = positions[i]
        for j in range(i, n):
            x2, y2, z2 = positions[j]
            dx0, dy0, dz0 = x2 - x1, y2 - y1, z2 - z1
            for sx, sy, sz in shifts:
                for ix in (-1, 0, 1):
                    dx = dx0 + sx + ix
                    for iy in (-1, 0, 1):
                        dy = dy0 + sy + iy
                        for iz in (-1, 0, 1):
                            dz = dz0 + sz + iz
                            d2 = dx * dx + dy * dy + dz * dz
                            if 1e-9 < d2 < best2:
                                best2 = d2
    return math.sqrt(best2)


def _format_formula(elements: list[str]) -> str:
    counts = collections.Counter(elements)
    parts = []
    seen: set[str] = set()
    for el in elements:
        if el in seen:
            continue
        seen.add(el)
        c = counts[el]
        parts.append(f"{el}{c}" if c > 1 else el)
    return "".join(parts)


# --- per-compound static features, cached so that building an episode pool is cheap -----------

@functools.lru_cache(maxsize=None)
def _static(lattice: str, atoms_str: str) -> tuple[str, str, tuple[str, ...], int, int, float]:
    """(prototype, formula, sorted elements, n_atoms, valence_e, nn_frac) for one compound."""
    parts = [p.strip().split() for p in atoms_str.split(";")]
    elements = [p[0] for p in parts]
    positions = [(float(p[1]), float(p[2]), float(p[3])) for p in parts]
    sorted_pos = tuple(sorted((round(x, 4), round(y, 4), round(z, 4)) for x, y, z in positions))
    proto = PROTOTYPE_MAP.get((lattice, len(parts), sorted_pos), f"{lattice}_{len(parts)}")
    unknown = sorted({e for e in elements if e not in VALENCE_E})
    if unknown:
        raise KeyError(f"Element(s) {unknown} have no entry in VALENCE_E (atoms: {atoms_str!r})")
    val_e = sum(VALENCE_E[e] for e in elements)
    return proto, _format_formula(elements), tuple(sorted(set(elements))), len(elements), val_e, _nn_frac(lattice, positions)


class PoolIndex:
    """Port of crystals_mcp.PoolIndex. ``rows`` are (id, lattice, a_angstrom, atoms_str) in file order."""

    def __init__(self, rows: Iterable[tuple[int, str, float, str]]) -> None:
        self.rows: list[dict[str, Any]] = []
        self.by_id: dict[int, dict[str, Any]] = {}
        self.compounds: list[dict[str, Any]] = []
        self._load(rows)

    @classmethod
    def from_csv(cls, path: str | Path) -> "PoolIndex":
        with open(path, encoding="utf-8") as f:
            return cls([(int(r["id"]), r["lattice"], float(r["a_angstrom"]), r["atoms"]) for r in csv.DictReader(f)])

    def _load(self, rows: Iterable[tuple[int, str, float, str]]) -> None:
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
        for rid, lat, a, atoms_str in rows:
            rid = int(rid)
            lat = lat.strip()
            a = float(a)
            atoms_str = atoms_str.strip()
            proto, formula, elements, n_atoms, val_e, nn = _static(lat, atoms_str)
            nn_dist = round(nn * a, 4)
            vol = round((a ** 3) * (0.25 if lat == "fcc" else 1.0), 3)
            row = {
                "id": rid,
                "lattice": lat,
                "prototype": proto,
                "formula": formula,
                "atoms": atoms_str,
                "elements": list(elements),
                "n_atoms": n_atoms,
                "valence_e": val_e,
                "a": round(a, 3),
                "cell_vol_A3": vol,
                "nn_dist_A": nn_dist,
            }
            self.rows.append(row)
            self.by_id[rid] = row
            grouped[(lat, atoms_str)].append(row)

        for (lat, atoms_str), members in grouped.items():
            members.sort(key=lambda x: x["a"])
            first = members[0]
            a_vals = [m["a"] for m in members]
            a_min, a_max = a_vals[0], a_vals[-1]
            a_mid = round(a_vals[len(a_vals) // 2], 3)
            span_pct = round((a_max / a_min - 1.0) * 100.0, 2) if a_min > 0 else 0.0
            comp = {
                "prototype": first["prototype"],
                "lattice": lat,
                "formula": first["formula"],
                "atoms": atoms_str,
                "elements": first["elements"],
                "n_atoms": first["n_atoms"],
                "valence_e": first["valence_e"],
                "a_min": a_min,
                "a_mid": a_mid,
                "a_max": a_max,
                "a_span_pct": span_pct,
                "cell_vol_mid_A3": members[len(members) // 2]["cell_vol_A3"],
                "nn_dist_mid_A": members[len(members) // 2]["nn_dist_A"],
                "entries": [{"id": m["id"], "a": m["a"]} for m in members],
            }
            self.compounds.append(comp)
        self.compounds.sort(key=lambda c: (c["prototype"], c["formula"], c["atoms"]))

    def query(self, args: dict[str, Any]) -> dict[str, Any]:
        grouped = bool(args.get("grouped", True))
        ids = args.get("ids")
        if ids is not None:
            id_set = {int(i) for i in ids}
            rows = [self.by_id[i] for i in sorted(id_set) if i in self.by_id]
            return {
                "total_matches": len(rows),
                "returned": len(rows),
                "entries": rows,
            }

        el_all = {str(e).strip() for e in (args.get("elements_all") or []) if str(e).strip()}
        el_any = {str(e).strip() for e in (args.get("elements_any") or []) if str(e).strip()}
        el_none = {str(e).strip() for e in (args.get("elements_none") or []) if str(e).strip()}
        lattice = (args.get("lattice") or "").strip().lower() or None
        prototype = (args.get("prototype") or "").strip().lower() or None
        n_atoms = args.get("n_atoms")
        parity = (args.get("valence_parity") or "").strip().lower() or None
        v_min = args.get("valence_min")
        v_max = args.get("valence_max")
        a_min = args.get("a_min")
        a_max = args.get("a_max")
        nn_min = args.get("nn_min")
        nn_max = args.get("nn_max")
        vol_min = args.get("vol_min")
        vol_max = args.get("vol_max")
        formula_sub = (args.get("formula_contains") or "").strip().lower() or None
        sort_by = (args.get("sort_by") or "").strip()
        descending = bool(args.get("descending", False))
        limit = max(1, min(int(args.get("limit", 60)), 450))
        offset = max(0, int(args.get("offset", 0)))

        def match_common(rec: dict[str, Any]) -> bool:
            els = set(rec["elements"])
            if el_all and not el_all.issubset(els):
                return False
            if el_any and not (el_any & els):
                return False
            if el_none and (el_none & els):
                return False
            if lattice and rec["lattice"] != lattice:
                return False
            if prototype and rec["prototype"] != prototype:
                return False
            if n_atoms is not None and rec["n_atoms"] != int(n_atoms):
                return False
            if parity == "odd" and rec["valence_e"] % 2 == 0:
                return False
            if parity == "even" and rec["valence_e"] % 2 != 0:
                return False
            if v_min is not None and rec["valence_e"] < int(v_min):
                return False
            if v_max is not None and rec["valence_e"] > int(v_max):
                return False
            if formula_sub and formula_sub not in rec["formula"].lower() and formula_sub not in rec["atoms"].lower():
                return False
            return True

        if grouped:
            matches = []
            for c in self.compounds:
                if not match_common(c):
                    continue
                if a_min is not None and c["a_max"] < float(a_min):
                    continue
                if a_max is not None and c["a_min"] > float(a_max):
                    continue
                if nn_min is not None and c["nn_dist_mid_A"] < float(nn_min):
                    continue
                if nn_max is not None and c["nn_dist_mid_A"] > float(nn_max):
                    continue
                if vol_min is not None and c["cell_vol_mid_A3"] < float(vol_min):
                    continue
                if vol_max is not None and c["cell_vol_mid_A3"] > float(vol_max):
                    continue
                matches.append(c)
            sort_keys = {
                "a": lambda x: x["a_mid"],
                "a_min": lambda x: x["a_min"],
                "a_max": lambda x: x["a_max"],
                "nn_dist": lambda x: x["nn_dist_mid_A"],
                "cell_vol": lambda x: x["cell_vol_mid_A3"],
                "valence_e": lambda x: x["valence_e"],
                "formula": lambda x: x["formula"],
            }
            if sort_by in sort_keys:
                matches.sort(key=sort_keys[sort_by], reverse=descending)
            sliced = matches[offset : offset + limit]
            return {
                "mode": "grouped",
                "total_matches": len(matches),
                "offset": offset,
                "returned": len(sliced),
                "compounds": sliced,
            }
        else:
            matches = []
            for r in self.rows:
                if not match_common(r):
                    continue
                if a_min is not None and r["a"] < float(a_min):
                    continue
                if a_max is not None and r["a"] > float(a_max):
                    continue
                if nn_min is not None and r["nn_dist_A"] < float(nn_min):
                    continue
                if nn_max is not None and r["nn_dist_A"] > float(nn_max):
                    continue
                if vol_min is not None and r["cell_vol_A3"] < float(vol_min):
                    continue
                if vol_max is not None and r["cell_vol_A3"] > float(vol_max):
                    continue
                matches.append(r)
            sort_keys = {
                "id": lambda x: x["id"],
                "a": lambda x: x["a"],
                "nn_dist": lambda x: x["nn_dist_A"],
                "cell_vol": lambda x: x["cell_vol_A3"],
                "valence_e": lambda x: x["valence_e"],
                "formula": lambda x: x["formula"],
            }
            if sort_by in sort_keys:
                matches.sort(key=sort_keys[sort_by], reverse=descending)
            sliced = matches[offset : offset + limit]
            return {
                "mode": "entries",
                "total_matches": len(matches),
                "offset": offset,
                "returned": len(sliced),
                "entries": sliced,
            }


# --- master pool -------------------------------------------------------------------------------

def atoms_to_str(atoms: Any) -> str:
    """[["El", [x, y, z]], ...] -> "El x y z; ..." exactly as crystals/v1/make_tasks.py writes inputs.csv."""
    if isinstance(atoms, str):
        return atoms.strip()
    return "; ".join(f"{e} {p[0]:g} {p[1]:g} {p[2]:g}" for e, p in atoms)


@dataclass(frozen=True)
class Entry:
    uid: int                 # id in the source file
    lattice: str
    a: float
    atoms: str
    values: tuple[float, float, float, float]   # KEYS order, 2 decimals
    group: str               # compound label used for splitting
    structure: str
    version: str
    host: str
    split: str | None = None
    answerable: bool = True  # may be the hidden answer of a game (False for flagged twins)
    klass: str = ""

    @property
    def ckey(self) -> tuple[str, str]:
        """The compound identity PoolIndex groups by."""
        return (self.lattice, self.atoms)

    def value_dict(self) -> dict[str, float]:
        return dict(zip(KEYS, self.values))


def _clean_value(v: Any) -> float:
    x = round(float(v), 2)
    return x + 0.0  # -0.0 -> 0.0


@dataclass
class SplitRule:
    """Pilot split: two whole kinds of crystal are held out, the rest is split by compound.

    1. structure == ``heldout_structure``            -> "test_perovskite"
    2. ``heldout_version_substr`` in version         -> "test_rearranged"
    3. otherwise, by a hash of (seed, group)         -> "train" / "val" / "test_id"

    The hash makes a compound's split independent of file order and of how many other
    compounds exist, so the split of a compound never changes while the pool is still growing.
    """
    seed: str = "pilot-v1"
    heldout_structure: str = "perovskite"
    heldout_version_substr: str = "rearranged"
    frac_val: float = 0.05
    frac_test_id: float = 0.10
    group_by: str = "group"   # "group" (compound) or "host"

    def _hash(self, e: Entry, salt: str = "") -> float:
        unit = e.host if (self.group_by == "host" and e.host) else e.group
        return int.from_bytes(hashlib.sha256(f"{self.seed}{salt}:{unit}".encode("utf-8")).digest()[:8], "big") / 2.0 ** 64

    def is_val(self, e: Entry) -> bool:
        """Carve-out used when a file labels compounds "train" but has no "val" label."""
        return self._hash(e, salt="|val") < self.frac_val

    def split_of(self, e: Entry) -> str:
        if self.heldout_structure and e.structure == self.heldout_structure:
            return "test_perovskite"
        if self.heldout_version_substr and self.heldout_version_substr in e.version:
            return "test_rearranged"
        h = self._hash(e)
        if h < self.frac_test_id:
            return "test_id"
        if h < self.frac_test_id + self.frac_val:
            return "val"
        return "train"


class MasterPool:
    """All usable DFT entries, grouped by compound, with a split label per entry."""

    def __init__(self, entries: Sequence[Entry]) -> None:
        uids = [e.uid for e in entries]
        if len(set(uids)) != len(uids):
            dup = [u for u, c in collections.Counter(uids).items() if c > 1][:5]
            raise ValueError(f"Duplicate ids in pool: {dup}")
        self.entries: list[Entry] = sorted(entries, key=lambda e: e.uid)
        self.by_uid: dict[int, Entry] = {e.uid: e for e in self.entries}
        self.compounds: dict[tuple[str, str], list[Entry]] = collections.defaultdict(list)
        for e in self.entries:
            self.compounds[e.ckey].append(e)
        for members in self.compounds.values():
            members.sort(key=lambda e: (e.a, e.uid))
        for ckey in self.compounds:
            _static(*ckey)  # fail early on unknown elements

    # ---- loading ----
    @classmethod
    def from_records(cls, records: Iterable[dict[str, Any]]) -> "MasterPool":
        records = list(records)
        auto_id = all(r.get("id", r.get("uid")) is None for r in records)
        entries: list[Entry] = []
        for n, r in enumerate(records, start=1):
            rid = n if auto_id else r.get("id", r.get("uid"))
            if rid is None or r.get("ok") is False or r.get("dropped") or r.get("jump"):
                continue
            if any(r.get(k) is None for k in KEYS):
                continue
            lattice = str(r["lattice"]).strip()
            a = float(f"{float(r['a'] if 'a' in r else r['a_angstrom']):.3f}")
            atoms = atoms_to_str(r["atoms"])
            values = tuple(_clean_value(r[k]) for k in KEYS)
            values = (values[0], values[1], abs(values[2]), values[3])
            proto = _static(lattice, atoms)[0]
            entries.append(Entry(
                uid=int(rid), lattice=lattice, a=a, atoms=atoms, values=values,  # type: ignore[arg-type]
                group=str(r.get("key") or f"{lattice}|{atoms}"),
                structure=str(r.get("structure") or proto),
                version=str(r.get("version") or ""),
                host=str(r.get("host") or ""),
                split=(str(r["split"]) if r.get("split") else None),
                answerable=(r.get("playable") is not False) and not r.get("twin"),
                klass=str(r.get("klass") or ""),
            ))
        return cls(entries)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "MasterPool":
        with open(path, encoding="utf-8") as f:
            return cls.from_records(json.loads(line) for line in f if line.strip())

    @classmethod
    def from_csv_results(cls, inputs_csv: str | Path, results_path: str | Path) -> "MasterPool":
        """Crystal-Bench layout: the pool is exactly the rows of inputs.csv, values come from results."""
        results_path = Path(results_path)
        by_id: dict[int, dict[str, Any]] = {}
        if results_path.suffix == ".json":
            raw = json.loads(results_path.read_text(encoding="utf-8"))
            by_id = {int(k): dict(v) for k, v in raw.items()}
        else:
            for line in results_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("id") is not None:
                        by_id[int(r["id"])] = r
        records = []
        with open(inputs_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rid = int(row["id"])
                res = by_id[rid]
                rec = {k: res.get(k) for k in ("key", "structure", "version", "host", "split", "klass", "twin", "jump", "playable", "ok", "dropped")}
                rec.update({k: res[k] for k in KEYS})
                rec.update(id=rid, lattice=row["lattice"], a=float(row["a_angstrom"]), atoms=row["atoms"])
                records.append(rec)
        return cls.from_records(records)

    # ---- splits ----
    def with_splits(self, rule: SplitRule | None = None, override: bool = False) -> "MasterPool":
        """Return a pool in which every entry has a split (explicit labels win unless override).

        If the file labels compounds "train" but has no "val" label, ``rule.frac_val`` of those
        explicitly labelled train compounds is moved to "val" (``SplitRule.is_val``, a hash of the
        compound label, so it does not depend on which other compounds are in the file).
        """
        rule = rule or SplitRule()
        carve = not override and rule.frac_val > 0 and not any(e.split == "val" for e in self.entries)
        out = []
        for e in self.entries:
            if e.split is None or override:
                e = Entry(**{**e.__dict__, "split": rule.split_of(e)})
            elif carve and e.split == "train" and rule.is_val(e):
                e = Entry(**{**e.__dict__, "split": "val"})
            out.append(e)
        return MasterPool(out)

    def compounds_in(self, *splits: str) -> list[tuple[str, str]]:
        """Compounds whose every entry is in one of ``splits``, in a canonical order."""
        want = set(splits)
        return sorted(ck for ck, members in self.compounds.items() if all(m.split in want for m in members))

    def split_counts(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for ck, members in self.compounds.items():
            for s in {m.split or "unassigned" for m in members}:
                d = out.setdefault(s, {"compounds": 0, "entries": 0})
                d["compounds"] += 1
                d["entries"] += sum(1 for m in members if (m.split or "unassigned") == s)
        return dict(sorted(out.items()))

    def overlap_with(self, other: "MasterPool", splits: Sequence[str] | None = None) -> list[tuple[str, str]]:
        """Compounds present in both pools (used to keep Crystal-Bench v1.0 out of training)."""
        mine = set(self.compounds_in(*splits)) if splits else set(self.compounds)
        return sorted(mine & set(other.compounds))

    def to_records(self) -> list[dict[str, Any]]:
        return [
            {"id": e.uid, "lattice": e.lattice, "a": e.a, "atoms": e.atoms, **e.value_dict(),
             "key": e.group, "structure": e.structure, "version": e.version, "host": e.host, "klass": e.klass,
             "split": e.split, "playable": e.answerable}
            for e in self.entries
        ]

    def write_jsonl(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r in self.to_records():
                f.write(json.dumps(r) + "\n")


# --- synthetic pool for tests and dry runs -----------------------------------------------------

_SITES = {
    "rocksalt": ("fcc", [(0, 0, 0), (0.5, 0.5, 0.5)]),
    "zincblende": ("fcc", [(0, 0, 0), (0.25, 0.25, 0.25)]),
    "cscl": ("sc", [(0, 0, 0), (0.5, 0.5, 0.5)]),
    "fluorite": ("fcc", [(0, 0, 0), (0.25, 0.25, 0.25), (0.75, 0.75, 0.75)]),
    "halfheusler": ("fcc", [(0, 0, 0), (0.25, 0.25, 0.25), (0.5, 0.5, 0.5)]),
    "perovskite": ("sc", [(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]),
}
_CATIONS = ["Li", "Na", "K", "Mg", "Ca", "Sr", "Ba", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Al", "Ga", "In", "Zr", "Nb"]
_ANIONS = ["O", "S", "Se", "Te", "N", "P", "As", "Sb", "F", "Cl", "Br", "I", "C"]
_VERSIONS = ["original", "same-column swap", "neighbour swap", "rearranged"]


def make_synthetic_records(n_compounds: int = 60, seed: int = 0, per_compound: int = 3) -> list[dict[str, Any]]:
    """A fake pool with the real schema. The numbers are a smooth made-up function, not physics.

    Outputs depend on the composition and on ``a`` so that a model could in principle learn them,
    which is all the unit tests and dry runs need.
    """
    rng = random.Random(f"synthetic:{seed}")
    protos = list(_SITES)
    seen: set[tuple[str, str]] = set()
    records: list[dict[str, Any]] = []
    uid = 0
    tries = 0
    while len(seen) < n_compounds and tries < 100 * n_compounds:
        tries += 1
        proto = protos[len(seen) % len(protos)]
        lattice, sites = _SITES[proto]
        if proto in ("rocksalt", "zincblende", "cscl"):
            els = [rng.choice(_CATIONS), rng.choice(_ANIONS)]
        elif proto == "fluorite":
            x = rng.choice(_ANIONS)
            els = [rng.choice(_CATIONS), x, x]
        elif proto == "halfheusler":
            els = [rng.choice(_CATIONS), rng.choice(_CATIONS), rng.choice(_ANIONS)]
        else:
            x = rng.choice(["O", "F", "Cl"])
            els = [rng.choice(_CATIONS), rng.choice(_CATIONS), x, x, x]
        atoms = [[e, list(p)] for e, p in zip(els, sites)]
        atoms_str = atoms_to_str(atoms)
        if (lattice, atoms_str) in seen:
            continue
        seen.add((lattice, atoms_str))
        val = sum(VALENCE_E[e] for e in els)
        a_eq = round((3.6 if lattice == "sc" else 4.6) + 0.04 * val + rng.uniform(-0.3, 0.6), 3)
        bulk = 40.0 + 6.0 * (val % 9) + rng.uniform(0, 30)
        gap0 = max(0.0, rng.uniform(-1.5, 4.0)) if val % 2 == 0 else 0.0
        mag0 = rng.choice([0.0, 0.0, 0.0, 1.0, 2.0, 3.0]) if any(e in ("Cr", "Mn", "Fe", "Co", "Ni", "V") for e in els) else 0.0
        width0 = 3.0 + 0.4 * (val % 7) + rng.uniform(0, 4)
        version = _VERSIONS[len(seen) % len(_VERSIONS)]
        for _ in range(per_compound):
            uid += 1
            strain = rng.uniform(-0.05, 0.05)
            a = round(a_eq * (1 + strain), 3)
            eta = a_eq / a
            records.append({
                "id": uid, "lattice": lattice, "a": a, "atoms": atoms,
                "pressure_GPa": round(1.5 * bulk * (eta ** 7 - eta ** 5), 2),
                "band_gap_eV": round(max(0.0, gap0 * (1 - 2.0 * strain)), 2),
                "magnetic_moment": round(max(0.0, mag0 * (1 + 1.5 * strain)), 2),
                "band_width_eV": round(width0 * eta ** 2, 2),
                "key": f"{lattice} {' '.join(els)}", "structure": proto, "version": version,
                "host": f"{proto} {' '.join(dict.fromkeys(els))}",
            })
    rng.shuffle(records)
    for i, r in enumerate(records, start=1):
        r["id"] = i
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description="Pool utilities: write a synthetic pool, convert Crystal-Bench files, or print split counts.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mock", help="write a synthetic pool JSONL")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--n-compounds", type=int, default=60)
    m.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("convert", help="inputs.csv + results.jsonl -> pool JSONL")
    c.add_argument("--inputs", type=Path, required=True)
    c.add_argument("--results", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("splits", help="print split counts for a pool JSONL")
    s.add_argument("--pool", type=Path, required=True)
    s.add_argument("--split-seed", default="pilot-v1")
    args = ap.parse_args()
    if args.cmd == "mock":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            for r in make_synthetic_records(args.n_compounds, args.seed):
                f.write(json.dumps(r) + "\n")
        print(f"wrote {args.out}")
    elif args.cmd == "convert":
        MasterPool.from_csv_results(args.inputs, args.results).write_jsonl(args.out)
        print(f"wrote {args.out}")
    else:
        pool = MasterPool.from_jsonl(args.pool).with_splits(SplitRule(seed=args.split_seed))
        print(json.dumps(pool.split_counts(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
