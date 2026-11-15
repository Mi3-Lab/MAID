#!/usr/bin/env python3
"""Validate a returned WCID annotation CSV against the prefilled handoff file.

usage:  python validate_annotations.py [RETURNED.csv] [--prefilled wcid_496_annotations_prefilled.csv] [--strict] [--changes-out FILE.csv]
Defaults: RETURNED = the prefilled file itself (it must pass the integrity checks, with 0 changes).

Existing labels MAY be changed by the annotator. Every change is reported (count per field + full list); changes are not errors.
Errors (exit code 1): wrong ID set / duplicates / missing columns, group_id/split changed, a value outside the allowed options,
chair_subtype not valid for device_type, malformed bbox / booleans, or (when the file has <field>_original / <field>_changed columns)
an _original that does not match the prefilled file or a _changed flag that does not match the real difference.
Warnings (never fail unless --strict): a changed/filled cell whose _source is not 'devin', a change without a '[field] reason' note in
devin_notes, value filled but source blank, soft cross-field oddities, unknown names in disagree_with_existing.
'Change' = a cell that had an existing label (non-blank value; for exclude/face_blur_missed/bbox: non-blank source) now has a different value.
Filling a blank cell is a fill, not a change. Also prints per-field missing counts.
Standard library only."""
import csv, json, sys, os, argparse, collections

HERE = os.path.dirname(os.path.abspath(__file__))
OPTIONS = {
    "device_type": ["manual", "powered", "other_aid", "ambiguous", "unclear"],
    "occupied": ["yes", "no"],
    "propulsion": ["self", "attendant", "not_applicable", "unclear"],
    "occlusion": ["none", "partial", "heavy"],
    "viewpoint": ["front", "rear", "side", "three-quarter"],
    "lighting": ["daylight", "shade", "indoor", "low_light"],
    "setting": ["curb", "vehicle", "sidewalk", "indoor", "other"],
    "control": ["joystick", "attendant_control", "push_rims", "tiller", "none_visible", "unknown"],
    "chair_subtype": None,   # depends on device_type, see SUBTYPES
    "exclude": ["", "child", "clinical_setting", "identifiable_person", "not_a_photo", "license_concern", "duplicate"],
    "face_blur_missed": ["true", "false"],
    "bbox": None,
}
SUBTYPES = {
    "manual": ["manual_standard", "negative_camber", "transport_attendant", "tilt_recline", "bariatric", "unknown"],   # standard_folding / lightweight_rigid were merged into manual_standard: old values are now invalid
    "powered": ["power_standard", "power_tilt_recline", "unknown"],
}
FIELDS = list(OPTIONS)
SOURCES = {"", "human", "consensus", "devin"}
COLS = ["image_id", "group_id", "split"] + [c for f in FIELDS for c in (f, f + "_source")] + ["devin_notes", "disagree_with_existing"]

def read(p):
    with open(p, newline="", encoding="utf-8-sig") as fh:
        rd = csv.DictReader(fh); return rd.fieldnames, list(rd)

def note_of(cell, f):
    return " ".join(seg.split("]", 1)[1].strip() for seg in (cell or "").split(" | ") if seg.startswith(f"[{f}]"))

def bbox_ok(s):
    try: v = json.loads(s)
    except Exception: return "not valid JSON"
    if not isinstance(v, list): return "not a list"
    for b in v:
        if not (isinstance(b, list) and len(b) == 4 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in b)): return f"box {b!r} is not [x,y,w,h] numbers"
        x, y, w, h = b
        if not all(-0.01 <= t <= 1.01 for t in b): return f"box {b!r} outside 0..1 (annotator schema tolerance is -0.01..1.01)"
        if w <= 0 or h <= 0: return f"box {b!r} has non-positive size"
        if x + w > 1.02 or y + h > 1.02: return f"box {b!r} extends past the image"
    return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("returned", nargs="?"); ap.add_argument("--prefilled", default=os.path.join(HERE, "wcid_496_annotations_prefilled.csv")); ap.add_argument("--strict", action="store_true"); ap.add_argument("--changes-out")
    a = ap.parse_args(); ret_path = a.returned or a.prefilled
    errs, warns = [], []
    pcols, pre = read(a.prefilled); rcols, ret = read(ret_path)
    missing_cols = [c for c in COLS if c not in (rcols or [])]
    if missing_cols: errs.append(f"missing columns: {missing_cols}")
    known_extra = {f + s for f in FIELDS for s in ("_original", "_original_source", "_changed")} | {"chair_subtype_prefill_raw"}
    extra_cols = [c for c in (rcols or []) if c not in COLS and c not in known_extra]
    if extra_cols: warns.append(f"extra columns (ignored): {extra_cols}")
    pid = [r["image_id"] for r in pre]; rid = [r.get("image_id", "") for r in ret]
    dup = [k for k, n in collections.Counter(rid).items() if n > 1]
    if dup: errs.append(f"duplicate image_id: {dup[:10]}")
    if set(rid) - set(pid): errs.append(f"{len(set(rid)-set(pid))} unexpected image_id, e.g. {sorted(set(rid)-set(pid))[:5]}")
    if set(pid) - set(rid): errs.append(f"{len(set(pid)-set(rid))} image_id missing, e.g. {sorted(set(pid)-set(rid))[:5]}")
    if len(pid) != 496: errs.append(f"prefilled file has {len(pid)} rows, expected 496")
    P = {r["image_id"]: r for r in pre}
    OLD_SUB = {"standard_folding", "lightweight_rigid"}
    chg = collections.Counter(); fil = collections.Counter(); changes = []
    miss = collections.Counter(); filled_by = collections.defaultdict(collections.Counter)
    for r in ret:
        i = r.get("image_id", ""); p = P.get(i)
        if p is None: continue
        for k in ("group_id", "split"):
            if r.get(k) != p[k]: errs.append(f"{i}: {k} changed ({p[k]!r} -> {r.get(k)!r})")
        dt = r.get("device_type", "")
        dis = {t.split("=")[0].strip() for t in (r.get("disagree_with_existing") or "").replace(",", ";").split(";") if t.strip()}
        for t in dis - set(FIELDS): warns.append(f"{i}: disagree_with_existing names unknown field {t!r}")
        for f in FIELDS:
            v = (r.get(f) or "").strip(); s = (r.get(f + "_source") or "").strip(); pv = (p[f] or ""); ps = p[f + "_source"]
            if r.get(f) is not None and r.get(f) != v: errs.append(f"{i}.{f}: leading/trailing whitespace")
            if s not in SOURCES: errs.append(f"{i}.{f}_source: {s!r} not one of human/consensus/devin/blank")
            # allowed values
            if f == "bbox":
                if v:
                    why = bbox_ok(v)
                    if why: errs.append(f"{i}.bbox: {why}")
            elif f == "chair_subtype":
                if v:
                    if dt not in SUBTYPES: errs.append(f"{i}.chair_subtype={v!r} but device_type={dt!r} has no subtypes")
                    elif v in OLD_SUB: errs.append(f"{i}.chair_subtype={v!r} is a retired value; use manual_standard")
                    elif v not in SUBTYPES[dt]: errs.append(f"{i}.chair_subtype={v!r} not valid for device_type={dt!r} (allowed {SUBTYPES[dt]})")
            elif v != "" and v not in OPTIONS[f]:
                errs.append(f"{i}.{f}={v!r} not an allowed value")
            # change / fill tracking (existing labels are editable)
            existing = (ps != "") if f in ("exclude", "face_blur_missed", "bbox") else (pv != "")
            changed = existing and v != pv
            filled = (not existing) and (v != "" or (f == "exclude" and s != ""))
            if changed:
                chg[f] += 1; changes.append((i, f, pv, ps, v, note_of(r.get("devin_notes", ""), f)))
                if s != "devin": warns.append(f"{i}.{f}: value changed but {f}_source is {s!r} (expected 'devin')")
                if not note_of(r.get("devin_notes", ""), f): warns.append(f"{i}.{f}: changed without a '[{f}] reason' note in devin_notes")
            elif filled:
                fil[f] += 1
                if s == "": warns.append(f"{i}.{f}: filled but {f}_source is blank (use 'devin')")
            if (f + "_original") in (rcols or []):
                if (r.get(f + "_original") or "") != pv: errs.append(f"{i}.{f}_original does not match the prefilled value ({pv!r} vs {r.get(f+'_original')!r})")
                flag = (r.get(f + "_changed") or "").strip().lower()
                if flag not in ("true", "false"): errs.append(f"{i}.{f}_changed must be true/false, got {flag!r}")
                elif (flag == "true") != changed: errs.append(f"{i}.{f}_changed={flag} but the value {'differs from' if changed else 'equals'} the original")
            # missing counts / provenance of new values
            is_missing = (s == "") if f == "exclude" else (v == "")
            if is_missing: miss[f] += 1
            if (v != "" or f == "exclude") and not is_missing: filled_by[f][s or "blank"] += 1
        # soft cross-field oddities
        ctl = (r.get("control") or "")
        if dt == "powered" and ctl in ("push_rims",): warns.append(f"{i}: powered with control=push_rims")
        if dt == "manual" and ctl in ("joystick", "tiller"): warns.append(f"{i}: manual with control={ctl}")
    n = len(ret)
    print(f"file: {ret_path}\nrows: {n}   prefilled reference: {a.prefilled}")
    print("\nper-field missing counts (rows still needing the field):")
    for f in FIELDS: print(f"  {f:18s} missing {miss[f]:4d} / {n}   filled-by {dict(filled_by[f])}")
    print("\nchanges to EXISTING labels (count per field) / blank cells filled:")
    for f in FIELDS: print(f"  {f:18s} changed {chg[f]:4d}   filled {fil[f]:4d}")
    print(f"  TOTAL changed {sum(chg.values())}, filled {sum(fil.values())}")
    if changes:
        print("\nlist of changes (image_id, field: original [source] -> new  | note):")
        for c in changes[:300]: print(f"  {c[0]} {c[1]}: {c[2]!r} [{c[3]}] -> {c[4]!r}  | {c[5] or '(no note)'}")
        if len(changes) > 300: print(f"  ... {len(changes)-300} more (use --changes-out)")
    if a.changes_out:
        with open(a.changes_out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["image_id", "field", "original", "original_source", "new", "devin_note"]); w.writerows(changes)
    print(f"\nwarnings: {len(warns)}"); [print("  W", w) for w in warns[:40]]
    if len(warns) > 40: print(f"  ... {len(warns)-40} more")
    print(f"errors: {len(errs)}"); [print("  E", e) for e in errs[:80]]
    if len(errs) > 80: print(f"  ... {len(errs)-80} more")
    ok = not errs and not (a.strict and warns)
    print("\nRESULT:", "PASS (integrity)" if ok else "FAIL"); return 0 if ok else 1

if __name__ == "__main__": sys.exit(main())
