#!/usr/bin/env python3
"""WCID annotation handoff: turn one annotator's events into the returned CSV + changes_report.csv.

  python scripts/wcid_handoff_export.py --prefilled annotator_config/wcid_prefill.csv \
      --events annotations/events/devin-wcid.jsonl [--annotator devin-wcid] [--notes notes.csv] \
      --out wcid_496_annotations_returned.csv --changes-out changes_report.csv
  (or --db var/wheelview.db instead of --events, to export straight from the running server's database)

Existing labels may be changed. For every field the output has the FINAL value (the annotator's latest value if he set one, else the
existing one) plus, per field: <field>_source (human / consensus / devin), <field>_original, <field>_original_source, <field>_changed.
  * _changed = true  : an existing label (non-blank original) now has a different final value (final source = devin)
  * a blank original filled by the annotator is NOT a change: _changed=false, source=devin
Latest event per (image, field) wins (client ts, then uuid), like wvcore.fold. Events are only READ; nothing is rewritten.
Notes: write '[field] reason' in the devin_notes cell, or pass --notes (CSV image_id,field,note), which is appended as '[field] note'.
Standard library only."""
import argparse, csv, json, sqlite3
FIELDS = ["device_type", "occupied", "propulsion", "occlusion", "viewpoint", "lighting", "setting", "control", "chair_subtype", "exclude", "face_blur_missed", "bbox"]
ALWAYS_SET = ("exclude", "face_blur_missed", "bbox")   # an empty value can be a real label for these; "set" is judged by the source column

def load_events(args):
    ev = []
    if args.db:
        c = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True); c.row_factory = sqlite3.Row
        for r in c.execute("SELECT image_id, annotator, field, value, ts, uuid, kind FROM events WHERE annotator=? ORDER BY seq", (args.annotator,)):
            ev.append({"image_id": r["image_id"], "field": r["field"], "value": json.loads(r["value"]), "ts": r["ts"], "uuid": r["uuid"], "kind": r["kind"]})
    else:
        for line in open(args.events, encoding="utf-8"):
            if line.strip():
                e = json.loads(line)
                if e.get("annotator") == args.annotator: ev.append(e)
    return [e for e in ev if e["kind"] in ("label", "correction")]

def fmt(f, v):
    if f == "face_blur_missed": return "true" if v else "false"
    if f == "bbox": return json.dumps(v, separators=(",", ":"))
    if f == "exclude": return "" if v in (None, "none") else v
    return "" if v is None else str(v)

def note_for(cell, f):
    return " ".join(seg.split("]", 1)[1].strip() for seg in (cell or "").split(" | ") if seg.startswith(f"[{f}]"))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prefilled", required=True); ap.add_argument("--events"); ap.add_argument("--db"); ap.add_argument("--annotator", default="devin-wcid")
    ap.add_argument("--notes"); ap.add_argument("--out", required=True); ap.add_argument("--changes-out", default="changes_report.csv")
    a = ap.parse_args()
    if bool(a.events) == bool(a.db): ap.error("give exactly one of --events / --db")
    latest = {}
    for e in load_events(a):
        k = (e["image_id"], e["field"]); key = (e["ts"], e["uuid"])
        if k not in latest or key > latest[k][0]: latest[k] = (key, e["value"])
    notes = {}
    if a.notes:
        for r in csv.DictReader(open(a.notes, newline="", encoding="utf-8-sig")): notes[(r["image_id"], r["field"])] = r["note"].strip()
    rows = list(csv.DictReader(open(a.prefilled, newline="", encoding="utf-8-sig"))); base_cols = list(rows[0])
    extra = [c for f in FIELDS for c in (f + "_original", f + "_original_source", f + "_changed")]
    done = {i for (i, f), (_, v) in latest.items() if f == "_status" and v == "done"}
    changes, n_fill = [], 0
    for r in rows:
        i = r["image_id"]; dis = []; cell_notes = [t for t in (r["devin_notes"] or "").split(" | ") if t]
        for f in FIELDS:
            old, osrc = r[f], r[f + "_source"]; r[f + "_original"], r[f + "_original_source"], r[f + "_changed"] = old, osrc, "false"
            if (i, f) not in latest: continue
            new = fmt(f, latest[(i, f)][1])
            existing = (osrc != "") if f in ALWAYS_SET else (old != "")
            if existing:
                if new != old:
                    r[f], r[f + "_source"], r[f + "_changed"] = new, "devin", "true"
                    nt = notes.get((i, f), "")
                    if nt: cell_notes.append(f"[{f}] {nt}")
                    changes.append({"image_id": i, "field": f, "original": old, "original_source": osrc, "new": new, "devin_note": nt or note_for(" | ".join(cell_notes), f)})
            elif new != "" or f == "exclude":
                if f == "exclude" and new == "" : r[f + "_source"] = "devin"; n_fill += 1; continue
                r[f], r[f + "_source"] = new, "devin"; n_fill += 1
        r["devin_notes"] = " | ".join(cell_notes)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, base_cols + extra); w.writeheader(); w.writerows(rows)
    with open(a.changes_out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["image_id", "field", "original", "original_source", "new", "devin_note"]); w.writeheader(); w.writerows(changes)
    print(f"annotator={a.annotator} images marked done={len(done)}  blank cells filled={n_fill}  existing labels changed={len(changes)}  -> {a.out}, {a.changes_out}")
if __name__ == "__main__": main()
