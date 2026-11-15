# Setup: annotate the 496 WCID images in the MAID annotator

You need two GitHub repos:

| Repo | Visibility | What is in it |
|---|---|---|
| `Mi3-Lab/MAID`, branch **`wcid-annotation-handoff`** | public | the annotator app (schema v7 + handoff mode), config, validator, guide. **No labels, no images.** |
| `samir-shah-ahmed/maid-final-results` (branch `main`) | **PRIVATE** | `wcid_images_blurred/` (496 face-blurred JPGs) and `devin_handoff/` (prefilled labels). Samir must have added you as a collaborator. |

The images and the prefilled labels are lab-internal. Never push them to the public MAID repo or anywhere else, never commit them to the MAID branch, never share them.

## 1. Clone both repos and install
```
git clone --branch wcid-annotation-handoff https://github.com/Mi3-Lab/MAID.git
git clone https://github.com/samir-shah-ahmed/maid-final-results.git
cd MAID
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-blur.txt
```
Python 3.10+.

## 2. Put the private files in place
Run from inside `MAID/`, with `maid-final-results/` next to it:
```
cp ../maid-final-results/devin_handoff/annotator_config/wcid_prefill.csv annotator_config/wcid_prefill.csv
cp ../maid-final-results/devin_handoff/wcid_496_annotations_prefilled.csv .
export WV_BLUR_DIR="$(cd ../maid-final-results/wcid_images_blurred && pwd)"
```
(Windows PowerShell: `Copy-Item ..\maid-final-results\devin_handoff\annotator_config\wcid_prefill.csv annotator_config\`, `Copy-Item ..\maid-final-results\devin_handoff\wcid_496_annotations_prefilled.csv .`, `$env:WV_BLUR_DIR=(Resolve-Path ..\maid-final-results\wcid_images_blurred).Path`.)

These files are git-ignored on this branch; never force-add them: `wcid_prefill.csv`, `wcid_496_annotations_*.csv`, `changes_report.csv`, `notes.csv`, `var/`, `annotations/events/devin-wcid.jsonl`. Do not push the branch with them.

The automatic face blur can miss faces: 75 images carry a `face_blur_missed` flag. Check every image (see ANNOTATION_GUIDE.md).

## 3. Run the annotator (handoff mode)
```
export WV_SCHEMA=annotator_config/schema.wcid_handoff.json     # the 12 fields, handoff_mode=true
export WV_CANDIDATES=annotator_config/candidates_wcid496.csv
export WV_TASK_LIST=annotator_config/wcid_task_list.csv        # the 496-image queue, in file order
export WV_PREFILL=annotator_config/wcid_prefill.csv            # existing labels, shown pre-selected and EDITABLE
export WV_IMAGE_PROXY=0 WV_DB=var/wcid_handoff.db
python -m uvicorn main:app --app-dir server --host 127.0.0.1 --port 8770
```
(PowerShell: `$env:NAME="value"` for each line.) `WV_BLUR_DIR` must still be set in the same shell (step 2).

Open http://127.0.0.1:8770 and sign in with the name **`devin-wcid`** (typing it is the whole login: there is no password on a local run; use exactly this name so none of your earlier labels are touched). One pass shows all 12 fields; press Done after each image. Pre-selected values are existing labels. Change one only when you are confident it is wrong: click the right option and leave a short note `[field] reason` for each change. Edits are saved as your own events under `devin-wcid`; existing events are never rewritten. Done never auto-saves model suggestions. An image you leave untouched keeps its existing values. Annotations save in `var/wcid_handoff.db` as you go; the browser also queues offline. You can stop and resume.

## 4. Export and check
Put your change notes in `notes.csv` (`image_id,field,note`, one line per change), or write `[field] reason` into `devin_notes` of the exported CSV afterwards.
```
python scripts/sync_events.py export --annotator devin-wcid
python scripts/wcid_handoff_export.py --prefilled annotator_config/wcid_prefill.csv --events annotations/events/devin-wcid.jsonl --notes notes.csv --out wcid_496_annotations_returned.csv --changes-out changes_report.csv
python validate_annotations.py wcid_496_annotations_returned.csv --prefilled annotator_config/wcid_prefill.csv
```
The validator must print `RESULT: PASS`; it also lists every change you made. The returned CSV has, per field, the final value plus `<field>_source`, `<field>_original`, `<field>_original_source` and `<field>_changed`; `changes_report.csv` lists `image_id, field, original, original_source, new, devin_note`. Old manual subtypes `standard_folding` / `lightweight_rigid` are rejected (use `manual_standard`).

## 5. Return your work
Send Samir these three files through the private channel he names: `wcid_496_annotations_returned.csv`, `changes_report.csv`, `annotations/events/devin-wcid.jsonl`. **No images. Do not open a PR into `main`, do not push the `wcid-annotation-handoff` branch with data in it.**

## Known limits
Tested on Linux with headless Chrome: server start, task queue, prefill display, edit, Done, export, validator. Not tested: bbox drawing UI, Windows paths, a full 496-image session.
