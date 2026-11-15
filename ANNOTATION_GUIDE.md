# WCID annotation guide (Devin)

You are completing the annotations for the **496 clean WCID images** (206 test + 290 validation, PMMA excluded, no external images). Every image needs the same **12 fields**. Most cells are already filled from earlier labels and shown pre-selected; your job is to fill the blanks and to correct (with a short note) any existing label you are confident is wrong. Images are face-blurred copies, **do not copy, share, upload, screenshot or post them anywhere**. Do not look up where an image came from.

Images: the face-blurred images are in the private repo `samir-shah-ahmed/maid-final-results`, folder `wcid_images_blurred/<image_id>.jpg` (see SETUP_FOR_DEVIN.md).

## Files
- `wcid_496_annotations_prefilled.csv`: the 496 rows, with existing values. Columns: `image_id, group_id, split`, then for each field `<field>` and `<field>_source` (`human` / `consensus` / blank; you add `devin`), then `devin_notes` and `disagree_with_existing`.
- `validate_annotations.py`: run on your returned CSV before you send it back (`python validate_annotations.py your_file.csv`). It checks the 496 IDs, allowed values, subtype vs device_type and bbox format, and lists every change you made.
- `SETUP_FOR_DEVIN.md`: how to run the annotator app, and how to export your labels to the returned CSV.

## The 12 fields and allowed values
1. `device_type`: manual, powered, other_aid, ambiguous, unclear
2. `occupied`: yes, no
3. `propulsion`: self, attendant, not_applicable, unclear
4. `occlusion`: none, partial, heavy
5. `viewpoint`: front, rear, side, three-quarter
6. `lighting`: daylight, shade, indoor, low_light
7. `setting`: curb, vehicle, sidewalk, indoor, other
8. `control`: joystick, attendant_control, push_rims, tiller, none_visible, unknown
13. `chair_subtype`, **depends on `device_type`**:
    - manual: manual_standard, negative_camber, transport_attendant, tilt_recline, bariatric, unknown
    - powered: power_standard, power_tilt_recline, unknown
    - other device types have no subtype (leave blank)
17. `exclude`: blank (= keep the image) or one of child, clinical_setting, identifiable_person, not_a_photo, license_concern, duplicate
18. `face_blur_missed`: `true` or `false` (`true` if a face is still recognisable in the blurred image)
19. `bbox`: JSON list of `[x,y,w,h]` boxes in 0..1 image coordinates around the mobility device, or `[]` for no box

No other label fields exist in this pass. (size, weather, environment, ramp, drive wheels, securement and device use case are **not** annotated.)

## Field definitions
The annotator schema (`server/schema.json`) defines two of the fields; copied here verbatim:

**control**
  - `joystick`: a powered-chair joystick / hand control is visible (usually on an armrest)
  - `attendant_control`: a rear/attendant joystick or the push handles are being used by a second person to steer the device
  - `push_rims`: hand rims on the large wheels are visible and are the user's means of propulsion (manual chair, no attendant steering)
  - `tiller`: handlebar tiller steering of a mobility scooter
  - `none_visible`: the device's control is not in view or the device has none (e.g. walker, ambiguous look-alike)
  - `unknown`: cannot be determined from the photo

**chair_subtype**
  - `manual_standard`: manual: standard manual wheelchair. Merged category for this pass: it replaces the former standard_folding and lightweight_rigid options (earlier labels with either value are read as manual_standard)
  - `negative_camber`: manual: negative camber (wheels angled in at the top / out at the ground; sports/active chairs - distinct from a plain manual_standard frame)
  - `transport_attendant`: manual: transport / attendant-propelled chair (small rear wheels, no push rims; pushed by a second person)
  - `tilt_recline`: manual: tilt-in-space or reclining chair (large padded seat and headrest, tilt mechanism)
  - `bariatric`: manual: bariatric (visibly extra-wide, heavy-duty frame)
  - `power_standard`: powered: standard power chair (power base, joystick, fixed seat)
  - `power_tilt_recline`: powered: power tilt / recline / elevating seating functions visible (actuators, tilted seat, headrest)
  - `unknown`: cannot tell the subtype from the photo

For the other fields the schema gives only the option names (no definition text). `device_type`: `manual` = non-powered wheelchair, `powered` = powered wheelchair, `other_aid` = scooter / walker / other aid, `ambiguous` = wheeled look-alikes (stroller, shopping cart, office chair, luggage trolley), `unclear` = cannot tell (from the project README). For `occupied`, `propulsion`, `occlusion`, `viewpoint`, `lighting`, `setting` use the plain meaning of the option name, and ask Samir if a case is not obvious rather than guessing. `propulsion=not_applicable` is the schema's own prefill for powered chairs.

## Rules
1. **You may change an existing label when you are confident it is wrong.** Pre-selected values in the app are existing labels (`<field>_source` = `human` or `consensus`). If you change one, your edit is saved as your own event (annotator `devin-wcid`); the original is never overwritten or deleted, and the returned CSV keeps it in `<field>_original`. **Leave a short note in `devin_notes` for every change**, in the form `[field] reason` (e.g. `[occupied] person clearly seated`), or pass the notes to the export script (`--notes`). Do not change a label just because it is borderline: when unsure, keep the existing value.
2. **Consensus images.** 102 images only have a model-consensus-confirmed `device_type` (`device_type_source` = `consensus`) and nothing else. Confirm it (leave it) or change it with a note. Label every other field for them.
3. **Fill every blank cell** unless you genuinely cannot tell. When unsure: use `unknown` (control, chair_subtype) or `unclear` (propulsion, device_type) where the field has it, otherwise leave the cell blank and say why in `devin_notes`. Do not guess. Filling a blank is not a "change" (no note needed).
4. **`chair_subtype` must match `device_type`**: manual images take a manual subtype, powered images a powered subtype. If you change `device_type`, fix `chair_subtype` too. A subtype on a non-manual/powered image is an error.
5. **Where existing annotators disagreed and no resolution exists** (cell blank, `devin_notes` says "existing annotators disagree"), make your own independent call from the image.
6. **Labels never describe identity, age, diagnosis or disability.** Do not use or write such words anywhere, including `devin_notes`. If an image shows a child or an identifiable person, or is a clinical setting or not a photo, set `exclude` accordingly and do not fabricate the other fields.
7. **Face blur:** if any face is still recognisable, `face_blur_missed=true`. Earlier `true` flags are a safety flag: only change one to `false` if you can clearly see the face is fully blurred, and say so in the note.
8. **bbox:** draw one box per device (the device, not the whole scene). Existing boxes are shown; change them only if clearly wrong. Cells with differing earlier boxes are left blank for you to draw.
9. Do not edit `group_id` or `split`, do not add or drop rows, and do not rename columns.
10. Notes go in `devin_notes` (append, keep existing note text). No names, no personal details.

## What the returned CSV contains
For every field: the **final** value `<field>` (yours if you changed or filled it, else the existing one), `<field>_source` (`human` / `consensus` / `devin`), `<field>_original` and `<field>_original_source` (what was there before you), and `<field>_changed` (`true` only when an existing label got a different value). `changes_report.csv` lists every change: `image_id, field, original, original_source, new, devin_note`. The validator reports every change and does not fail because of one.

## Known issues in the prefilled file (do not "fix", just flag)
- **A few images carry an existing human `exclude` although they are in the clean set** (and a few have a blank `device_type`). The `devin_notes` column of the prefilled CSV names them. Look at each one and set `exclude` / `device_type` as you judge, with a note; Samir will review them.
- **Two images have an existing `chair_subtype` that does not match their `device_type`** (powered with an old manual-only value). The subtype cell is blank in the file and the original is in `devin_notes`; label it and flag if `device_type` itself looks wrong.
- **`chair_subtype` is blank for about 40 images** because earlier annotators disagreed (`devin_notes` shows the disagreement). Make your own call.
- **75 images have `face_blur_missed=true`** from earlier annotators (a safety flag, combined across annotators). See rule 7 before clearing one.
- **Manual subtype options changed for this pass:** `standard_folding` and `lightweight_rigid` no longer exist; they are merged into `manual_standard`. Existing prefilled labels with either old value now read `manual_standard` (49 images: 42 were lightweight_rigid, 7 were standard_folding); the original value is kept in the `chair_subtype_prefill_raw` column. Old values are rejected by the validator.

## Returning your work
1. Export your labels to the returned CSV and `changes_report.csv` (see SETUP_FOR_DEVIN.md), or edit the prefilled CSV directly.
2. `python validate_annotations.py wcid_496_annotations_returned.csv` must print `RESULT: PASS`; read its list of changes and check each has a note.
3. Send the CSV (and your `annotations/events/devin-wcid.jsonl` if you used the app) back to Samir through the channel he names. **No images.**
