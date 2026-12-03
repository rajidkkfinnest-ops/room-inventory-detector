# Labeling guide

Consistent labels matter more than more labels. Every annotator follows these rules.

**Tool:** Roboflow (free tier) or CVAT → export as **YOLOv8** format.
**Box type:** axis-aligned rectangle, tight around the visible object.

## Classes

| ID | Class | Includes | Excludes |
|---|---|---|---|
| 0 | `chair` | dining, plastic, office, armchair (single-seat), stool with backrest | stools without backrest, benches |
| 1 | `sofa` | 2+ seat sofas, sectional (one box per continuous unit), diwan/settee | single armchairs → `chair` |
| 2 | `bed` | bed frame + mattress as one box, cots | mattress lying on floor alone |
| 3 | `table` | dining, coffee, side, study desk, dressing table | TV stand cabinets, kitchen counters |
| 4 | `tv` | TV / large monitor on wall or stand, on or off | laptops, small PC monitors on desks |
| 5 | `wardrobe` | almirah (steel or wood), built-in cupboard with doors, closets | open shelves, kitchen cabinets |
| 6 | `refrigerator` | single/double door fridge | mini cooler boxes |
| 7 | `washing_machine` | front and top load | dryers stacked → still `washing_machine` |
| 8 | `fan` | ceiling fan (box around hub + blades), pedestal / table / wall fans | exhaust fans in windows |

## Edge cases

1. **Partly hidden (occluded):** label it if you can tell what it is and **≥ 30%** is visible. Box only the visible part.
   Chairs tucked under a table: label each chair whose back or seat is visible.
2. **Cut off at the image edge (truncated):** label it if ≥ 30% is in frame; the box ends at the image border.
3. **Mirror reflections:** **do not label.** They would be double-counted in the inventory.
   Same for objects on a TV screen, in photos or posters.
4. **Through a doorway into another room:** label if it meets rule 1 — the model must still see it; counting rules are a product decision, not a labeling one.
5. **Stacked identical items** (stacked plastic chairs): one box per item whose outline you can separate; if you can't, one box around the stack and add the tag `stacked` in Roboflow.
6. **Too small:** skip objects smaller than about **15 × 15 px** at original resolution.
7. **Unsure which class:** skip it and leave a comment in the tool; don't guess.

## Workflow

- Aim for **≥ 100 boxes per class** across the whole dataset (check with `python training/split_dataset.py`).
- After labeling a batch of 20 images, a second person reviews 5 of them at random.
- Keep raw photos in `datasets/raw/<source>/` — never commit them (they're in `.gitignore`). Remove faces / personal documents if visible, or blur them before upload.
