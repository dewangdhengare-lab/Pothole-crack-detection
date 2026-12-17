---
name: assignment-validator
description: >-
  Validate and audit the Pothole & Road Crack Detection project against every
  technical requirement, metric target, submission artifact, and rejection rule
  in ML_Assignment_Pothole.pdf (BERAM PVT LTD Round 2). Use this skill whenever
  the user asks to validate, audit, check, verify, or score the project against
  the assignment PDF, check readiness before submission, or verify what aims and
  targets are satisfied.
---

# Assignment Validator (BERAM PVT LTD — Round 2)

Audit the workspace against `ML_Assignment_Pothole.pdf` and produce a clear **PASS / PARTIAL / FAIL** report covering automated repository checks, model metrics, live app functionality, and manual submission items.

## Validation Workflow

1. **Run the automated audit script** from the project root:
   ```powershell
   .\venv\Scripts\python.exe .agents\skills\assignment-validator\scripts\validate_assignment.py
   ```
   (If a live URL is deployed, optionally pass `--live-url https://...` to also verify the remote `/health` endpoint.)

2. **Review each rubric & rejection criterion** from `ML_Assignment_Pothole.pdf`:
   - **Datasets (10%):** Dataset names, licences, and combination rationale documented in `README.md` / `training_report.md`.
   - **Data Split:** 70% train / 20% val / 10% test, split before processing without cross-split leakage.
   - **Model & Training (25%):** 2-class segmentation masks (`0=pothole`, `1=crack`), COCO pretrained (not trained from zero), `>= 50` epochs with stopping reason, required augmentations (flip, mosaic, brightness/contrast, scale, motion blur), and **per-class** test Mask mAP@50 (`>= 50%` target, `> 65%` strong) and Mask mAP@50-95.
   - **Training Submission Files:** `results.png`, `confusion_matrix.png`, `val_predictions.jpg`, `best.pt`, `training_report.md`.
   - **Live System (30%):** Live phone camera (`>= 5 FPS`), mask overlay, GPS capture, severity (`minor`/`moderate`/`severe`), duplicate-report suppression, live map dashboard (`< 3s`, no page refresh, clickable pins), still-image upload, `/predict` API.
   - **Real Road Test (15%):** Safe `>= 500 m` walk with honest `found`, `missed`, and `wrong alerts` counts in `README.md`.
   - **Code Quality & Git (10%):** Public GitHub repo, multiple regular commits (not one final commit), clean `README.md` + `requirements.txt`.
   - **Submission Deliverables:** Public deployed live HTTPS link, 3–5 min side-by-side real-road demo video, and Google Form submitted before **19 Dec 2026, 10:00 AM IST**.
   - **Bonus (10%):** Offline queue, face/plate blur, on-device ONNX/TFLite, road health map, mobile-friendly UI.

3. **Report format:**
   Present a concise status table grouped into:
   - **Passed (Verified)**
   - **Action Needed Before Submission** (with exact commands/fixes)
   - **Rejection-Risk Check** (explicitly confirm none of the PDF's automatic rejection triggers apply)
