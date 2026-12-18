import argparse
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]


def check_file(rel_path: str, min_bytes: int = 1) -> tuple[bool, str]:
    p = ROOT / rel_path
    if not p.is_file():
        return False, f"Missing: {rel_path}"
    size = p.stat().st_size
    if size < min_bytes:
        return False, f"Too small ({size} B): {rel_path}"
    return True, f"OK ({size:,} B): {rel_path}"


def check_dataset_split() -> tuple[bool, str]:
    v2 = ROOT / "data" / "processed" / "road_damage_v2" / "images"
    if not v2.is_dir():
        return False, "Missing data/processed/road_damage_v2"
    counts = {s: len(list((v2 / s).glob("*"))) for s in ("train", "val", "test")}
    total = sum(counts.values())
    if total == 0:
        return False, "Dataset v2 has 0 images"
    ratios = {s: 100.0 * c / total for s, c in counts.items()}
    ok = 68 <= ratios["train"] <= 72 and 18 <= ratios["val"] <= 22 and 8 <= ratios["test"] <= 12
    msg = (
        f"train={counts['train']} ({ratios['train']:.1f}%), "
        f"val={counts['val']} ({ratios['val']:.1f}%), "
        f"test={counts['test']} ({ratios['test']:.1f}%)"
    )
    return ok, msg


def check_git_history() -> tuple[bool, str]:
    try:
        out = subprocess.check_output(
            ["git", "log", "--oneline"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        commits = [line for line in out.splitlines() if line.strip()]
        remote = subprocess.check_output(
            ["git", "remote", "-v"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        ok = len(commits) >= 3 and bool(remote)
        return ok, f"{len(commits)} commits; remote configured={bool(remote)}"
    except Exception as exc:
        return False, f"Git check failed: {exc}"


def check_docs() -> list[tuple[str, bool, str]]:
    results = []
    readme = (ROOT / "README.md").read_text(encoding="utf-8", errors="ignore") if (ROOT / "README.md").is_file() else ""
    report = (ROOT / "training_report.md").read_text(encoding="utf-8", errors="ignore") if (ROOT / "training_report.md").is_file() else ""

    has_licences = "CC BY 4.0" in readme and "CRACK500" in readme
    results.append(("Dataset names & licences in README", has_licences, "Found" if has_licences else "Missing licence/dataset info"))

    has_per_class = ("Pothole" in report and "Crack" in report and "mAP@50" in report and "mAP@50-95" in report)
    results.append(("Per-class test mAP in training_report.md", has_per_class, "Found" if has_per_class else "Missing per-class mAP"))

    has_aug = all(k in report.lower() for k in ("flip", "mosaic", "scale", "motion blur"))
    results.append(("Required augmentations documented", has_aug, "Found" if has_aug else "Missing augmentation details"))

    has_live_url = "onrender.com" in readme or "hf.space" in readme or ("https://" in readme and "Pending public deployment" not in readme)
    results.append(("Live deployed URL in README", has_live_url, "Present" if has_live_url else "Pending deployment URL"))

    has_video = ("youtube.com" in readme or "youtu.be" in readme or "drive.google.com" in readme or (ROOT / "demo_video.mp4").is_file()) and "Pending real-road walk" not in readme
    results.append(("Demo video link/file in README", has_video, "Present" if has_video else "Pending 3-5 min demo video"))

    has_walk = not bool(re.search(r"\*\*Total defects passed:\*\*\s*_TBD_", readme))
    results.append(("500m real-road walk counts in README", has_walk, "Recorded" if has_walk else "Pending 500m walk counts"))

    return results


def check_app_smoke() -> tuple[bool, str]:
    try:
        sys.path.insert(0, str(ROOT))
        from fastapi.testclient import TestClient
        from app.backend.main import app

        with TestClient(app) as client:
            h = client.get("/health")
            data = h.json() if h.status_code == 200 else {}
            if h.status_code != 200 or not (data.get("model_loaded") or data.get("model_ready")):
                return False, f"/health failed: {h.status_code} {h.text}"
            root_html = client.get("/").text
        required_ui = ("Start camera", "Map dashboard", "Inspect photo", "Offline queue", "Road health overlay")
        missing = [x for x in required_ui if x not in root_html]
        if missing:
            return False, f"Frontend missing UI elements: {missing}"
        return True, "FastAPI /health (model_loaded=True) & UI routes OK"
    except Exception as exc:
        return False, f"App smoke test error: {exc}"


def main():
    parser = argparse.ArgumentParser(description="Validate project against ML_Assignment_Pothole.pdf")
    parser.add_argument("--live-url", default=None, help="Optional deployed HTTPS URL to ping /health")
    args = parser.parse_args()

    checks: list[tuple[str, bool, str]] = []

    for label, path, min_b in [
        ("Trained weights (models/best.pt)", "models/best.pt", 1_000_000),
        ("Loss/mAP plot (artifacts/results.png)", "artifacts/results.png", 10_000),
        ("Confusion matrix (artifacts/confusion_matrix.png)", "artifacts/confusion_matrix.png", 10_000),
        ("Test predictions (artifacts/val_predictions.jpg)", "artifacts/val_predictions.jpg", 10_000),
        ("Training report (training_report.md)", "training_report.md", 500),
        ("README.md", "README.md", 500),
        ("requirements.txt", "requirements.txt", 30),
        ("Dockerfile", "Dockerfile", 50),
    ]:
        ok, msg = check_file(path, min_b)
        checks.append((label, ok, msg))

    ok_split, msg_split = check_dataset_split()
    checks.append(("70/20/10 dataset split", ok_split, msg_split))

    ok_git, msg_git = check_git_history()
    checks.append(("Git regular commits & remote", ok_git, msg_git))

    checks.extend(check_docs())

    ok_app, msg_app = check_app_smoke()
    checks.append(("Backend API & Frontend UI", ok_app, msg_app))

    if args.live_url:
        try:
            import urllib.request
            with urllib.request.urlopen(args.live_url.rstrip("/") + "/health", timeout=60) as r:
                body = r.read().decode("utf-8", errors="ignore")
                checks.append(("Remote /health check", r.status == 200 and '"model_loaded":true' in body.replace(" ", ""), body[:120]))
        except Exception as exc:
            checks.append(("Remote /health check", False, str(exc)))

    print("=" * 72)
    print("ASSIGNMENT VALIDATION REPORT (ML_Assignment_Pothole.pdf)")
    print("=" * 72)
    passed = 0
    for name, ok, detail in checks:
        status = "PASS" if ok else "PENDING/FAIL"
        if ok:
            passed += 1
        print(f"[{status:12}] {name:42} | {detail}")
    print("=" * 72)
    print(f"Summary: {passed}/{len(checks)} checks passed.")


if __name__ == "__main__":
    main()
