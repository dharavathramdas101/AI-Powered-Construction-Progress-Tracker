"""Download construction YOLOv8 weights. Tries Roboflow first, falls back to HuggingFace."""
import os, pathlib, json, sys

env_file = pathlib.Path(__file__).parent.parent / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

api_key = os.environ.get("ROBOFLOW_API_KEY", "")
models_dir = pathlib.Path("models")
models_dir.mkdir(exist_ok=True)
weights_out = models_dir / "construction_safety.pt"

# ── Try Roboflow direct weights download ──────────────────────────────────
def try_roboflow(workspace, project, version):
    import requests
    url = f"https://api.roboflow.com/{workspace}/{project}/{version}/pt"
    print(f"[Roboflow] Trying {url} ...")
    r = requests.get(url, params={"api_key": api_key}, timeout=30)
    if r.status_code != 200:
        print(f"  HTTP {r.status_code}: {r.text[:200]}")
        return False
    data = r.json()
    download_url = data.get("pt", {}).get("url") or data.get("model", {}).get("link")
    if not download_url:
        # Try nested
        for key in data:
            if isinstance(data[key], dict) and "url" in data[key]:
                download_url = data[key]["url"]
                break
    if not download_url:
        print(f"  No .pt download URL found in response. Keys: {list(data.keys())}")
        print(f"  Response: {json.dumps(data, indent=2)[:600]}")
        return False

    print(f"  Downloading weights from: {download_url[:80]}...")
    with requests.get(download_url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(weights_out, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)

    if weights_out.stat().st_size < 100_000:
        print(f"  Downloaded file too small ({weights_out.stat().st_size} bytes) — likely an error page.")
        weights_out.unlink()
        return False

    print(f"  Saved {weights_out.stat().st_size/1e6:.1f} MB → {weights_out}")
    return True

if api_key:
    # Try a few known construction-safety projects on Roboflow
    candidates = [
        ("roboflow-100", "construction-site-safety", 1),
        ("mohamed-traore-2emal", "construction-site-safety", 1),
        ("brad-dwyer", "hardhat", 11),
    ]
    for ws, proj, ver in candidates:
        try:
            if try_roboflow(ws, proj, ver):
                break
        except Exception as e:
            print(f"  Failed: {e}")
    else:
        print("[Roboflow] All candidates failed. Falling back to HuggingFace...")
        api_key = None  # trigger HF fallback

# ── Fallback: HuggingFace keremberke hard-hat model ──────────────────────
if not weights_out.exists() or weights_out.stat().st_size < 100_000:
    print("\n[HuggingFace] Downloading keremberke/yolov8s-hard-hat-detection ...")
    try:
        from ultralytics import YOLO
        model = YOLO("keremberke/yolov8s-hard-hat-detection")
        # Save weights to our standard path
        import shutil
        pt_src = pathlib.Path(model.ckpt_path) if hasattr(model, "ckpt_path") else None
        if pt_src and pt_src.exists():
            shutil.copy(pt_src, weights_out)
            print(f"  Copied weights → {weights_out}")
        else:
            # model.save doesn't exist; just use the HF path directly
            weights_out.write_bytes(open(model.model.pt_path, "rb").read()
                                    if hasattr(model.model, "pt_path") else b"")
            if weights_out.stat().st_size < 100_000:
                # Just record the HF identifier so 02_detect.py can load it
                weights_out.unlink(missing_ok=True)
                weights_out.with_suffix(".txt").write_text("keremberke/yolov8s-hard-hat-detection")
                print("  HF model loaded in ultralytics cache. Using HF identifier directly.")
                weights_out = weights_out.with_suffix(".txt")
    except Exception as e:
        print(f"  HuggingFace download failed: {e}")
        sys.exit(1)

print(f"\n[DONE] Weights ready at: {weights_out}")
print(f"       Run detection with: --weights {weights_out}")
