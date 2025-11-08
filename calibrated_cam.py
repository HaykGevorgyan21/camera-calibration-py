#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2, numpy as np, json, time, argparse
from pathlib import Path

# ---------------- small logger ----------------
def log(*a): print(*a, flush=True)

# ------------- robust image loader ------------
def imread_reduced(path: Path, reduce: int) -> np.ndarray | None:
    """
    Safe reader for huge JPEGs: uses IMREAD_REDUCED_COLOR_2/4/8 when possible.
    For non-JPEG, falls back to normal imread.
    """
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg") and reduce in (1, 2, 4, 8):
        flag = cv2.IMREAD_COLOR
        if reduce == 2: flag = cv2.IMREAD_REDUCED_COLOR_2
        elif reduce == 4: flag = cv2.IMREAD_REDUCED_COLOR_4
        elif reduce == 8: flag = cv2.IMREAD_REDUCED_COLOR_8
        return cv2.imread(str(path), flag)
    # fallback
    return cv2.imread(str(path), cv2.IMREAD_COLOR)

def uniform_resize(img: np.ndarray, max_side: int) -> np.ndarray:
    """Resize so that max(H,W) == max_side (or smaller if already)."""
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side: return img
    s = max_side / float(m)
    return cv2.resize(img, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA)

# ---------- preprocessing generator (RAM-light) ----------
def preprocess_variants(gray: np.ndarray):
    yield ("orig", gray)
    try:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        yield ("clahe", clahe.apply(gray))
    except Exception:
        pass
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    yield ("gauss_eq", cv2.equalizeHist(g))
    # invert only if image is not huge (avoid copying 20+MB arrays)
    H, W = gray.shape[:2]
    if max(H, W) <= 2000:
        yield ("invert", cv2.bitwise_not(gray))

# ---------------- corner finder ----------------
def find_corners_robust(gray: np.ndarray, pattern: tuple[int,int],
                        time_budget_s=3.0, save_dbg=False, dbg_prefix="", dbg_dir=Path("_debug")):
    cols, rows = pattern
    # Try only down-scales to avoid RAM peaks (we already resized globally)
    scales = [1.0, 0.8, 0.6, 0.5]

    has_sb = hasattr(cv2, "findChessboardCornersSB")
    CALIB_CB_EXHAUSTIVE = getattr(cv2, "CALIB_CB_EXHAUSTIVE", 0)
    CALIB_CB_ACCURACY   = getattr(cv2, "CALIB_CB_ACCURACY", 0)
    sb_flags = CALIB_CB_EXHAUSTIVE | CALIB_CB_ACCURACY
    legacy_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

    t0 = time.time()

    def dbg(tag, img, ok):
        if not (save_dbg and dbg_prefix): return
        try:
            H, W = img.shape[:2]
            mx = 1600
            s = min(1.0, mx/float(max(H,W)))
            out = img if s==1.0 else cv2.resize(img, (int(W*s), int(H*s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dbg_dir / f"{dbg_prefix}_{tag}_{'ok' if ok else 'miss'}.jpg"), out)
        except Exception:
            pass

    # SB
    if has_sb:
        for s in scales:
            if time.time() - t0 > time_budget_s: break
            g = gray if s==1.0 else cv2.resize(gray, (0,0), fx=s, fy=s, interpolation=cv2.INTER_AREA)
            for tag, imgv in preprocess_variants(g):
                if time.time() - t0 > time_budget_s: break
                try:
                    ret, corners = cv2.findChessboardCornersSB(imgv, (cols, rows), flags=sb_flags)
                except Exception:
                    ret, corners = False, None
                dbg(f"sb_{tag}_s{s:.2f}", imgv, ret)
                if ret:
                    if s != 1.0: corners = corners / s
                    term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                    corners = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), term)
                    return True, corners

    # Legacy
    for s in scales:
        if time.time() - t0 > time_budget_s: break
        g = gray if s==1.0 else cv2.resize(gray, (0,0), fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for tag, imgv in preprocess_variants(g):
            if time.time() - t0 > time_budget_s: break
            ret, corners = cv2.findChessboardCorners(imgv, (cols, rows), legacy_flags)
            dbg(f"legacy_{tag}_s{s:.2f}", imgv, ret)
            if ret:
                if s != 1.0: corners = corners / s
                term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), term)
                return True, corners

    return False, None

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".", help="folder with chessboard images")
    ap.add_argument("--max", type=int, default=9999, help="limit images")
    ap.add_argument("--reduce", type=int, default=4, choices=[1,2,4,8],
                    help="JPEG reduced read factor (1=full, 2,4,8)")
    ap.add_argument("--max_side", type=int, default=2400,
                    help="resize so max(H,W)=this (after reduced read)")
    ap.add_argument("--rows_cols", nargs="*", default=["9,6","10,7","8,5"],
                    help="inner-corner patterns, e.g. 9,6 10,7")
    ap.add_argument("--save_dbg", action="store_true")
    ap.add_argument("--debug_dir", default="_debug")
    args = ap.parse_args()

    img_dir   = Path(args.dir)
    dbg_dir   = Path(args.debug_dir); dbg_dir.mkdir(parents=True, exist_ok=True)

    patterns = []
    for s in args.rows_cols:
        try:
            c,r = s.split(","); patterns.append((int(c), int(r)))
        except: pass
    if not patterns: patterns=[(9,6)]

    # collect images
    exts = ("*.JPG","*.jpg","*.JPEG","*.jpeg","*.PNG","*.png")
    files = []
    for e in exts: files += list(img_dir.glob(e))
    files = sorted(files)[:args.max]

    log("[BOOT] calibrated_cam")
    log("[INFO] OpenCV:", cv2.__version__)
    log("[INFO] Images:", len(files), "in", img_dir.resolve())
    log("[INFO] reduce=", args.reduce, " max_side=", args.max_side, " patterns=", patterns)

    if not files:
        log("[FAIL] No images found."); return

    objpoints, imgpoints = [], []
    image_size = None
    used_pattern = None

    for i, fp in enumerate(files, 1):
        log(f"[LOAD {i:03d}/{len(files)}] {fp.name}")
        img = imread_reduced(fp, args.reduce)
        if img is None:
            log("   [MISS] cannot read (maybe OOM)"); continue

        # uniform global resize to keep SAME size for all images
        img = uniform_resize(img, args.max_side)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if image_size is None:
            image_size = (gray.shape[1], gray.shape[0])
            log("   [INFO] image_size =", image_size)
        else:
            # enforce same size
            if (gray.shape[1], gray.shape[0]) != image_size:
                gray = cv2.resize(gray, image_size, interpolation=cv2.INTER_AREA)

        found=False; pat_hit=None
        for pat in patterns:
            log("   -> try pattern", pat, "...")
            ret, corners = find_corners_robust(gray, pat, time_budget_s=3.0,
                                               save_dbg=args.save_dbg, dbg_prefix=fp.stem, dbg_dir=dbg_dir)
            if ret:
                found=True; pat_hit=pat; break

        if not found:
            log(f"[MISS] {fp.name}: no corners with any pattern")
            continue

        cols, rows = pat_hit
        objp = np.zeros((cols*rows, 3), np.float32)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)

        imgpoints.append(corners.reshape(-1,1,2))
        objpoints.append(objp)
        used_pattern = pat_hit
        log(f"[HIT {len(imgpoints):02d}] pattern={pat_hit}")

    if not image_size:
        log("[FAIL] No readable images at all."); return

    if len(imgpoints) < 8:
        log(f"[FAIL] Not enough detections ({len(imgpoints)}). Need ~10+ sharp frames of the SAME pattern."); return

    log(f"[INFO] calibrateCamera... (n={len(imgpoints)}, pattern={used_pattern}, size={image_size})")
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, image_size, None, None)

    log("\n=== Calibration Results ===")
    log("RMS reprojection error:", rms)
    log("K (camera matrix):\n", K)
    log("dist (k1 k2 p1 p2 k3):", dist.ravel())

    data = {
        "image_width":  image_size[0],
        "image_height": image_size[1],
        "K": K.tolist(),
        "dist": dist.ravel().tolist(),
        "rms": float(rms),
        "pattern": list(used_pattern) if used_pattern else None,
        "opencv": cv2.__version__,
        "reduce": args.reduce,
        "max_side": args.max_side
    }
    with open("camera.json","w",encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    log("[✓] Saved camera.json")
    log("[DONE]")
    
if __name__ == "__main__":
    main()
