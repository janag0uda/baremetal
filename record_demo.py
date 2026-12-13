#!/usr/bin/env python3
"""Record a crisp 1440x810 30fps dark-mode demo.mp4 of baremetal/showcase.html using Playwright + ffmpeg."""
import shutil
import subprocess
import tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
HTML_URL = (ROOT / "showcase.html").as_uri()
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)
OUT_MP4 = ASSETS / "demo.mp4"
PREVIEW_PNG = ASSETS / "showcase-preview.png"

WIDTH, HEIGHT = 1440, 810
DURATION_S = 11.5

def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix="bm_rec_"))
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            ctx = browser.new_context(
                viewport={"width": WIDTH, "height": HEIGHT},
                color_scheme="dark",
                device_scale_factor=1,
                record_video_dir=str(tmp_dir),
                record_video_size={"width": WIDTH, "height": HEIGHT},
            )
            page = ctx.new_page()
            page.goto(HTML_URL, wait_until="networkidle")
            page.wait_for_timeout(int(DURATION_S * 1000))
            page.screenshot(path=str(PREVIEW_PNG), full_page=False)
            video_path = page.video.path()
            ctx.close()
            browser.close()

        # Transcode to crisp X/GitHub-ready H.264 MP4 (30fps, yuv420p, faststart)
        subprocess.run([
            "ffmpeg", "-y", "-i", str(video_path),
            "-c:v", "libx264", "-preset", "slow", "-crf", "17",
            "-pix_fmt", "yuv420p", "-r", "30", "-movflags", "+faststart",
            str(OUT_MP4)
        ], check=True)
        print(f"Recorded {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.2f} MB) and {PREVIEW_PNG}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

if __name__ == "__main__":
    main()
