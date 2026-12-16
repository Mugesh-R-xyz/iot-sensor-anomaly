"""Take a screenshot of the running dashboard. Dev helper, not part of the app.

    python screenshot.py --url http://localhost:8501/?pos=176\&paused=1 --out screenshots/dashboard.png
"""
import argparse
from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--width", type=int, default=1500)
ap.add_argument("--height", type=int, default=1200)
ap.add_argument("--wait", type=int, default=6000)
args = ap.parse_args()

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path="/usr/bin/google-chrome",
                                args=["--no-sandbox", "--disable-dev-shm-usage"])
    page = browser.new_page(viewport={"width": args.width, "height": args.height},
                            device_scale_factor=2)
    page.goto(args.url, wait_until="networkidle", timeout=60000)
    page.wait_for_selector("text=IoT sensor anomaly detection", timeout=60000)
    page.wait_for_timeout(args.wait)
    page.screenshot(path=args.out, full_page=True)
    browser.close()
print("wrote", args.out)
