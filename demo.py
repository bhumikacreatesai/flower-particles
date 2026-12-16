"""Flowers only: renders the dots-to-bouquet animation for each reference photo (no voice, no text).
Usage: python3 demo.py [out_dir]   ->  demo_sunflowers.mp4, demo_roses.mp4, demo_lilies.mp4"""
import sys, os, subprocess
import cv2
from particles import ParticleFlower

OUT = sys.argv[1] if len(sys.argv) > 1 else "demo"
FPS, BUILD, HOLD = 24, 3.5, 2.0           # seconds to build, then seconds of "living" motion
NAMES = {"sun": "sunflowers", "rose": "roses", "lily": "lilies"}
os.makedirs(OUT, exist_ok=True)
for key, name in NAMES.items():
    pf = ParticleFlower(f"refimg/{key}.jpg", seed=len(key))
    path = f"{OUT}/demo_{name}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1080x1920",
                           "-r", str(FPS), "-i", "-", "-vf", "scale=540:960", "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "28", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    for i in range(int((BUILD + HOLD) * FPS)):
        t = i / FPS
        ff.stdin.write(pf.frame(min(1.0, t / BUILD), t).tobytes())
    ff.stdin.close(); ff.wait()
    print("saved", path)
