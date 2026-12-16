# Flower Particles: photo to glowing-dots art

Turn any flower photo into a bouquet made of thousands of tiny glowing dots. The dots fly in, build the picture, and keep moving gently like they are alive.

![Flowers built from dots](demo/preview.gif)

![Final bouquets](demo/final_bouquets.jpg)

## What it does
- Every pixel of a flower photo becomes a glowing dot in that pixel's colour.
- Dots fly in from the sides with light streaks. Stems grow first, then the flowers.
- Fuzzy glowing fibres on the petal edges, plus a soft glow.
- Continuous "living" motion: breathing, twinkling dots, wind sway, floating pollen and a slow zoom.
- Same code, new photo: sunflowers, red roses and pink lilies here.

## Files
| File | What it is |
|---|---|
| `particles.py` | The photo-to-particles engine (numpy + OpenCV). |
| `demo.py` | Renders the build animation for every photo in `refimg/`. |
| `refimg/` | The three reference photos the art is made from. |
| `demo/` | Preview GIF, final-frame image and the three demo videos. |

## Run it
```bash
pip install numpy opencv-python
python3 demo.py        # writes demo_sunflowers.mp4, demo_roses.mp4, demo_lilies.mp4 into demo/
```
Needs `ffmpeg` installed. To use your own photo, put it in `refimg/` and add it to `NAMES` in `demo.py`.

## How it was made (honest note)
I am a digital marketing learner, not a developer. I described what I wanted in plain English and **Claude (an AI assistant) wrote the code**. I chose the idea, the reference photos, the look and kept directing changes until it looked right. This is **vibe coding**.

The art is derived from my own reference photos, which I generated with Google Flow.

## Next
Part 2: the same flowers on a website, where each flower is one marketing skill.

By **Bhumika Chhabra** · Digital marketing with AI · Delhi
