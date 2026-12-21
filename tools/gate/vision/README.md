# Vision check files

Test media for the `vision` check (gatelib/checks_vision.py):
- cat.jpg: a drawn orange tabby cat on a red rug, 1600 x 1598 JPEG, made by make_images.py (`python3 make_images.py . cat`)
- screenshot.png: an invoice screenshot, made by make_images.py (INV-4821, billed to Harbor Street Bakery, total due $422.00)
- chart.png: a bar chart, made by make_images.py (monthly rentals Jan-Jun 42 55 38 71 64 90; June highest)
- ball.gif: a 4 s, 10 fps clip, made by make_video.py (a red ball rolls left to right; the sign reads STOP, then GO)

cells.json is a cell for a profile. selftest.py runs the check against a mock server:
`python3 vision/selftest.py tools/gate tools/gate/vision/cells.json`
