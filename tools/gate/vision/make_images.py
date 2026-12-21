# Test images for the Muse Glimmer vision oracle: a screenshot with known text, a chart with known values and a drawn cat.
#   python3 make_images.py OUT [NAME ...]   (NAME: screenshot, chart, cat; default all three)
import math, random, sys
from PIL import Image, ImageDraw, ImageFilter, ImageFont

out = sys.argv[1]
want = set(sys.argv[2:]) or {"screenshot", "chart", "cat"}
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FM = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

if "screenshot" in want:
    # screenshot: a settings / invoice style app window, 1280x720
    im = Image.new("RGB", (1280, 720), (245, 246, 248))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 1280, 48], fill=(38, 50, 72))
    d.text((20, 12), "Northwind Billing  -  Invoice INV-4821", font=ImageFont.truetype(FB, 22), fill=(255, 255, 255))
    d.rectangle([40, 80, 1240, 680], fill=(255, 255, 255), outline=(210, 214, 220))
    f = ImageFont.truetype(F, 24)
    fb = ImageFont.truetype(FB, 26)
    d.text((70, 110), "Bill to: Harbor Street Bakery", font=fb, fill=(20, 20, 20))
    d.text((70, 160), "Invoice date: March 3, 2027", font=f, fill=(60, 60, 60))
    d.text((70, 200), "Due date: April 2, 2027", font=f, fill=(60, 60, 60))
    rows = [("Flour, 25 kg bags", "12", "$18.50", "$222.00"), ("Butter, 10 kg block", "4", "$41.25", "$165.00"),
            ("Delivery fee", "1", "$35.00", "$35.00")]
    y = 270
    d.text((70, y), "Item", font=fb, fill=(20, 20, 20)); d.text((640, y), "Qty", font=fb, fill=(20, 20, 20))
    d.text((800, y), "Price", font=fb, fill=(20, 20, 20)); d.text((1010, y), "Amount", font=fb, fill=(20, 20, 20))
    d.line([70, y + 40, 1210, y + 40], fill=(200, 200, 200), width=2)
    for it in rows:
        y += 60
        d.text((70, y), it[0], font=f, fill=(30, 30, 30)); d.text((650, y), it[1], font=f, fill=(30, 30, 30))
        d.text((800, y), it[2], font=f, fill=(30, 30, 30)); d.text((1010, y), it[3], font=f, fill=(30, 30, 30))
    d.line([70, y + 50, 1210, y + 50], fill=(200, 200, 200), width=2)
    d.text((800, y + 80), "Total due:", font=fb, fill=(20, 20, 20))
    d.text((1010, y + 80), "$422.00", font=ImageFont.truetype(FB, 30), fill=(180, 30, 30))
    d.text((70, 630), "Pay by bank transfer to account 4410-2297", font=ImageFont.truetype(FM, 20), fill=(90, 90, 90))
    im.save(f"{out}/screenshot.png")

if "chart" in want:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # chart: bar chart, 1000x600
    fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
    vals = [42, 55, 38, 71, 64, 90]
    bars = ax.bar(months, vals, color=["#4C72B0"] * 5 + ["#DD8452"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, str(v), ha="center", fontsize=14)
    ax.set_title("Monthly bike rentals (thousands), 2026", fontsize=18)
    ax.set_ylabel("Rentals (thousands)", fontsize=14)
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(f"{out}/chart.png", metadata={"Software": None})  # no tool / version text in the file
if "cat" in want:
    # cat: a drawn orange tabby cat sitting on a rug in front of a wall, 1600x1598 JPEG (made here, so the suite carries no
    # outside photo; the JPEG path and a large picture are what the cells need), no metadata
    W, H = 1600, 1598
    rnd = random.Random(20261221)
    im = Image.new("RGB", (W, H), (196, 178, 150))
    d = ImageDraw.Draw(im)
    for y in range(H):  # wall: warm vertical gradient, floor from y=1150
        if y < 1150:
            t = y / 1150; c = (int(205 - 30 * t), int(190 - 30 * t), int(165 - 30 * t))
        else:
            t = (y - 1150) / (H - 1150); c = (int(120 - 30 * t), int(80 - 20 * t), int(55 - 15 * t))
        d.line([0, y, W, y], fill=c)
    d.ellipse([260, 1180, 1340, 1520], fill=(150, 40, 45))  # rug
    d.ellipse([330, 1220, 1270, 1480], fill=(175, 60, 60))
    ORANGE, DARK, CREAM = (222, 140, 60), (165, 90, 35), (245, 225, 195)
    d.ellipse([480, 700, 1120, 1380], fill=ORANGE)  # body
    d.ellipse([640, 900, 960, 1360], fill=CREAM)  # chest
    tail = [(1080, 1250), (1230, 1200), (1330, 1080), (1350, 930), (1310, 820)]
    d.line(tail, fill=ORANGE, width=70, joint="curve")
    for x, y in tail: d.ellipse([x - 35, y - 35, x + 35, y + 35], fill=ORANGE)
    for px in (560, 900):  # front paws
        d.ellipse([px, 1290, px + 150, 1390], fill=CREAM)
        for k in range(3): d.line([px + 40 + 35 * k, 1330, px + 40 + 35 * k, 1385], fill=(200, 180, 150), width=4)
    cx, cy, r = 800, 560, 260  # head
    d.polygon([(cx - 230, cy - 120), (cx - 190, cy - 390), (cx - 40, cy - 230)], fill=ORANGE)  # ears
    d.polygon([(cx + 230, cy - 120), (cx + 190, cy - 390), (cx + 40, cy - 230)], fill=ORANGE)
    d.polygon([(cx - 195, cy - 150), (cx - 175, cy - 320), (cx - 80, cy - 215)], fill=(240, 160, 170))
    d.polygon([(cx + 195, cy - 150), (cx + 175, cy - 320), (cx + 80, cy - 215)], fill=(240, 160, 170))
    d.ellipse([cx - r, cy - r + 20, cx + r, cy + r - 20], fill=ORANGE)
    d.ellipse([cx - 150, cy + 20, cx + 150, cy + 220], fill=CREAM)  # muzzle
    for k in (-60, 0, 60):  # tabby stripes: forehead, body, tail
        d.polygon([(cx + k - 18, cy - 230), (cx + k + 18, cy - 230), (cx + k, cy - 120)], fill=DARK)
    for y0 in range(830, 1260, 85):  # side stripes inside the body outline (centre 800, 1040; half axes 320, 340)
        e = 800 - 320 * math.sqrt(max(0.0, 1 - ((y0 - 1040) / 340) ** 2))
        d.line([(e + 12, y0), (e + 120, y0 + 25)], fill=DARK, width=20)
        d.line([(1600 - e - 12, y0), (1600 - e - 120, y0 + 25)], fill=DARK, width=20)
    for x, y in tail[1:]: d.ellipse([x - 36, y - 12, x + 36, y + 12], fill=DARK)
    for ex in (cx - 110, cx + 110):  # eyes: green, vertical slit pupils
        d.ellipse([ex - 62, cy - 70, ex + 62, cy + 30], fill=(250, 250, 240))
        d.ellipse([ex - 55, cy - 64, ex + 55, cy + 24], fill=(110, 170, 60))
        d.ellipse([ex - 13, cy - 62, ex + 13, cy + 22], fill=(15, 15, 15))
        d.ellipse([ex + 14, cy - 50, ex + 30, cy - 34], fill=(255, 255, 255))
    d.polygon([(cx - 32, cy + 60), (cx + 32, cy + 60), (cx, cy + 100)], fill=(225, 120, 135))  # nose
    d.line([(cx, cy + 100), (cx, cy + 130)], fill=(80, 50, 40), width=6)
    d.arc([cx - 60, cy + 95, cx, cy + 165], 0, 150, fill=(80, 50, 40), width=6)
    d.arc([cx, cy + 95, cx + 60, cy + 165], 30, 180, fill=(80, 50, 40), width=6)
    for s in (-1, 1):  # whiskers
        for k, dy in enumerate((-25, 5, 35)):
            x0 = cx + s * 90; d.line([(x0, cy + 110 + dy / 3), (x0 + s * 330, cy + 80 + dy * 2.2)], fill=(250, 250, 250), width=5)
    px = im.load()  # fur grain so the JPEG carries detail like a photo
    for _ in range(400000):
        x, y = rnd.randrange(W), rnd.randrange(H); v = rnd.randint(-14, 14); p = px[x, y]
        px[x, y] = tuple(max(0, min(255, c + v)) for c in p)
    im = im.filter(ImageFilter.GaussianBlur(1.2))
    im.save(f"{out}/cat.jpg", "JPEG", quality=90, optimize=True)
print("ok")
