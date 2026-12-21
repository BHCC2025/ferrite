# test clip: 4 s, 10 fps, 640x360 animated GIF: a red ball rolls left to right over green grass under a blue sky;
# a sign reads "STOP" for the first 2 s and "GO" after.
from PIL import Image, ImageDraw, ImageFont
import sys
out = sys.argv[1]
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 64)
except OSError:
    font = ImageFont.load_default()
frames = []
for i in range(40):
    im = Image.new("RGB", (640, 360), (110, 170, 235))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 250, 640, 360], fill=(60, 160, 60))
    x = 40 + i * 14
    d.ellipse([x - 30, 190, x + 30, 250], fill=(220, 30, 30))
    word = "STOP" if i < 20 else "GO"
    d.rectangle([420, 30, 620, 130], fill=(255, 255, 255))
    d.text((520, 80), word, fill=(0, 0, 0), font=font, anchor="mm")
    frames.append(im.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB"))
frames[0].save(out, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=False, disposal=1)
print("wrote", out)
