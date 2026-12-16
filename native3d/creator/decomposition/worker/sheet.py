import sys
from pathlib import Path as P

from review.options import previews
from PIL import Image, ImageDraw, ImageFont


def contact_sheet(d, folder, reverse):
    rows = previews(d, folder, 780, poses=(12, 14))
    with_guide = 1 if reverse else 0
    cols = [
        (i, k, t)
        for k in range(2)
        for i, t in [
            (0, "Source"),
            (3 + with_guide, "A / assembled"),
            (4 - with_guide, "B / assembled"),
            (1 + with_guide, "A / support"),
            (2 - with_guide, "B / support"),
        ]
    ]
    board = Image.new("RGB", (2500, 1010), (249, 249, 249))
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=21)
    for j, (i, t, title) in enumerate(cols):
        x, y = j % 5 * 500, j // 5 * 505
        im = Image.fromarray(rows[i][t])
        im.thumbnail((494, 460))
        board.paste(im, (x + (500 - im.width) // 2, y + 37 + (460 - im.height) // 2))
        draw.text((x + 14, y + 6), title, fill=(18, 32, 41), font=font)
    board.save(folder / "review.jpg", quality=93)


if __name__ == "__main__":
    d = P(sys.argv[1])
    contact_sheet(d, d / "result", sys.argv[2] == "1")
