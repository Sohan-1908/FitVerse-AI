"""One picture per test try-on (from data/qa/results.json): the photo given, the avatar in the
garment with plain basics, and each look the AI chose, the best one ringed in green, with what each
look pairs the garment with and the accessories picked for it. Plus one overview per account.

    backend/.venv/Scripts/python scripts/qa/make_sheets.py [http://127.0.0.1:8000]

Writes data/qa/sheets/<photo>.png and data/qa/sheets/overview-<man|woman>.png.
"""

import io
import json
import sys
import textwrap
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
QA = ROOT / "data" / "qa"
OUT = QA / "sheets"
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
GREEN, BG, INK, SOFT = (46, 204, 113), (18, 20, 26), (235, 237, 242), (150, 156, 170)
CW, CH = 300, 540  # a look's cell; the avatar picture inside is CW x PH
PH = 330


def font(size, bold=False):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"), "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


F_T, F_B, F_S = font(22, True), font(15, True), font(13)


def fetch(s: requests.Session, url: str | None) -> Image.Image | None:
    if not url:
        return None
    r = s.get(BASE + url if url.startswith("/") else url)
    return Image.open(io.BytesIO(r.content)).convert("RGBA") if r.ok else None


def fit(im: Image.Image, w: int, h: int) -> Image.Image:
    im = im.copy()
    bbox = im.getchannel("A").getbbox() if im.mode == "RGBA" else None
    if bbox:
        im = im.crop(bbox)
    im.thumbnail((w - 16, h - 12))
    cell = Image.new("RGBA", (w, h), (30, 33, 42, 255))
    cell.alpha_composite(im, ((w - im.width) // 2, (h - im.height) // 2))
    return cell


def lines(d: ImageDraw.ImageDraw, xy, text, f, fill, width=40, gap=3, max_lines=99):
    x, y = xy
    for k, ln in enumerate(textwrap.wrap(text, width)):
        if k == max_lines:
            break
        d.text((x, y), ln, font=f, fill=fill)
        y += f.size + gap
    return y


def cell(pic, title, sub, items, best=False) -> Image.Image:
    c = Image.new("RGBA", (CW, CH), BG + (255,))
    if pic is not None:
        c.alpha_composite(fit(pic, CW - 12, PH), (6, 6))
    d = ImageDraw.Draw(c)
    if best:
        d.rounded_rectangle([2, 2, CW - 3, PH + 9], radius=14, outline=GREEN, width=6)
        d.rounded_rectangle([CW - 92, 14, CW - 16, 38], radius=10, fill=GREEN)
        d.text((CW - 84, 16), "BEST", font=F_B, fill=(10, 30, 18))
    y = PH + 16
    d.text((10, y), title, font=F_B, fill=INK)
    y = lines(d, (10, y + 20), sub, F_S, INK, 42, max_lines=3)
    for txt in items:
        y = lines(d, (10, y + 2), txt, F_S, SOFT, 42, max_lines=5)
    return c


def piece_text(p):
    return f"{p['colour_name']} {p['name'].lower()}"


def sheet(s: requests.Session, who: str, r: dict) -> Image.Image | None:
    t, looks = r.get("try_on"), r.get("looks")
    photo = Image.open(QA / "photos" / r["photo"]).convert("RGBA")
    cells = [cell(photo, "Photo given", r["photo"].split(".")[0].split("-", 2)[-1].replace("-", " "),
                  [f"read as: {t.get('label') if t else '?'}" + (f" ({t.get('kind_label')})" if t and t.get("kind_label") else ""),
                   f"colour {t.get('colour_hex')}, {t.get('pattern')}" if t else ""])]
    if t and t["status"] == "ready" and looks:
        basics = [f"{a['name']}" for a in (r.get("basics_accessories") or [])]
        cells.append(cell(fetch(s, looks.get("basics_picture_url")), "Plain basics", t.get("garment_name") or "",
                          ["accessories: " + (", ".join(basics) or "none")]))
        for lk in looks["looks"]:
            others = [p for p in lk["pieces"] if p["slot"] not in ("garment",)]
            acc = [a["name"] for a in lk.get("accessories") or []]
            cells.append(cell(fetch(s, lk.get("picture_url")), f"Look {lk['n']} · {lk['title']}" + (" · AI" if lk.get("picked_by") == "ai" else ""),
                              "with " + ", ".join(piece_text(p) for p in others),
                              ["accessories: " + (", ".join(acc) or "none")], best=lk.get("best", False)))
    else:
        cells.append(cell(None, "Try-on failed", (t or {}).get("error") or r.get("error") or "", []))
    head = 52
    img = Image.new("RGBA", (CW * len(cells), CH + head), BG + (255,))
    d = ImageDraw.Draw(img)
    best = [lk["n"] for lk in (looks or {}).get("looks", []) if lk.get("best")]
    d.text((12, 12), f"{who.title()} · try-on {r.get('id')} · {(t or {}).get('garment_name') or ''}"
           + (f" · best look: {best[0]}" if best else ""), font=F_T, fill=INK)
    for k, c in enumerate(cells):
        img.alpha_composite(c, (CW * k, head))
    return img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    accounts = json.loads((QA / "accounts.json").read_text())
    results = json.loads((QA / "results.json").read_text())
    for who, rs in results.items():
        s = requests.Session()
        s.post(f"{BASE}/api/auth/login", json={"email": accounts[who]["email"], "password": accounts[who]["password"]}).raise_for_status()
        for c in s.cookies:  # (https-only cookie; the server is on this machine)
            c.secure = False
        rows = []
        for r in rs:
            im = sheet(s, who, r)
            im.convert("RGB").save(OUT / (Path(r["photo"]).stem + ".png"))
            rows.append(im)
            print("sheet", r["photo"])
        w = max(im.width for im in rows)
        scale = 0.5
        ov = Image.new("RGB", (int(w * scale), int(sum(im.height for im in rows) * scale)), BG)
        y = 0
        for im in rows:
            small = im.convert("RGB").resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
            ov.paste(small, (0, y))
            y += small.height
        ov.save(OUT / f"overview-{who}.png")


if __name__ == "__main__":
    main()
