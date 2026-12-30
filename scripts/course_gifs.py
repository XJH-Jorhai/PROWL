"""Animated numerical panels for the PROWL README; no photographs or interpolation."""
import csv
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from matplotlib import colormaps, font_manager
from PIL import Image, ImageDraw, ImageFont

import course_plot_styles as style

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/readme"
INDEX = json.loads((ROOT / "audit/runs.json").read_bytes())
W, S = 1440, 2
INK, TEAL, RUST = style.NAVY, style.TEAL, style.RUST
SLATE, LIGHT, PAPER = "#425D75", "#D8E3EB", "#F4F8FB"
MAGMA = colormaps[style.ATTENUATION]


@lru_cache(None)
def font(size, bold):
    weight = "bold" if bold else "normal"
    env = os.getenv("PROWL_FONT_BOLD" if bold else "PROWL_FONT")
    path = env or os.getenv("PROWL_FONT")
    if not path:
        choices = ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC"]
        prop = font_manager.FontProperties(family=choices, weight=weight)
        path = font_manager.findfont(prop, fallback_to_default=False)
    return ImageFont.truetype(path, S * size)


class Panel:
    def __init__(self, h):
        self.base = Image.new("RGB", (W*S, h*S), "white")
        self.d = ImageDraw.Draw(self.base)

    def text(self, x, y, s, size=25, color=INK, bold=False, anchor="lm"):
        self.d.text((S*x, S*y), s, font=font(size, bold), fill=color, anchor=anchor)

    def line(self, xy, c, width=2):
        if len(xy) > 1:
            self.d.line([(round(x*S),round(y*S)) for x,y in xy], c, round(S*width), joint="curve")

    def rect(self, x, y, w, h, c):
        self.d.rectangle((x*S, y*S, (x+w)*S-1, (y+h)*S-1), fill=c)

    def point(self, x, y, r, c, border="white", width=2):
        self.d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S), fill=c,
                       outline=border, width=round(width*S))

    def scale(self, x, y, w, top):
        for k in range(w):
            self.rect(x+k, y-7, 1, 14, color(k/(w-1)))
        self.text(x-12,y,"0",22,SLATE,anchor="rm")
        self.text(x+w+12,y,top,22,SLATE)

    def field(self, values, x, y, pitch, limit):
        for (r,c), z in np.ndenumerate(values[::-1]):
            self.rect(x+c*pitch, y+r*pitch, pitch, pitch, color(float(z)/limit))

    def finish(self):
        return self.base.resize((W,self.base.height//S), Image.Resampling.LANCZOS)


def color(level):
    return tuple(int(k) for k in MAGMA(float(np.clip(level, 0, 1)), bytes=True)[:3])


def read_csv(name):
    with (ROOT / "results" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def run(group, name):
    return ROOT / INDEX[group]["directory"] / name


def write_gif(name, frames, delay):
    path = OUT / (name + ".gif")
    # Use a shared palette sampled at every checkpoint to keep the scale stable.
    sample = frames if len(frames) < 10 else [frames[i] for i in [0, 30, 41, 75, 96]]
    sheet = Image.new("RGB", (W, sum(im.height for im in sample)))
    for i, im in enumerate(sample):
        sheet.paste(im, (0,i*im.height))
    lut = sheet.quantize(256, method=Image.Quantize.MEDIANCUT)
    seq = [im.quantize(palette=lut,dither=Image.Dither.NONE) for im in frames]
    seq[0].save(path, save_all=True, append_images=seq[1:], optimize=False,
                duration=delay, loop=0, disposal=1)
    with Image.open(path) as f:
        assert f.n_frames == len(delay) and f.info["loop"] == 0
        for i, t in enumerate(delay):
            f.seek(i)
            assert f.info["duration"] == t
            assert f.convert("RGB").tobytes() == seq[i].convert("RGB").tobytes()
        print(path.name, f.size, f.n_frames, path.stat().st_size)


def cabinet():
    with np.load(run("course_motion","prefixes.npz"), allow_pickle=False) as a:
        fields, tiles, elapsed = a["fields"], a["tiles"], a["elapsed_min"]
        assert fields.shape == (6,12,25) and tiles.shape == (35,2)
        assert a["main_cabinet"][2:10,17:19].all() and a["main_cabinet"].sum() == 16
    with np.load(run("cabinet","fields.npz"), allow_pickle=False) as c:
        np.testing.assert_allclose(fields[-1].ravel(),c["all_given_ap2_Classic_RTI"].ravel(),atol=1e-9,rtol=0)
    profile = json.loads(run("course_motion","lab.json").read_bytes())
    ap = profile["ap_tiles"]["AP-2"]
    assert ap == [6,5]
    rows = read_csv("cabinet_progress.csv")
    assert [int(m["n"]) for m in rows] == list(range(10,36,5))
    np.testing.assert_array_equal(tiles, [[int(r["column"]),int(r["row"])] for r in read_csv("lab_sequence.csv")])
    frames = []
    for i, (field, row) in enumerate(zip(fields, rows, strict=True)):
        n = int(row["n"])
        assert float(row["elapsed_min"]) == elapsed[n-1]
        assert abs(field.max()-float(row["peak_db_m"])) < 1e-9
        peak = np.unravel_index(field.argmax(), field.shape)
        assert (peak[1]+1,peak[0]+1)==(int(row["peak_column"]),int(row["peak_row"]))
        p = Panel(564)
        p.text(36,37,"测点与参考链路",32,INK,True)
        p.text(686,37,f"{n} / 35 点",30,TEAL,True,"rm")
        p.text(754,37,"RTI 衰减密度",32,INK,True)
        p.scale(1095,37,185,"4 dB/m")
        left, top, right, cell = 36, 80, 754, 26
        p.rect(left,top,650,312,PAPER)
        for col in range(26):
            x=left+cell*col
            p.line([(x,top),(x,top+312)],LIGHT,1)
        for r in range(13):
            y=top+cell*r
            p.line([(left,y),(left+650,y)],LIGHT,1)
        p.rect(left+17*cell,top+2*cell,52,208,"#C3CEDA")
        p.field(field,right,top,cell,style.LAB_RTI_MAX)
        # The frame is a surveyed landmark, never an input to the saved RTI field.
        x0,y0 = right+17*cell,top+2*cell
        for x in (x0,x0+52):
            for k in range(0,208,13):
                p.line([(x,y0+k),(x,y0+k+8)],"white",2)
        for y in (y0,y0+208):
            for k in range(0,52,13):
                p.line([(x0+k,y),(x0+k+8,y)],"white",2)

        def xy(tile):
            return left+(tile[0]-.5)*cell,top+(12.5-tile[1])*cell

        points = [xy(t) for t in tiles[:n]]
        ax,ay=xy(ap)
        start = n-5 if i else 0
        for j,pt in enumerate(points):
            p.line([(ax,ay),pt], "#8AABBD" if j<start else "#DF966C", 1.8)
        for j,pt in enumerate(points):
            p.point(*pt,8.5,TEAL if j<start else RUST)
        p.d.polygon([(S*ax,S*(ay-12)),(S*(ax+12),S*(ay+10)),(S*(ax-12),S*(ay+10))],INK)
        p.text(ax-17,ay,"AP-2",22,INK,True,"rm")
        for x, label, shade in [(45,"已有测点",TEAL),(220,"本轮新增",RUST)]:
            p.point(x,428,8,shade,shade)
            p.text(x+19,428,label,24,SLATE)
        p.rect(407,416,18,24,"#C3CEDA")
        p.text(438,428,"主柜实测位置",24,SLATE)
        p.text(754,428,"虚线框为主柜位置",24,SLATE)
        p.text(1404,428,f"峰值  {field.max():.2f} dB/m",25,INK,True,"rm")
        p.line([(36,464),(1404,464)],LIGHT,1)
        p.text(36,508,"累计测点",23,SLATE)
        for j in range(6):
            x=216+j*158
            if j<5:
                p.line([(x+33,508),(x+125,508)], TEAL if j<i else LIGHT,3)
            p.text(x,508,str(10+5*j),29,TEAL if j<=i else "#8394A4",j==i,"mm")
            if i==j:
                p.line([(x-19,535),(x+19,535)],TEAL,4)
        p.text(1404,508,f"距首测  {elapsed[n-1]:.1f} min",25,SLATE,False,"rm")
        frames.append(p.finish())
    write_gif("cabinet",frames,[1700,1800,1600,1600,1600,3000])


def revisit():
    data = read_csv("d101_revisit.csv")
    assert len(data)==97 and data[41]["marker"]=="Y"

    def series(key):
        return np.array([float(r[key]) for r in data])

    truth=np.column_stack((series("truth_x_m"),series("truth_y_m")))
    np.testing.assert_array_equal(series("arc_m"),np.arange(97)/4)
    with np.load(run("trials","D101/act.npz"),allow_pickle=False) as a:
        sigma=a["sigma"]
        power=a["power"]
    assert sigma.shape==(40,48)
    with np.load(run("trials","D101/baseline.npz"),allow_pickle=False) as a:
        off=a["off"]
    with np.load(ROOT/"outputs/experiments/guard_v11/final1/D101.npz",allow_pickle=False) as a:
        np.testing.assert_array_equal(truth,a["preset_0_biased_truth"])
        guard=a["preset_0_biased_guard"]
    curves=[series(k+"_error_m") for k in ("off","act_power","guard")]
    for track,values in zip((off,power,guard),curves,strict=True):
        np.testing.assert_allclose(np.linalg.norm(track-truth,axis=1),values,atol=1e-10,rtol=0)
    assert np.argmax(-np.diff(curves[1]))+1==41 and max(v.max() for v in curves)<2.5
    frames, delays = [], []
    for i in range(97):
        p=Panel(592)
        p.text(36,35,"重访轨迹",32,INK,True)
        p.text(564,35,"错位隔墙",28,SLATE,True,"rm")
        p.text(652,35,"位置误差（m）",32,INK,True)
        p.text(1404,35,f"第 {i} 步",29,TEAL,True,"rm")
        p.field(sigma,36,76,11,style.DENSITY_MAX)
        for arr,shade,radius in [(truth,"white",9),(power,"#32CCB2",7)]:
            path=[(36+x*44,516-y*44) for x,y in arr[:i+1]]
            p.line(path,"#121C29",6)
            p.line(path,shade,3.5)
            p.point(*path[-1],radius,shade,"#101929",2)
        p.line([(38,553),(77,553)],INK,3)
        p.point(58,553,7,"white",INK,2)
        p.text(89,553,"真值",23,SLATE)
        p.line([(193,553),(232,553)],TEAL,3)
        p.point(212,553,7,"#32CCB2",TEAL,2)
        p.text(244,553,"功率 PF",23,SLATE)
        p.scale(389,553,58,"≥20 dB/m")
        x0,x1,y0,y1=672,1384,473,93
        xx=lambda k:x0+(x1-x0)*k/96
        yy=lambda z:y0-(y0-y1)*z/2.5
        for tick in np.arange(0,2.6,.5):
            y=yy(tick)
            p.line([(x0,y),(x1,y)],LIGHT,1.5)
            p.text(x0-13,y,f"{tick:.1f}",21,SLATE,anchor="rm")
        for k in range(0,97,16):
            x=xx(k)
            p.text(x,498,f"{k//4} m",21,SLATE,anchor="mm")
        p.line([(xx(i),y1),(xx(i),y0)],"#8A9FB0",2)
        if i>=41:
            for y in range(y1,y0,14):
                p.line([(xx(41),y),(xx(41),y+7)],RUST,1.7)
            p.text(xx(41)+12,y1+15,"Y",24,RUST,True)
        for j,(kind,vals) in enumerate(zip(("off","old","guard"),curves,strict=True)):
            line=style.POSITION[kind]
            path=[(xx(k),yy(v)) for k,v in enumerate(vals[:i+1])]
            p.line(path,line.color,4)
            p.point(*path[-1],7,line.color)
            x=636+260*j
            p.line([(x,553),(x+30,553)],line.color,5)
            p.text(x+40,553,f"{line.label}  {vals[i]:.2f} m",23,line.color,True)
        p.text(955,35,f"路程   {i/4:.2f} m",25,SLATE)

        frames.append(p.finish())
        delays.append({0:450,40:700,41:1750,96:2200}.get(i,100))
    write_gif("revisit",frames,delays)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable the data checks")
    OUT.mkdir(parents=True,exist_ok=True)
    cabinet()
    revisit()
