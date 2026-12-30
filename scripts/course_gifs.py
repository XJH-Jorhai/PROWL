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
    # Use a shared palette sampled across checkpoints to keep the scale stable.
    sample = frames if len(frames) < 10 else [frames[i] for i in ([0, 30, 41, 75, 96] if len(frames)==97 else np.linspace(0,len(frames)-1,8,dtype=int))]
    sheet = Image.new("RGB", (W, sum(im.height for im in sample)))
    for i, im in enumerate(sample):
        sheet.paste(im, (0,i*im.height))
    lut = sheet.quantize(256, method=Image.Quantize.MEDIANCUT)
    seq = [im.quantize(palette=lut,dither=Image.Dither.NONE) for im in frames]
    save_indexed(name,seq,delay)


def save_indexed(name,seq,delay):
    path=OUT/(name+".gif")
    seq[0].save(path, save_all=True, append_images=seq[1:], optimize=(name!="revisit"),
                duration=delay, loop=0, disposal=1)
    with Image.open(path) as f:
        assert f.n_frames == len(delay) and f.info["loop"] == 0
        for i, t in enumerate(delay):
            f.seek(i)
            assert f.info["duration"] == t
            assert f.convert("RGB").tobytes() == seq[i].convert("RGB").tobytes()
        print(path.name, f.size, f.n_frames, path.stat().st_size)


def cabinet():
    with np.load(OUT/"cabinet35.npz") as data:
        fields, tiles, elapsed = data["fields"], data["sites"], data["elapsed"]
    with (OUT/"cabinet35.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len(fields)==35
    ap=json.loads(run("course_motion","lab.json").read_bytes())["ap_tiles"]["AP-2"]
    assert ap == [6,5]
    frames = []
    for i, (field, row) in enumerate(zip(fields, rows, strict=True)):
        n = int(row["n"])
        assert n==i+1 and float(row["elapsed_min"]) == elapsed[i]
        assert abs(field.max()-float(row["peak_db_m"])) < 1e-9
        peak = np.unravel_index(field.argmax(), field.shape)
        if n>2:
            assert (peak[1]+1,peak[0]+1)==(int(row["peak_column"]),int(row["peak_row"]))
        else:
            assert int(row["residual_df"])==0 and field.max()<1e-9
        p = Panel(564)
        p.text(36,37,"测点与参考链路",32,INK,True)
        p.text(686,37,f"{n} / 35 点",30,TEAL,True,"rm")
        p.text(754,37,"RTI 衰减密度",32,INK,True)
        p.scale(1075,37,185,"≥4 dB/m")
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
        start = n-1
        for j,pt in enumerate(points):
            p.line([(ax,ay),pt], "#8AABBD" if j<start else "#C86D3B", 1.5 if j<start else 3.0)
        for j,pt in enumerate(points):
            p.point(*pt,8.5,TEAL if j<start else RUST)
        p.d.polygon([(S*ax,S*(ay-12)),(S*(ax+12),S*(ay+10)),(S*(ax-12),S*(ay+10))],INK)
        p.text(ax-17,ay,"AP-2",22,INK,True,"rm")
        for x, label, shade in [(45,"已有测点",TEAL),(220,"当前测点",RUST)]:
            p.point(x,428,8,shade,shade)
            p.text(x+19,428,label,24,SLATE)
        p.rect(407,416,18,24,"#C3CEDA")
        p.text(438,428,"主柜实测位置",24,SLATE)
        p.text(754,428,"虚线框为主柜位置",24,SLATE)
        if n<3:
            p.text(1404,428,"残差自由度为零，暂无有效峰",24,SLATE,False,"rm")
        else:
            p.text(1404,428,f"峰值 ({peak[1]+1}, {peak[0]+1})   {field.max():.2f} dB/m",24,INK,True,"rm")
        p.line([(36,464),(1404,464)],LIGHT,1)
        p.text(36,510,"累计测点",23,SLATE)
        for j in range(35):
            x=196+j*25
            shade=RUST if j==i else TEAL if j<i else LIGHT
            p.point(x,501,7 if j==i else 5,shade,shade,1)
            if not (j+1)%5 or not j:
                p.text(x,533,str(j+1),21,SLATE,anchor="mm")
        p.text(1404,510,f"距首测  {elapsed[n-1]:.1f} min",25,SLATE,False,"rm")
        frames.append(p.finish())
    pause={1:1100,2:800,10:1000,11:1400,14:950,15:950,20:750,25:750,30:750,35:2400}
    write_gif("cabinet",frames,[pause.get(n,380) for n in range(1,36)])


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


ROOMS = ("错位隔墙", "带柱通道", "多门分区")
SCENES = ("D101","E109","F131")


def geometry(key):
    with np.load(run("bank",key[0]+"0.npz")) as bank:
        return (np.where(bank["internal_obstacle_mask"],bank["material_id_grid"],0),
                bank["ap_xyz_m"][:,:2])


def plan(p, scene, x, y, step):
    material, aps = scene
    h, w = material.shape
    p.rect(x,y,w*step,h*step,style.MATERIALS[0])
    for r,c in zip(*np.nonzero(material)):
        p.rect(x+c*step,y+(h-1-r)*step,step,step,style.MATERIALS[material[r,c]])
    p.d.rectangle((x*S,y*S,(x+w*step)*S,(y+h*step)*S),outline="#B1C2D1",width=3)
    for a,b in aps:
        cx, cy = S*(x+a*4*step), S*(y+(h-b*4)*step)
        p.d.polygon([(cx,cy-18),(cx+17,cy+13),(cx-17,cy+13)],INK,outline="white",width=2)


def stroke(p, coords, key, radius=7):
    v=style.POSITION[key]
    if key in ("raw","matched") and len(coords)>1:
        pts=np.asarray(coords)
        lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        on,period=(10,16) if key=="raw" else (4,9)
        for a,b,s,t in zip(pts[:-1],pts[1:],lengths[:-1],lengths[1:]):
            for r in range(int(s//period)*period,int(t)+1,period):
                m,n=max(s,r),min(t,r+on)
                if n>m:
                    p.line([a+(b-a)*(m-s)/(t-s),a+(b-a)*(n-s)/(t-s)],v.color,3.5)
    else:
        p.line(coords,v.color,4)
    p.point(*coords[-1],radius,v.color)


def layouts():
    folder=ROOT/"outputs/experiments/guard_v11/final1"
    files=sorted(folder.glob("*.npz"))
    assert len(files)==9
    sets=("hold","loop","variable")
    methods=("raw","old","matched","guard")
    samples={k:{m:[] for m in methods} for k in sets}
    examples=[]
    for f in files:
        with np.load(f) as data:
            if f.stem in SCENES:
                examples.append({k:data["loop_0_biased_"+k] for k in ("truth","raw","old","guard")})
            for k in sets:
                for j in range(10):
                    prefix=f"fresh_{k}_{j}_biased_"
                    truth=data[prefix+"truth"]
                    for m in methods:
                        samples[k][m].append(np.linalg.norm(data[prefix+m]-truth,axis=1))
    curves={}
    for k in sets:
        for m in methods:
            arr=np.asarray(samples[k][m])
            assert arr.shape==(90,65 if k=="variable" else 49)
            curves[k,m]=arr.mean(axis=0)
            assert curves[k,m].max()<2.08
    assert len(examples)==3
    geo=[geometry(k) for k in SCENES]
    frames=[]
    for i in range(65):
        p=Panel(862)
        p.text(32,38,"方形航线 · 单次仿真",31,INK,True)
        p.text(1402,38,f"{min(48,i)} / 48 步",25,TEAL,True,"rm")
        for pos,role in zip((467,642,836,1034),("truth","raw","old","guard")):
            stroke(p,[(pos,39),(pos+40,39)],role,5)
            p.text(pos+53,38,style.POSITION[role].label,23,SLATE)
        for j,tr in enumerate(examples):
            x=(48,510,964)[j]
            width=geo[j][0].shape[1]*8
            p.text(x,98,ROOMS[j],26,INK,True)
            p.text(x+width,98,f"{width//32} × 10 m",22,SLATE,anchor="rm")
            plan(p,geo[j],x,132,8)
            for role,track in tr.items():
                points=[(x+32*a,452-32*b) for a,b in track[:i+1]]
                stroke(p,points,role)
            p.point(*points[0],7,"white",INK,2)
        p.line([(32,485),(1408,485)],LIGHT,2)
        p.text(32,525,"平均位置误差 (m)",29,INK,True)
        p.text(308,525,"每组 90 次",23,SLATE)
        for pos,role in zip((467,642,836,1034),methods):
            stroke(p,[(pos,525),(pos+40,525)],role,5)
            p.text(pos+53,525,style.POSITION[role].label,23,SLATE)
        for j,k in enumerate(sets):
            x=(48,510,964)[j]
            width=geo[j][0].shape[1]*8
            end=64 if k=="variable" else 48
            p.text(x,591,("定点","方形航线","随机步长长航线")[j],25,INK,True)
            p.text(x+width,591,f"{min(i,end)} / {end} 步",22,SLATE,anchor="rm")
            for val in (0,1,2):
                yy=803-val*84
                p.line([(x,yy),(x+width,yy)],LIGHT,1.5)
                p.text(x-9,yy,str(val),20,SLATE,anchor="rm")
            for n in range(0,end+1,end//4):
                p.text(x+n*width/end,833,str(n),21,SLATE,anchor="mm")
            for role in methods:
                coords=[(x+w*width/end,803-v*84) for w,v in enumerate(curves[k,role][:i+1])]
                stroke(p,coords,role,6)
        frames.append(p.finish())
    write_gif("layouts",frames,[{0:700,24:420,48:1500,64:2600}.get(i,140) for i in range(65)])


def paint(p, field, x, y, pitch, occupancy=False):
    """Render constant cells, without spatial or temporal smoothing."""
    if occupancy:
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("ikv", ["#173669","#85909B","#F5D362"],N=257)
    else:
        cmap = MAGMA
    rgba=cmap(field[::-1] if occupancy else field[::-1]/style.DENSITY_MAX,bytes=True)
    block=Image.fromarray(rgba[:,:,:3]).resize((field.shape[1]*pitch*S,field.shape[0]*pitch*S),
                                              Image.Resampling.NEAREST)
    p.base.paste(block,(x*S,y*S))


def save_progress(draw, name, times):
    """Build a fixed palette, then retain only indexed frames in memory."""
    sample=[draw(i) for i in (0,2,8,28,68,121,189,240)]
    h=sample[0].height
    sheet=Image.new("RGB",(W,h*len(sample)))
    for i,im in enumerate(sample):
        sheet.paste(im,(0,i*h))
    palette=sheet.quantize(256,method=Image.Quantize.MEDIANCUT)
    del sheet,sample
    seq=[draw(i).quantize(palette=palette,dither=Image.Dither.NONE) for i in range(len(times))]
    save_indexed(name,seq,times)


def reconstruction():
    geo = [geometry(key) for key in SCENES]
    xs = (206,612,1018)
    tracks,fields=[],[]
    for key in SCENES:
        with np.load(run("trials",key+"/known2.npz")) as trial:
            tracks.append(trial["path"])
        with np.load(OUT/(key+".npz")) as z, np.load(run("arena",key+".npz")) as ref:
            rti,ikv=z["rti"],z["ikv"]
            assert rti.shape==ikv.shape and len(rti)==241
            assert np.isnan(rti[:2]).all() and np.isfinite(rti[2:]).all()
            np.testing.assert_allclose(rti[-1],ref["rti_score"],atol=1e-9,rtol=0)
            np.testing.assert_array_equal(ikv[-1],ref["ikv_score"])
            fields.append((rti,ikv))

    def draw(i):
        p=Panel(1032)
        p.text(30,37,"双频联合成像",32,INK,True)
        p.text(294,37,"已知 AP 位置",24,SLATE)
        p.text(1010,37,f"探索路程   {i/2:.1f} / 120 m",26,INK,anchor="rm")
        p.text(1404,37,f"采样   {i+1} / 241",29,TEAL,True,"rm")
        p.line([(30,72),(1410,72)],LIGHT,1.5)
        p.text(28,225,"环境真值",29,INK,True)
        p.text(28,274,"探索路径",24,TEAL)
        p.text(28,318,"▲  AP",23,INK)
        p.text(28,510,"RTI",32,INK,True)
        p.text(28,557,"衰减密度",24,SLATE)
        p.text(28,591,"dB/m",22,SLATE)
        p.scale(53,639,64,"≥20")
        p.text(28,819,"IkV",32,INK,True)
        p.text(28,867,"占用评分",24,SLATE)
        paint(p,np.linspace(0,1,110)[None,:].repeat(14,axis=0),28,906,1,True)
        for x, lab in [(28,"0"),(83,"0.5"),(138,"1")]:
            p.text(x,943,lab,20,SLATE,anchor="mm")
        for j,(x,scene) in enumerate(zip(xs,geo)):
            wide=scene[0].shape[1]*7
            p.text(x,109,ROOMS[j],27,INK,True)
            p.text(x+wide,109,f"{wide//28} × 10 m",22,SLATE,anchor="rm")
            plan(p,scene,x,142,7)
            route=tracks[j][:2*i+1]
            line=[(x+(c+.5)*7,422-(r+.5)*7) for r,c in route]
            p.line(line,TEAL,2.6)
            p.point(*line[0],5,"white",TEAL,2)
            p.point(*line[-1],8,RUST)
            if i<2:
                p.rect(x,439,wide,280,PAPER)
                p.text(x+wide/2,579,"三折验证所需位置不足",23,SLATE,anchor="mm")
            else:
                paint(p,fields[j][0][i],x,439,7)
            paint(p,fields[j][1][i],x,736,7,True)
        return p.finish()

    times=[{0:700,1:480,2:580,60:500,120:600,180:550,240:2600}.get(i,70) for i in range(241)]
    save_progress(draw,"reconstruction",times)


def final_maps():
    """Three different scenes at full budget, not a sequence of intermediate fits."""
    from course_scene_comparison import METHODS
    records={(r["layout_seed"],r["method"]):r for r in read_csv("scene_comparison.csv")}
    frames=[]
    for j,key in enumerate(SCENES):
        p=Panel(786)
        p.text(30,40,ROOMS[j],33,INK,True)
        p.text(235,40,"241 次采样 · 七种方法",26,SLATE)
        p.text(765,40,"衰减密度",22,SLATE,anchor="rm")
        p.scale(817,40,86,"≥20 dB/m")
        p.text(1090,40,"IkV 评分",22,SLATE)
        paint(p,np.linspace(0,1,115)[None,:].repeat(14,axis=0),1252,34,1,True)
        p.text(1238,40,"0",21,SLATE,anchor="rm")
        p.text(1379,40,"1",21,SLATE)
        p.line([(30,78),(1410,78)],LIGHT,1.5)
        scene=geometry(key)
        shape=scene[0].shape
        with np.load(run("trials",key+"/known2.npz")) as trial:
            path=trial["path"]
        keep=np.ones(shape,bool)
        keep[tuple(path.T)]=False
        keep[[0,-1],:]=False
        keep[:,[0,-1]]=False
        meta=json.loads(run("arena","metrics.json").read_bytes())[key]
        with np.load(run("arena",key+".npz")) as z:
            for i,(k,title) in enumerate([("truth","环境真值"),*METHODS.items()]):
                x=195+(i%4)*350
                y=143+349*(i//4)
                left=x-shape[1]*3
                p.text(x,y-35,title,26,INK,True,"mm")
                if i==0:
                    plan(p,scene,left,y,6)
                    p.text(x,y+273,"▲  已知 AP 位置",21,SLATE,anchor="mm")
                    continue
                external=k in ("rti","ikv")
                values=z[k+"_score"] if external else z[k+"_sigma"].mean(axis=0)
                paint(p,values,left,y,6,k=="ikv")
                row=records[key,k]
                pos=values[keep & (scene[0]!=0)]
                neg=values[keep & (scene[0]==0)]
                diff=pos[:,None]-neg[None,:]
                auc=(diff>0).mean()+.5*(diff==0).mean()
                ate=meta["external" if external else "models"][k]["power"]["ate_m"]
                np.testing.assert_allclose([auc,ate],[float(row["auc"]),float(row["ate_m"])],atol=1e-9,rtol=0)
                p.text(x,y+273,f"AUC {auc:.3f}    ATE {ate:.3f} m",21,SLATE,anchor="mm")
        frames.append(p.finish())
    write_gif("methods",frames,[5200]*3)


if __name__ == "__main__":
    import argparse

    if not __debug__:
        raise RuntimeError("Do not disable the data checks")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["cabinet","revisit","layouts","reconstruction","methods"])
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    for name,draw in [("cabinet",cabinet),("layouts",layouts),("methods",final_maps),
                      ("revisit",revisit),("reconstruction",reconstruction)]:
        if not args.only or args.only==name:
            draw()
