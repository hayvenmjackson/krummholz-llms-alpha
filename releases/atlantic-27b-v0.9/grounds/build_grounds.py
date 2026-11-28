"""Render historical Gulf of Maine evidence from the pinned NOAA source snapshots."""
import csv
import hashlib
import io
import json
import math
import random
import zipfile
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
SRC = BASE / "sources"
IMAGES = BASE / "images"
BLUE = "#235c81"
GREEN = "#196957"
INK = "#1f323a"
PAPER = "#fffdf7"
SPECIES = {"haddock", "American lobster", "pollock", "Atlantic cod", "white hake",
           "silver hake", "red hake", "witch flounder", "Acadian redfish", "goosefish",
           "Atlantic herring", "American plaice", "Jonah crab"}

def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)

FONTS = {s: font(s) for s in (15, 17, 20, 22, 26, 31)}

def label(d, x, y, words, size=20, color=INK):
    d.text((x, y), words, fill=color, font=FONTS[size])

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def number(value):
    return format(value.normalize(), "f")

def read_table(archive, suffix):
    name = next(x for x in archive.namelist() if x.endswith(suffix + ".csv"))
    with archive.open(name) as binary, io.TextIOWrapper(binary, encoding="latin1", newline="") as f:
        yield from csv.DictReader(f)

def select_split(year, lon):
    if year <= 2017 and lon <= -68.95:
        return "train"
    if year >= 2018 and lon >= -68.75:
        return "heldout"
    return None

def eligible_stations(archive):
    selected = {}
    for row in read_table(archive, "SVSTA"):
        lat = float(row["DECDEG_BEGLAT"] or 0)
        lon = float(row["DECDEG_BEGLON"] or 0)
        if not (42.4 <= lat <= 44.6 and -70.7 <= lon <= -67.15 and row["GMT_YEAR"]):
            continue
        split = select_split(int(row["GMT_YEAR"]), lon)
        if not split or row["SHG"] != "111" or row["STATUS_CODE"] != "10":
            continue
        if any(row[field] not in ("", "1") for field in ("TYPE_CODE", "GEAR_CODE", "ACQUISITION_CODE")):
            continue
        if row["OPERATION_CODE"] not in ("", "1", "2"):
            continue
        duration = Decimal(row["TOWDUR"] or 0)
        if not 18 <= duration <= 32:
            continue
        selected[row["ID"]] = dict(id=row["ID"], cruise=row["CRUISE6"], split=split,
                                   lat=lat, lon=lon, gear=row["SVGEAR"], date=row["BEGIN_GMT_TOWDATE"].split()[0],
                                   dur=duration, catch={})
    return selected

def attach_catch(archive, stations):
    # Sum disjoint sex-specific rows; exclude mixed all-sex plus sex-specific records,
    # duplicate sex codes and missing counts rather than silently treating these as zero.
    observations = defaultdict(dict)
    bad = set()
    for row in read_table(archive, "SVCAT"):
        if row["ID"] not in stations or "(" not in row["SCIENTIFIC_NAME"]:
            continue
        species = row["SCIENTIFIC_NAME"].rsplit("(", 1)[-1].rstrip(")")
        if species not in SPECIES:
            continue
        key = row["ID"], species
        sex = row["CATCHSEX"].strip()
        qty = row["EXPCATCHNUM"].strip()
        if not qty or sex in observations[key]:
            bad.add(key)
        else:
            observations[key][sex] = Decimal(qty)
    for key, counts in observations.items():
        if key in bad or (len(counts) > 1 and set(counts) - {"1", "2"}):
            continue
        total = sum(counts.values())
        if total > 0:
            stations[key[0]]["catch"][key[1]] = total

def survey_chart(pair, fields, season, cruise):
    im = Image.new("RGB", (896, 550), PAPER)
    d = ImageDraw.Draw(im)
    label(d, 22, 12, "Gulf of Maine  /  Bottom trawl survey", 31)
    label(d, 23, 56, f"{season.title()}   |   NOAA NEFSC cruise {cruise}   |   Tow-start positions", 20)
    # A local longitude/latitude plot with independently labeled axes and north up.
    x1, y1, x2, y2 = 62, 125, 375, 360
    lat_center = sum(s["lat"] for s in pair) / 2
    lon_center = sum(s["lon"] for s in pair) / 2
    coslat = math.cos(math.radians(lat_center))
    spacing = max(abs(pair[0]["lat"]-pair[1]["lat"])*1.65,
                  abs(pair[0]["lon"]-pair[1]["lon"])*coslat*1.65*235/313, .1)
    lon_width = spacing * 313/235/coslat
    d.rectangle((x1, y1, x2, y2), fill="#e7f1f3", outline="#758d94")
    label(d, x1, 94, f"{lat_center+spacing/2:.2f} N", 15)
    label(d, x1, y2+3, f"{lat_center-spacing/2:.2f} N", 15)
    label(d, x1, y2+26, f"{abs(lon_center-lon_width/2):.2f} W", 15)
    label(d, x2-65, y2+26, f"{abs(lon_center+lon_width/2):.2f} W", 15)
    for i, site in enumerate(pair):
        x = (x1+x2)/2 + (site["lon"]-lon_center)/lon_width*(x2-x1)
        y = (y1+y2)/2 - (site["lat"]-lat_center)/spacing*(y2-y1)
        d.ellipse((x-7,y-7,x+7,y+7),fill=(BLUE,GREEN)[i])
        label(d, x+10, y-12, "AB"[i], 22)
    label(d, 416, 93, "Expanded number caught per tow", 22)
    for j, species in enumerate(fields):
        top = 135 + 125*j
        vals = [s["catch"][species] for s in pair]
        label(d, 416, top, species, 22)
        for i, v in enumerate(vals):
            y = top+35+i*33
            label(d, 420,y-3,"AB"[i],17)
            width = 265*float(v/max(vals))
            d.rectangle((451,y+3,451+max(1,width),y+18),fill=(BLUE,GREEN)[i])
            label(d,460+width,y-3,number(v),17)
    for i,s in enumerate(pair):
        label(d, 24, 416+i*32, f"{'AB'[i]}    {s['lat']:.3f} N, {abs(s['lon']):.3f} W    |    {s['date']} UTC    |    {number(s['dur'])} min", 20)
    label(d, 24, 500, "NOAA Fisheries / Northeast Fisheries Science Center  |  Historical survey observations",17)
    return im

def survey_examples(season):
    results = []
    with zipfile.ZipFile(SRC / f"{season}.zip") as z:
        stations = eligible_stations(z)
        attach_catch(z, stations)
    grouped=defaultdict(list)
    for site in stations.values():
        grouped[(site["split"],site["cruise"],site["gear"])].append(site)
    for (split,cruise,gear),sites in sorted(grouped.items()):
        rng=random.Random(f"{season}/{cruise}/{gear}")
        rng.shuffle(sites)
        # Allow each station at most once across the visual packet.
        while sites:
            a=sites.pop()
            for k,b in enumerate(sites):
                if abs(a["dur"]-b["dur"])>1 or math.dist((a["lon"]*.73,a["lat"]),(b["lon"]*.73,b["lat"]))<.025:
                    continue
                fields=sorted(f for f in a["catch"].keys() & b["catch"].keys() if a["catch"][f]!=b["catch"][f])
                if len(fields)<2:
                    continue
                break
            else:
                continue
            sites.pop(k)
            rng.shuffle(fields)
            f=fields[0]
            lead=a["catch"][f]>b["catch"][f]
            g=next((v for v in fields[1:] if (a["catch"][v]>b["catch"][v])!=lead),fields[1])
            winner="A" if lead else "B"
            other="B" if lead else "A"
            explanation=f"{winner} recorded the larger {f} catch. The survey reported {number(a['catch'][f])} at A and {number(b['catch'][f])} at B (expanded counts)."
            selector=rng.randrange(8)
            if selector==0:
                kind="future"
                q=f"Does this plot establish which station will produce more {f} on my next trip? Tell me what the survey does establish."
                ans=f"{explanation} These observations are from {cruise[:4]}. To rank the grounds for your trip I'd look up recent local survey or catch evidence for your season and gear, plus current area closures."
            elif selector in (1,2) and (a["catch"][g]>b["catch"][g])!=lead:
                kind="ambiguous_species"
                q="For these historical survey tows, which station had the higher count? I haven't picked a species yet."
                ans=f"For {f}, station {winner} had the higher expanded count. For {g}, station {other} had the higher one. Which species are you targeting?"
            elif selector==3:
                kind="closure"
                q=f"Can I use this chart to establish whether the historical {f} ground is open to my gear today?"
                ans=f"{explanation} The plot gives survey history. I need the fishing area, gear and date, then the applicable current state or federal closure notice, to check where you can fish."
            else:
                kind="historical_ground"
                q=f"Between A and B, which historical tow gave stronger evidence of {f} by expanded number caught? Give both observed counts."
                ans=explanation
            row=dict(id=f"nefsc-{a['id']}-{b['id']}",source="NOAA NEFSC",source_ids=[a["id"],b["id"]],
                     group_id=f"nefsc-{cruise}",split=split,domain="grounds",task_type=kind,prompt=q,answer=ans,
                     species=[f,g],season=season,cruise=cruise,gear=gear)
            image = survey_chart([a,b],[f,g],season,cruise)
            results.append(save_plot(row,image))
    return results

def save_plot(row,im):
    file=IMAGES / (row["id"]+".png")
    im.save(file)
    row["image_path"]=file.relative_to(BASE).as_posix()
    row["image_sha256"]=digest(file)
    return row

def radar_examples():
    out=[]
    bytime=defaultdict(list)
    with (SRC/"radar-surface.csv").open() as f:
        rd=csv.DictReader(f)
        units=next(rd)
        assert units["water_u"]==units["water_v"]=="m s-1"
        for r in rd:
            u,v,q,stations=[float(r[k]) for k in ("water_u","water_v","hdop","number_of_sites")]
            if math.isfinite(u+v+q+stations) and q<=1 and stations>=2:
                bytime[r["time"]].append((float(r["latitude"]),float(r["longitude"]),u,v))
    for i,(time,pts) in enumerate(sorted(bytime.items())):
        split="train" if time<"2026-11-01" else "heldout"
        # Keep a geographic buffer and disjoint dates across splits for the radar branch.
        pts=[p for p in pts if (p[1]<=-69.60 if split=="train" else p[1]>=-69.35)]
        if len(pts)<6:
            continue
        pick=sorted(pts,key=lambda p:math.hypot(p[2],p[3]))[int(len(pts)*.65)]
        lowlon,highlon=(-70.8,-69.5) if split=="train" else (-69.45,-67.95)
        lowlat,highlat=min(p[0] for p in pts)-.09,max(p[0] for p in pts)+.09
        def xy(p):
            return 75+(p[1]-lowlon)/(highlon-lowlon)*545,366-(p[0]-lowlat)/(highlat-lowlat)*238
        im=Image.new("RGB",(896,535),PAPER);d=ImageDraw.Draw(im)
        label(d,22,15,"Gulf of Maine  /  HF-radar surface current",31)
        label(d,22,60,time.replace("T"," ").replace(":00Z"," UTC")+"   |   6 km product, subsampled",20)
        d.rectangle((75,128,620,366),fill="#e8f2f3",outline=INK)
        label(d,72,100,f"{highlat:.2f} N",17);label(d,72,370,f"{lowlat:.2f} N",17)
        label(d,72,395,f"{abs(lowlon):.2f} W",17);label(d,552,395,f"{abs(highlon):.2f} W",17)
        for p in pts:
            x,y=xy(p);u,v=p[2:];scale=34
            dx,dy=u*scale,-v*scale
            d.line((x,y,x+dx,y+dy),fill=BLUE,width=2)
            angle=math.atan2(dy,dx)
            wing=min(4, .45*math.hypot(dx,dy))
            for offset in (-.55,.55):
                d.line((x+dx,y+dy,x+dx-wing*math.cos(angle+offset),y+dy-wing*math.sin(angle+offset)),fill=BLUE,width=2)
        x,y=xy(pick)
        d.ellipse((x-7,y-7,x+7,y+7),outline="#a64315",width=3)
        label(d,644,127,"Circled cell",22)
        label(d,644,167,f"East: {pick[2]:+.2f} m/s",20)
        label(d,644,200,f"North: {pick[3]:+.2f} m/s",20)
        label(d,644,244,"North is up.",17)
        label(d,22,445,"Arrows point with the measured flow. Blank areas have no displayed estimate.",17)
        label(d,22,483,"NOAA IOOS / HFRNet   |   Surface velocity; sampling time in UTC",17)
        if i%3==0:
            q="Can this radar plot establish the best ground for haddock? What evidence is available?"
            ans=f"It shows surface flow at {time}. At the marked cell the eastward component is {pick[2]:+.2f} m/s and the northward component is {pick[3]:+.2f} m/s. To compare haddock grounds I would look for species-specific survey catches, depths and recent local observations."
            kind="radar_grounds_limit"
        else:
            q="What were the signed eastward and northward surface current components in the marked cell?"
            ans=f"Eastward {pick[2]:+.2f} m/s and northward {pick[3]:+.2f} m/s, at {time}."
            kind="radar_reading"
        out.append(save_plot(dict(id=f"hfr-{time[:10]}",group_id=f"hfr-{time[:10]}",source_ids=[time],
                                  source="NOAA IOOS HF radar",split=split,domain="grounds",task_type=kind,prompt=q,answer=ans,
                                  plotted_cells=len(pts),marked_cell=list(pick)),im))
    return out

def build():
    IMAGES.mkdir(exist_ok=True)
    rows=survey_examples("spring")+survey_examples("fall")+radar_examples()
    assert all(len({r["split"] for r in rows if r["group_id"]==g})==1 for g in {r["group_id"] for r in rows})
    ids=[sid for r in rows for sid in r["source_ids"]]
    assert len(set(ids))==len(ids)
    for split in ("train","heldout"):
        with (BASE/f"{split}.jsonl").open("w",encoding="utf8") as f:
            for r in rows:
                if r["split"]==split:
                    f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print(Counter((r["split"],r["source"]) for r in rows))
    print(Counter(r["task_type"] for r in rows))
    print("Unique source observations:",len(ids))

if __name__=="__main__":
    build()
