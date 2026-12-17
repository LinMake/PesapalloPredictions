"""Download FMI observations using a conservative pre-match cutoff.

Observations: Finnish Meteorological Institute Open Data (CC BY 4.0).
Town locations: GeoNames (CC BY), https://www.geonames.org/export/.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import math
from pathlib import Path
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd


API = "https://opendata.fmi.fi/wfs"
GEONAMES = "https://download.geonames.org/export/dump/FI.zip"
PARAMETERS = ("t2m","rh","ws_10min","wg_10min","wd_10min","r_1h","p_sea")
START_YEAR = 2021
BUFFER = pd.Timedelta(hours=1)
MAX_DISTANCE_KM = 50
NS = {
    "gml":"http://www.opengis.net/gml/3.2",
    "gmlcov":"http://www.opengis.net/gmlcov/1.0",
    "swe":"http://www.opengis.net/swe/2.0",
    "target":"http://xml.fmi.fi/namespace/om/atmosphericfeatures/1.1",
}
LOCK = threading.Lock()
NEXT_REQUEST = 0


def fetch(url, cache):
    global NEXT_REQUEST
    path = cache / hashlib.sha256(url.encode()).hexdigest()
    if path.exists():
        return path.read_bytes()
    for attempt in range(1, 4):
        try:
            with LOCK:
                delay = NEXT_REQUEST-time.monotonic()
                if delay>0:
                    time.sleep(delay)
                NEXT_REQUEST = time.monotonic()+0.55
            headers = {
                "User-Agent": "PesapalloDataAnalysis/1.0",
                "Accept": "application/zip" if url == GEONAMES else "application/xml, text/xml",
                "Accept-Encoding": "gzip",
            }
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req,timeout=30) as reply:
                status = reply.getcode()
                if status != 200:
                    raise urllib.error.HTTPError(url, status, "Unexpected response", reply.headers, None)
                raw = reply.read()
                if reply.headers.get("Content-Encoding","").lower()=="gzip":
                    raw = gzip.decompress(raw)
        except (OSError, TimeoutError) as error:
            status = f"HTTP {error.code}" if isinstance(error, urllib.error.HTTPError) else type(error).__name__
            if isinstance(error, urllib.error.HTTPError) and error.fp is not None:
                error.close()
            if attempt == 3:
                print(f"API request failed ({status}, attempt 3/3).", flush=True)
                raise
            print(f"API request returned {status} (attempt {attempt}/3). Retrying in 30 seconds.", flush=True)
            time.sleep(30)
            continue
        path.write_bytes(raw)
        if attempt > 1:
            print(f"API request succeeded (HTTP 200, attempt {attempt}/3).", flush=True)
        return raw


def town_centers(towns, cache):
    """Choose named Finnish localities from the GeoNames open gazetteer."""
    with zipfile.ZipFile(io.BytesIO(fetch(GEONAMES,cache))) as archive:
        rows = [line.split("\t") for line in archive.read("FI.txt").decode("utf-8").splitlines()]
    result = {}
    for town in towns:
        candidates = [r for r in rows if r[1].casefold()==town.casefold() and r[6] in ("P","A")]
        if candidates:
            row = max(candidates,key=lambda r:(r[6]=="P",r[7].startswith(("PPLA","PPLC")),int(r[14] or 0)))
            result[town] = (float(row[4]),float(row[5]))
    return result


def distance_km(origin, station):
    a,b,c,d = [math.radians(x) for x in (*origin,*station)]
    h = math.sin((c-a)/2)**2+math.cos(a)*math.cos(c)*math.sin((d-b)/2)**2
    return 12742*math.asin(math.sqrt(min(1,h)))


def parse_response(raw):
    root = ET.fromstring(raw)
    if root.tag.endswith("ExceptionReport"):
        message = " ".join(root.itertext()).strip()
        if "No data" in message or "No locations" in message:
            return {}, {}
        raise ValueError(f"FMI query failed: {message[:300]}")
    if not root.tag.endswith("FeatureCollection"):
        raise ValueError("Unexpected FMI response root element.")
    stations = {}
    for point in root.findall(".//gml:Point",NS):
        point_id = point.get(f"{{{NS['gml']}}}id","")
        pos = point.findtext("gml:pos",default="",namespaces=NS)
        if point_id.startswith("point-") and len(pos.split())==2:
            coordinates = tuple(map(float,pos.split()))
            stations[coordinates] = (point_id[6:], point.findtext("gml:name",default="",namespaces=NS))
    records = {}
    for coverage in root.findall(".//gmlcov:MultiPointCoverage",NS):
        positions = coverage.findtext(".//gmlcov:positions",default="",namespaces=NS).split()
        values = coverage.findtext(".//gml:doubleOrNilReasonTupleList",default="",namespaces=NS).split()
        fields = [field.attrib["name"].lower() for field in coverage.findall(".//swe:field",NS)]
        if len(positions)%3 or len(values)!=(len(positions)//3)*len(fields):
            raise ValueError("FMI coverage coordinate/value lengths disagree.")
        for n in range(len(positions)//3):
            loc = tuple(map(float,positions[3*n:3*n+2]))
            if loc not in stations:
                raise ValueError(f"FMI returned an observation at an unidentified station: {loc}")
            station_id, _ = stations[loc]
            stamp = int(float(positions[3*n+2]))
            row = [float(v) if v.lower() not in ("nan","nil") else np.nan
                   for v in values[n*len(fields):(n+1)*len(fields)]]
            records[station_id,stamp] = dict(zip(fields,row))
    return stations, records


def fmi(filters, start, end, cache):
    params = [
        ("service","WFS"),("version","2.0.0"),("request","GetFeature"),
        ("storedquery_id","fmi::observations::weather::multipointcoverage"),
        ("starttime",start.strftime("%Y-%m-%dT%H:%M:%SZ")),
        ("endtime",end.strftime("%Y-%m-%dT%H:%M:%SZ")),("timestep","60"),
        ("parameters",",".join(PARAMETERS)),
    ]
    return parse_response(fetch(API+"?"+urllib.parse.urlencode(params+filters),cache))


def stations_for_town(town, center, cache):
    candidates = {}
    for year in (2021,2026):
        start = pd.Timestamp(f"{year}-07-12T12:00Z")
        stations,_ = fmi([("place",town),("maxlocations","5")],start,start,cache)
        for coords,(station,name) in stations.items():
            distance = distance_km(center,coords)
            if distance<=MAX_DISTANCE_KM:
                candidates[station] = (distance,name)
    return sorted(candidates.items(),key=lambda x:x[1][0])


def observation_frame(group, station_map, cache):
    query_ids = sorted({station for town in group["town"] for station,_ in station_map.get(town,[])})
    if not query_ids:
        return []
    start,end = group["cutoff"].min()-pd.Timedelta(hours=2),group["cutoff"].max()
    _, observations = fmi([("fmisid",station) for station in query_ids],start,end,cache)
    result = []
    for game in group.itertuples(index=False):
        stamp = int(game.cutoff.timestamp())
        choices = station_map.get(game.town,[])
        entry = {"game_id":game.game_id, "kickoff_utc":game.date, "cutoff_utc":game.cutoff}
        for name, keys in (
            ("air",("t2m","rh")), ("wind",("ws_10min","wd_10min")), ("rain",("r_1h",)),
            ("pressure",("p_sea",)),
        ):
            row = {}
            distance, station, station_name = np.nan, None, None
            for candidate,(km,location) in choices:
                current = observations.get((candidate,stamp),{})
                if all(np.isfinite(current.get(key,np.nan)) for key in keys):
                    row, distance, station, station_name = current,km,candidate,location
                    break
            entry.update({f"{name}_station_id":station, f"{name}_station":station_name,
                          f"{name}_town_distance_km":distance})
            if name=="air":
                entry["weather_temp_c"] = row.get("t2m",np.nan)
                entry["weather_humidity_percent"] = row.get("rh",np.nan)
            elif name=="wind":
                speed, direction = row.get("ws_10min",np.nan),row.get("wd_10min",np.nan)
                entry["weather_wind_speed_ms"] = speed
                entry["weather_gust_ms"] = row.get("wg_10min",np.nan)
                direction = direction if 0<=direction<=360 else np.nan
                entry["weather_wind_direction_deg"] = direction
                entry["weather_wind_east_ms"] = -speed*np.sin(np.deg2rad(direction))
                entry["weather_wind_north_ms"] = -speed*np.cos(np.deg2rad(direction))
            elif name=="rain":
                hourly = [observations.get((station,stamp-i*3600),{}).get("r_1h",np.nan) for i in range(3)]
                raw = np.asarray(hourly)
                # FMI codes -1 as dry, 0 as trace, and NaN as missing.
                valid = (raw == -1) | (raw >= 0)
                entry["weather_precip_observed_1h"] = float(raw[0]>=0) if valid[0] else np.nan
                hourly = np.where(valid,np.maximum(raw,0),np.nan)
                entry["weather_rain_1h_mm"] = hourly[0]
                entry["weather_rain_3h_mm"] = np.sum(hourly)
            else:
                entry["weather_pressure_hpa"] = row.get("p_sea",np.nan)
        result.append(entry)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-file",type=Path,required=True,help="CSV from export_match_context.py.")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cache",type=Path,required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    games = pd.read_csv(args.context_file,usecols=["game_id","date","town"])
    games["date"] = pd.to_datetime(games["date"],utc=True)
    games = games.loc[games["date"].dt.year>=START_YEAR].copy()
    games["cutoff"] = (games["date"]-BUFFER).dt.floor("h")
    centers = town_centers(sorted(games["town"].dropna().unique()),args.cache)
    batches = [g for _,g in games.groupby(games["cutoff"].view("int64")//(3*86400*10**9))]
    rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        maps = pool.map(lambda town:stations_for_town(town,centers[town],args.cache),centers)
        station_map = dict(zip(centers,maps))
        print(f"Mapped {sum(bool(v) for v in station_map.values())}/{len(centers)} Finnish towns. Fetching {len(batches)} batches.")
        for i,batch in enumerate(pool.map(lambda games:observation_frame(games,station_map,args.cache),batches),1):
            rows.extend(batch)
            if i%20==0 or i==len(batches):
                print(f"{i}/{len(batches)} FMI batches")
    weather = games[["game_id","town"]].merge(pd.DataFrame(rows),on="game_id",how="left",validate="one_to_one")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    weather.to_csv(args.output,index=False)
    print(f"{len(games)} matches. Non-missing observations:")
    print(weather.filter(regex="^weather_").count().to_string())


if __name__=="__main__":
    main()
