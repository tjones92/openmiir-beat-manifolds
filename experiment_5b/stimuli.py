"""OpenMIIR stimulus metadata, audio paths and librosa beat annotations for one stimulus version."""
import hashlib
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def load_config():
    cfg = json.loads((HERE / "config.json").read_text())
    cfg["_root"] = (HERE / cfg["openmiir_root"]).resolve()
    return cfg


def resolve(cfg, rel):
    return (HERE / rel).resolve()


def _sheet_rows(path):
    z = zipfile.ZipFile(path)
    strings = [''.join(t.text or '' for t in si.iter(f"{{{NS['m']}}}t"))
               for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS)]
    rows = []
    for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(f"{{{NS['m']}}}row"):
        vals = {}
        for c in row.findall("m:c", NS):
            v = c.find("m:v", NS)
            if v is not None:
                col = ''.join(ch for ch in c.get("r") if ch.isalpha())
                vals[col] = strings[int(v.text)] if c.get("t") == "s" else v.text
        rows.append(vals)
    return rows


def metadata(cfg):
    """One dict per stimulus from Stimuli_Meta.<version>.xlsx, plus resolved audio and beat files."""
    root, ver = cfg["_root"], cfg["stimulus_version"]
    rows = _sheet_rows(root / "meta" / f"Stimuli_Meta.{ver}.xlsx")
    header = rows[0]
    key = {v: k for k, v in header.items()}
    out = {}
    for r in rows[1:]:
        try:
            sid = int(float(r.get(key["id"], "x")))
        except ValueError:
            continue
        if sid in out:
            continue
        get = lambda name: r.get(key[name])
        if not str(get("audio file")).lower().endswith(".wav"):   # summary rows below the table
            continue
        audio = root / "audio" / f"full.{ver}" / get("audio file")
        if not audio.exists():                       # full.v1 links the unchanged files to full.v2
            audio = root / "audio" / "full.v2" / get("audio file")
        out[sid] = dict(id=sid, title=get("song"), audio=audio,
                        song_plus_cue_s=float(get("length of song+cue (sec)")),
                        cue_s=float(get("length of cue (sec)")), cue_bpm=float(get("cue bpm")),
                        beats_per_bar=int(float(get("beats per bar"))), cue_bars=int(float(get("cue bars"))),
                        measured_bpm=float(get("measured bpm")),
                        beats_file=root / "meta" / f"beats.{ver}" / f"{sid}_beats.txt",
                        cue_beats_file=root / "meta" / f"beats.{ver}" / f"{sid}_cue_beats.txt")
    return out


def librosa_beats(meta):
    """Librosa music beats on the full cue+song timeline, and the file's stated cue offset."""
    lines = meta["beats_file"].read_text().splitlines()
    offset = float(lines[0].split(":")[1])
    beats = np.array([float(v) for v in lines[1:] if v.strip()])
    return offset + beats, offset


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
