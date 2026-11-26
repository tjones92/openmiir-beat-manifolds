"""Package native-time PC scores and the matching WAV in an offline viewer."""
import base64
import json
from pathlib import Path

import numpy as np


def viewer(out, data, cfg):
    template=(Path(__file__).parent/"viewer_template.html").read_text(encoding="utf-8")
    scores=data["scores_uv"][:,:,:3]
    audit=json.loads((out/"preprocessing.json").read_text())
    payload=dict(scores=np.round(scores,3).tolist(), grid=data["midi_time_s"].tolist(),
                 fs=float(data["fs_hz"]), limit=float(np.max(abs(scores)))*1.08,
                 variance=np.round(100*data["variance_uv2"][:3]/data["variance_uv2"].sum(),1).tolist(),
                 duration=audit["wav_duration_s"], first=cfg["first_music_beat"])
    wav=base64.b64encode(Path(audit["paths"]["wav"]).read_bytes()).decode("ascii")
    html=template.replace("__DATA__",json.dumps(payload,separators=(",",":"))).replace("__WAV__",wav)
    (out/"trajectory_viewer.html").write_text(html,encoding="utf-8")
