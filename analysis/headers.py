import io
import sys
import wave
import zipfile
from pathlib import Path

import pandas as pd
from extract import load_uk

out = Path("results")


def inspect(name, b):
    assert b[0:4] == b"RIFF" and b[8:12] == b"WAVE"
    length = int.from_bytes(b[4:8], "little") + 8
    with wave.open(io.BytesIO(b)) as obj:
        width = obj.getsampwidth() * obj.getnchannels()
        samples = obj.getnframes()
        got = len(obj.readframes(samples)) // width
    return dict(
        file=name,
        header_minus_actual_bytes=length - len(b),
        expected_samples=samples,
        decoded_samples=got,
    )


for db in ["IT", "UK"]:
    if db == "IT":
        with zipfile.ZipFile(sys.argv[1]) as z:
            rows = [inspect(n, z.read(n)) for n in z.namelist() if n.lower().endswith(".wav")]
    else:
        rows = [inspect(m["file"], b) for m, b in load_uk()]
    d = pd.DataFrame(rows)
    d.to_csv(out / (db + "_headers.csv"), index=False)
    print(
        db,
        d.header_minus_actual_bytes.value_counts().head().to_dict(),
        (d.decoded_samples != d.expected_samples).sum(),
    )
    a = pd.read_csv(out / (db + "_calls.csv")).set_index("file").loc[d.file]
    assert ((a.clip_s * a.sr).round().to_numpy() == d.decoded_samples.to_numpy()).all()
