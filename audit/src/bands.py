"""A26. Measure a four-band feature panel on the original Italian archive."""
import argparse
import hashlib
import io
from pathlib import Path
import wave
import zipfile

import numpy as np
import pandas as pd
from scipy.signal import welch

BANDS = [0, 500, 1500, 4000, 8000]
TARGET = Path('audit/tables/26_bands.csv.gz')


def measure(archive):
    source = pd.read_csv("results/IT_groups.csv")
    frames = pd.read_csv("results/IT_calls.csv").set_index("file").clip_s.mul(16000).round().astype(int)
    values = []
    with zipfile.ZipFile(archive) as db:
        assert set(source.file)=={x for x in db.namelist() if x.lower().endswith(".wav")}
        for row in source.itertuples():
            raw = db.read(row.file)
            if hashlib.sha256(raw).hexdigest()!=row.sha256:
                raise ValueError(row.file)
            with wave.open(io.BytesIO(raw)) as w:
                assert w.getnchannels()==1 and w.getsampwidth()==2 and w.getframerate()==16000
                x = np.frombuffer(w.readframes(w.getnframes()),'<i2').astype(float)/32768
            assert len(x)==frames[row.file]
            f,p = welch(x,16000,nperseg=512,noverlap=256)
            out=[]
            for i,(a,b) in enumerate(zip(BANDS,BANDS[1:])):
                keep = (f>=a)&((f<b) if b<8000 else (f<=b))
                power = p[keep].sum()
                assert power>0
                v = p[keep]/power
                # Natural log integrated power and centroid local to this band.
                out += [np.log(power*(f[1]-f[0])),v@f[keep]]
            values.append(out)
    d=pd.DataFrame(values,columns=[f"b{j}_{feat}" for j in range(4) for feat in ["logpower","centroid"]])
    d.insert(0,'file',source.file)
    d.to_csv(TARGET,index=False,float_format='%.12g',compression={'method':'gzip','mtime':0})


def check():
    d=pd.read_csv(TARGET)
    s=pd.read_csv("results/IT_groups.csv")
    assert d.file.equals(s.file) and len(d)==4147 and np.isfinite(d.iloc[:,1:]).all().all()
    for j,(a,b) in enumerate(zip(BANDS,BANDS[1:])):
        assert d[f'b{j}_centroid'].between(a,b).all()
    print("Checked 4,147 measured band records")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--zip")
    args=parser.parse_args()
    if args.zip:
        measure(args.zip)
    check()
