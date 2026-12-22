"""Check the published audit or rebuild it from measured features, from the repo root."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

A = Path('audit')
ROOT = Path(__file__).resolve().parent.parent
PROGRAMS = ["selection", "exposure", "animals", "stability", "controls", "curve"]


def verify_manifest(filename):
    rows = (A/filename).read_text().splitlines()
    for row in rows:
        digest, path = row.split('  ', 1)
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    print("Matched",len(rows),filename,flush=True)


def invoke(program,*args):
    print("Running",program,*args,flush=True)
    subprocess.run([sys.executable, str(A/'src'/(program+'.py')),*args],check=True)


def inspect():
    import fitz
    import numpy as np
    import pandas as pd
    import xml.etree.ElementTree as ET
    def df(k):
        return pd.read_csv(A/"tables"/(k+".csv"))
    # Validate released claims against tables independently of the report text.
    z=df("19_rank_summary").query("task not in ['UK paired','Italy']")
    assert z.distinct.sum()==58 and z.folds.sum()==84 and z.reversals.sum()==208
    w=df("30_performance").query("task=='Seven species'").set_index("weight")
    assert np.allclose(w.loc[["unit","call"],"delta_f1"],[.00445515179,-.01221924147])
    a=df("23_subsets").query('refit_ba <= .5')
    assert len(a)==31 and a.excludes_99030.all() and a.removed.min()==3
    b=df("27_presence").query("task=='UK paired'").set_index("present")
    assert b.at[0,"valid"]==0 and b.at[1,"valid"]==165 and b.at[0,"failures"]==89
    assert len(df("26_exchange"))==1024 and len(df("28_curve"))==96
    assert np.isclose(df("29_transfer").family_auc.mean(),.593877605466)
    plots=sorted((A/'figures').glob("*.svg"))
    assert len(plots)==24
    for plot in plots:
        assert ET.parse(plot).getroot().tag.endswith('svg')
    book=fitz.open(A/'Goat_Model_Selection_Audit_A19_A30.pdf')
    assert len(book)==len(book.get_toc())==15
    for i,page in enumerate(book):
        assert len(page.get_text())>400
        if 2<=i<14:
            assert len([x for x in page.get_xobjects() if x[2]==0])==2
            assert len(page.get_links())==1
        for x,y,r,b,*_ in page.get_text("words"):
            assert x>=0 and y>=0 and r<=page.rect.width+1 and b<=page.rect.height+1
    print("Verified study totals, 24 vector panels and 15 report pages.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions.")
    os.chdir(ROOT)
    parser=argparse.ArgumentParser(description=__doc__)
    option=parser.add_mutually_exclusive_group()
    option.add_argument('--refit',action="store_true",help="Overwrite derived results and regenerate the report.")
    option.add_argument('--rebuilt',action="store_true",help="Allow different output bytes after refitting.")
    parser.add_argument('--zip',help="Optional original VOCAPRA zip for remeasurement, with --refit only.")
    args=parser.parse_args()
    if args.zip and not args.refit:
        parser.error("--zip requires --refit")
    verify_manifest("INPUTS.sha256")
    if not (args.refit or args.rebuilt):
        verify_manifest('SHA256SUMS.txt')
    if not args.zip and not args.rebuilt:
        verify_manifest("BANDS.sha256")
    invoke("bands",*(["--zip",args.zip] if args.zip else []))
    for program in PROGRAMS:
        invoke(program,*([] if args.refit else ["--check"]))
    if args.refit:
        invoke('report')
    inspect()
