"""Entry point for a research extension, preserving all DG-v2 matrix guards."""
import argparse
from pathlib import Path
import yaml
from src.research.b2_style_training import B2StyleMethod
from src.training.dg_v2 import train_epoch_run

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--stop-after-epoch',type=int)
    a=p.parse_args()
    train_epoch_run(yaml.safe_load(Path(a.config).read_text()),a.stop_after_epoch,method=B2StyleMethod())
