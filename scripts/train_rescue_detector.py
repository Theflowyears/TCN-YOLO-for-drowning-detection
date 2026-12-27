"""Isolated single-class localization run, starting with a generic detector."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from collections import deque
import subprocess

import psutil
import torch
from ultralytics import YOLO
import yaml

ROOT = Path(__file__).resolve().parents[1]


class Budget:
    def __init__(self, out, duty, *, check_every=8, min_free_vram_gb=1.2, min_avail_ram_gb=4.5, max_gpu_load=80, max_gpu_temp=85):
        self.duty, self.out = duty, out
        self.check_every = check_every
        self.min_free_vram_gb = min_free_vram_gb
        self.min_avail_ram_gb = min_avail_ram_gb
        self.max_gpu_load = max_gpu_load
        self.max_gpu_temp = max_gpu_temp
        self.i = 0
        self.start = None
        self.samples = deque()
        self.last_sample = -float('inf')
        self.last_temp = None

    def load(self):
        now=time.monotonic()
        if now-self.last_sample>=5:
            self.last_sample=now
            try:
                output=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=utilization.gpu,temperature.gpu',
                    '--format=csv,noheader,nounits'],text=True,timeout=2,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                parts=[float(x.strip()) for x in output.strip().split(',') if x.strip()]
                if parts:
                    self.samples.append((now,parts[0]))
                if len(parts)>1:
                    self.last_temp=parts[1]
            except (ValueError,subprocess.SubprocessError,OSError):
                pass
        while self.samples and now-self.samples[0][0]>30:
            self.samples.popleft()
        return sum(v for _,v in self.samples)/len(self.samples) if self.samples else None

    def epoch_start(self, trainer):
        self.start=None
        self.samples.clear()
        self.last_sample=-float('inf')

    def __call__(self, trainer):
        if self.start is None:
            self.start = time.monotonic()
        self.i += 1
        if self.i % self.check_every:
            return
        torch.cuda.synchronize()
        duration = time.monotonic()-self.start
        free, total = torch.cuda.mem_get_info()
        ram = psutil.virtual_memory()
        free_gb = free / 2**30
        avail_gb = ram.available / 2**30
        if free_gb < self.min_free_vram_gb:
            torch.cuda.empty_cache()
        load=self.load()
        temp=self.last_temp
        cpu=psutil.cpu_percent()
        duty=self.duty
        if (free_gb<self.min_free_vram_gb or avail_gb<self.min_avail_ram_gb or cpu>=88
                or (load is not None and load>self.max_gpu_load)
                or (temp is not None and temp>=self.max_gpu_temp)):
            duty=min(.45,duty)
        if (free_gb<min(1.0,self.min_free_vram_gb) or avail_gb<min(2.5,self.min_avail_ram_gb) or cpu>=95
                or (self.max_gpu_load<98 and load is not None and load>95)
                or (temp is not None and temp>=self.max_gpu_temp+3)):
            duty=min(.25,duty)
        with self.out.open("a") as f:
            print(self.i,round(duration,3), round(free_gb,2), round(avail_gb,2), duty,cpu,load,temp,file=f)
        if duty < 0.99 or free_gb < 1.0:
            time.sleep(duration*(1/duty-1) + (1.0 if free_gb < 1.0 else 0.0))
        self.start = time.monotonic()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--initial",type=Path,required=True)
    p.add_argument("--model-cfg",type=Path,default=None)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--patience",type=int,default=5)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--nbs",type=int,default=64)
    p.add_argument("--size",type=int,default=640)
    p.add_argument("--lr",type=float,default=.0008)
    p.add_argument("--cos-lr",action="store_true")
    p.add_argument("--warmup-epochs",type=float,default=None)
    p.add_argument("--mosaic",type=float,default=.15)
    p.add_argument("--mixup",type=float,default=0.0)
    p.add_argument("--scale",type=float,default=0.5)
    p.add_argument("--hsv-h",type=float,default=0.015)
    p.add_argument("--hsv-s",type=float,default=0.7)
    p.add_argument("--hsv-v",type=float,default=0.4)
    p.add_argument("--box",type=float,default=7.5)
    p.add_argument("--dfl",type=float,default=1.5)
    p.add_argument("--erasing",type=float,default=0.4)
    p.add_argument("--freeze",type=int,default=0)
    p.add_argument("--multi-scale",action="store_true")
    p.add_argument("--close-mosaic",type=int,default=None)
    p.add_argument("--duty",type=float,default=.75)
    p.add_argument("--vram-fraction",type=float,default=.63)
    p.add_argument("--check-every",type=int,default=8)
    p.add_argument("--max-gpu-load",type=int,default=80)
    p.add_argument("--max-gpu-temp",type=int,default=85)
    p.add_argument("--min-avail-ram",type=float,default=3.0)
    p.add_argument("--min-free-vram",type=float,default=1.2)
    p.add_argument("--low-priority",action="store_true")
    p.add_argument('--workers',type=int,default=1)
    args = p.parse_args()
    if (not 0<=args.workers<=4 or args.out.exists() or not 0 < args.duty <= 1.0
            or min(args.batch,args.nbs,args.size,args.epochs,args.patience,args.check_every)<1
            or not 10 <= args.max_gpu_load <= 100
            or not 60 <= args.max_gpu_temp <= 95
            or args.min_avail_ram < 1.0 or args.min_free_vram < 0.5
            or not .15 <= args.vram_fraction <= .85 or not 0 <= args.mosaic <= 1
            or not 0 <= args.mixup <= 1 or not 0 <= args.scale <= 0.9):
        p.error("new output directory and valid compute budget required")
    spec = yaml.safe_load(args.data.read_text())
    train = Path(spec["train"]).read_text().splitlines()
    val = Path(spec["val"]).read_text().splitlines()
    if not train or not val or set(train)&set(val) or any("DJI_0804" in x for x in train):
        p.error("invalid or contaminated input")
    args.out.mkdir(parents=True)
    prov_files = [args.initial, args.data, Path(spec["train"]), Path(spec["val"])]
    if args.model_cfg is not None:
        prov_files.append(args.model_cfg)
    provenance = {str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in prov_files}
    (args.out/"provenance.json").write_text(json.dumps(provenance, indent=2))
    (args.out/'run.json').write_text(json.dumps(vars(args),default=str,indent=2))
    if args.low_priority:
        try:
            psutil.Process().nice(getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10))
        except (psutil.Error, OSError, AttributeError):
            pass
    torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    torch.set_num_threads(2 if args.low_priority else 4)
    # Ultralytics checks AMP using a generic local model. Avoid downloading another
    # copy into the working tree when the verified probe is already present.
    import ultralytics
    probe = ROOT/"weights/pretrained/ultralytics_amp_yolo26n.pt"
    if probe.is_file() and hashlib.sha256(probe.read_bytes()).hexdigest()=="9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef":
        ultralytics.YOLO = lambda name,*a,**kw: YOLO(str(probe) if name=="yolo26n.pt" else name,*a,**kw)
    model = YOLO(str(args.model_cfg)).load(str(args.initial)) if args.model_cfg is not None else YOLO(str(args.initial))
    budget=Budget(args.out/'resources.log',args.duty,check_every=args.check_every,
                  min_free_vram_gb=args.min_free_vram,min_avail_ram_gb=args.min_avail_ram,
                  max_gpu_load=args.max_gpu_load,max_gpu_temp=args.max_gpu_temp)
    model.add_callback('on_train_epoch_start',budget.epoch_start)
    model.add_callback('on_train_batch_end',budget)
    close_mosaic = int(args.epochs>1) if args.close_mosaic is None else args.close_mosaic
    warmup_epochs = min(1,args.epochs-1) if args.warmup_epochs is None else args.warmup_epochs
    model.train(data=str(args.data.resolve()), project=str(args.out.resolve()), name="detector",
                optimizer="AdamW", lr0=args.lr, cos_lr=args.cos_lr, warmup_epochs=warmup_epochs,
                imgsz=args.size, batch=args.batch, nbs=args.nbs, epochs=args.epochs, patience=args.patience, seed=42,
                device=0, workers=args.workers, cache=False, amp=True, plots=False,
                mosaic=args.mosaic, mixup=args.mixup, scale=args.scale,
                hsv_h=args.hsv_h, hsv_s=args.hsv_s, hsv_v=args.hsv_v, multi_scale=args.multi_scale,
                box=args.box, dfl=args.dfl, erasing=args.erasing, freeze=args.freeze or None,
                close_mosaic=close_mosaic, degrees=3, verbose=False, deterministic=True)


if __name__=="__main__":
    main()

