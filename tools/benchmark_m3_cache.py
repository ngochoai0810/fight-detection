"""CPU microbenchmark of full-window CNN vs cached CNN, using the same real M3 checkpoint.

Synthetic images; excludes camera, YOLO, rendering, evidence and notifications.
"""
import argparse
from argparse import Namespace
import hashlib
import json
import platform
from pathlib import Path
import sys
import time
import statistics

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from inference import load_model
from m3_runtime import CachedM3
from temporal import TemporalWindow


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',default=str(Path(__file__).resolve().parents[1]/'results/m3/best.pt'))
    parser.add_argument('--out',required=True)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--updates',type=int,default=24)
    args=parser.parse_args()
    if args.threads<1 or args.updates<1:parser.error('threads and updates must be positive')
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    model=load_model(Namespace(weights=args.weights,model='m3'),torch.device('cpu'))
    images=[torch.rand(3,224,224) for _ in range(16+args.updates)]
    # Prime CPU kernels, both CNN batch sizes and recurrent head.
    with torch.inference_mode():
        model(torch.stack(images[:16]).unsqueeze(0))
        model.encode_frames(images[0].unsqueeze(0))
    full=TemporalWindow(16,5.)
    cached=CachedM3(model,16,5.)
    for i,image in enumerate(images[:16]):
        full.add(i*5/16,image)
        cached.update(i*5/16,image)
    baseline_times=[];cached_times=[];errors=[]
    for i,image in enumerate(images[16:],start=16):
        with torch.inference_mode():
            start=time.perf_counter()
            full.add(i*5/16,image)
            reference=model(torch.stack(full.sample()).unsqueeze(0))
            baseline_times.append(time.perf_counter()-start)
            start=time.perf_counter()
            result=cached.update(i*5/16,image)
            cached_times.append(time.perf_counter()-start)
            errors.append(float((reference-result).abs().max()))
    baseline=statistics.mean(baseline_times)*1000;optimized=statistics.mean(cached_times)*1000
    result=dict(scope='synthetic CPU classifier-only microbenchmark; NOT camera FPS or accuracy',
        weights_sha256=hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
        cpu=platform.processor(),platform=platform.platform(),torch=torch.__version__,threads=args.threads,
        image_size=224,steps=16,window_seconds=5,updates=args.updates,
        baseline_mean_ms=baseline,cached_mean_ms=optimized,speedup=baseline/optimized,
        max_absolute_logit_error=max(errors),baseline_cnn_frames=args.updates*16,
        cached_cnn_frames=args.updates,cache_warmup_cnn_frames=16)
    if result['max_absolute_logit_error']>1e-4:raise RuntimeError('Cached classifier failed numeric equivalence tolerance')
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
