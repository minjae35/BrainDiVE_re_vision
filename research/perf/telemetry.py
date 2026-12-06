"""Consolidate the three synchronized lanes, including sampled utilization and board memory."""
from integrate import CODE
import csv
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path


def monitor(path):
    with path.open('x',buffering=1) as f:
        out=csv.writer(f)
        out.writerow(['t','uuid','util','used_mib'])
        while True:
            lines=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,utilization.gpu,memory.used',
                                           '--format=csv,noheader,nounits'],text=True)
            now=time.monotonic()
            for row in csv.reader(lines.splitlines(),skipinitialspace=True):
                out.writerow([now,*row])
            time.sleep(1)


def summarize(root):
    def load(p):
        return json.loads(p.read_text())
    with (root/'telemetry.csv').open() as f:
        samples=list(csv.DictReader(f))
    devices=[load(root/f'gpu-{r}/device.json') for r in range(3)]
    if len({d['uuid'] for d in devices})!=3:
        raise ValueError('Workers did not use three distinct devices')
    modes={}
    measured={p.parent.name.split('-',1)[1] for p in (root/'gpu-0').glob('0-*/measurement.json')}
    for mode in sorted(measured):
        trials=[]
        for rep in range(2):
            rows=[load(root/f'gpu-{r}/{rep}-{mode}/measurement.json') for r in range(3)]
            if any(row['status']!='ok' for row in rows):
                trials.append(dict(passed=False,status=[r['status'] for r in rows]))
                continue
            duration=max(r['end'] for r in rows)-min(r['start'] for r in rows)
            gpu=[]
            for d,r in zip(devices,rows):
                active=[s for s in samples if s['uuid']==d['uuid'] and r['start']<=float(s['t'])<=r['end']]
                if not active:
                    raise ValueError('Missing telemetry for '+d['uuid'])
                gpu.append(dict(uuid=d['uuid'],avg_util_pct=statistics.mean(float(s['util']) for s in active),
                                board_peak_mib=max(float(s['used_mib']) for s in active),
                                torch_peak_mib=r['peak_mib'],reserved_mib=r['reserved_mib'],
                                generate_s=r['generate_seconds'],publish_s=r['write_seconds']))
            trials.append(dict(passed=all(v['passed'] for r in rows for v in r['consistency']),
                            images_s=sum(r['images'] for r in rows)/duration,elapsed_s=duration,gpus=gpu))
        modes[mode]=trials
    probes=[root/f'gpu-{r}/roi-gradient.json' for r in range(3)]
    # Read older benchmark summaries without retroactively authorizing their optimized modes.
    gradient_pass=all(p.is_file() and all(load(p)[roi]['passed'] for roi in ('face','text')) for p in probes)
    eligible={k:sum(t['elapsed_s'] for t in v) for k,v in modes.items() if all(t['passed'] for t in v) and (k=='serial' or gradient_pass)}
    if 'serial' not in eligible:
        raise ValueError('Serial reference incomplete')
    # Require speedup in both paired blocks; report all results even if no winner.
    eligible={k:t for k,t in eligible.items() if k=='serial' or
              all(b['elapsed_s']<a['elapsed_s'] for a,b in zip(modes['serial'],modes[k]))}
    best=min(eligible,key=eligible.get)
    rates=[t['images_s'] for t in modes[best]]
    return dict(roi_gradient_passed=gradient_pass,devices=devices,serial_stage_profile=[load(root/f'gpu-{r}/profile.json') for r in range(3)],modes=modes,fixture_winner=best,
                wall_speedup=eligible['serial']/eligible[best],
                generation_hours_at_measured_rate={str(n):[n/max(rates)/3600,n/min(rates)/3600]
                                                    for n in [20000,120000,140000]},
                training=[load(root/f'gpu-{r}/fit.json') for r in range(3)])


def research_budget(root, summary):
    with (CODE/'splits-and-axes.tsv').open() as f:
        splits={(r['subject'],r['split']):int(r['n_train']) for r in csv.DictReader(f,delimiter='\t')}
    with (CODE/'perf/work-plan.tsv').open() as f:
        jobs=list(csv.DictReader(f,delimiter='\t'))
    fits=summary['training']
    train_mode='optimized' if all(f['evaluation_features']['consistent'] and all(
        r['fit_close'] for r in f['runs']) and
        statistics.median(r['seconds'] for r in f['runs'] if r['mode']=='optimized') <
        statistics.median(r['seconds'] for r in f['runs'] if r['mode']=='serial') for f in fits) else 'serial'
    per_rank=[]
    serial_rank=[]
    staged_rank=[]
    for rank,f in enumerate(fits):
        steps=sum((splits[(j['subject'],j['split'])]+63)//64*100 for j in jobs
                  if j['kind']=='fit' and int(j['worker'])==rank)
        times=[r['seconds']/(r['items']/64)*steps/3600 for r in f['runs'] if r['mode']==train_mode]
        per_rank.append([min(times),max(times)])
        baseline=[r['seconds']/(r['items']/64)*steps/3600 for r in f['runs'] if r['mode']=='serial']
        serial_rank.append([min(baseline),max(baseline)])
        if 'resize_seconds' in f and 'fit_prepare_seconds' in f:
            sizes=[splits[(j['subject'],j['split'])] for j in jobs if j['kind']=='fit' and int(j['worker'])==rank]
            overhead=(len(sizes)*f['fit_prepare_seconds']+sum(sizes)/128*f['resize_seconds'])/3600
            staged_rank.append([min(baseline)+overhead,max(baseline)+overhead])
    hours=[max(r[i] for r in per_rank) for i in (0,1)]
    # Account for the largest static shard, 47 of 140 cells.
    gen=[x*141/140 for x in summary['generation_hours_at_measured_rate']['140000']]
    historical=[]
    for rank in range(3):
        for rep in range(2):
            rows=json.loads((root/f'gpu-{rank}/{rep}-serial/measurement.json').read_text())['consistency']
            historical.extend(rows)
    current=[max(r[i] for r in serial_rank) for i in (0,1)]
    pilot_guidance=all(set(f.get('prospective_roi_gradients',{}))=={'face','scene','body','text'}
                       and all(v['passed'] for v in f['prospective_roi_gradients'].values()) for f in fits)
    return dict(training_pilot_roi_gradients_passed=pilot_guidance,serial_history_equivalent=all(x['historical_pixel_max']==0 and x['historical_trace_close']
                                             for x in historical),
                full_floc_sentinel_passed=False,full_floc_sentinel_status="requires epoch-100 full-fLoc readout",
                current_trainer_fit_wall_h=current,
                current_fit_plus_generation_wall_h=[a+b for a,b in zip(current,gen)],
                current_fit_data_prep_and_generation_wall_h=(
                    [max(r[i] for r in staged_rank)+gen[i] for i in range(2)] if len(staged_rank)==3 else None),
                staging_assumption='independent cold image preload per fit, session cache present; NFS state may vary',
                common_capacity=[json.loads((root/f'gpu-{r}/capacity.json').read_text()) for r in range(3)],
                serial_history_max_pixel=max(x['historical_pixel_max'] for x in historical),
                serial_history_max_trace_error=max(x['historical_trace_max_abs'] for x in historical),
                timing_only=True,fit_mode=train_mode,fit_compute_wall_h=hours,
                generation_static_wall_h=gen,fit_plus_generation_compute_wall_h=[a+b for a,b in zip(hours,gen)],
                excludes=['queue','checkpoint I/O','scoring','human evaluation','session cache rebuild'],
                scale_assumption='128 FIT images, 2 batch-64 updates per run; measured widths for three participants, constant update cost within planned shard',
                training_fixture_inputs=[f.get('inputs') for f in fits])

if __name__=='__main__':
    root=Path(sys.argv[2])
    if sys.argv[1]=='monitor':
        monitor(root/'telemetry.csv')
    else:
        summary=summarize(root)
        summary.update(research_budget(root,summary))
        print(json.dumps(summary,indent=2))
