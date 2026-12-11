"""Exp82 from scratch at 6000 steps, followed by the existing Exp86 recipe runner."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from scripts import exp90_91_mixture_transfer as post

BASE = post.EXPERIMENTS['92']['base']
STEPS = 6000
AUDIT = Path('results/exp92.pretraining.startup.json')


def output(suffix):
    return Path('results') / f'{BASE}{suffix}'


def training_config(reference):
    required = {'init_seed':123, 'num_iterations':5040, 'init_from':None, 'resume_from_step':-1,
        'depth':12, 'aspect_ratio':64, 'head_dim':128, 'max_seq_len':1024, 'window_pattern':'L',
        'batch_size':512, 'device_batch_size':32, 'log_packed_source_tokens':True,
        'mixture':'configs/mixtures/exp20_code_heavy.json', 'mixture_schedule':None, 'fp8':False,
        'model_tag':post.REFERENCE_BASE,'embedding_lr':.3,'unembedding_lr':.008,'matrix_lr':.02,
        'scalar_lr':.5,'weight_decay':.28,'warmup_steps':40,'warmdown_ratio':.65,'final_lr_frac':.05}
    if any(reference.get(k) != v for k,v in required.items()):
        raise ValueError('Reference is not the designated from-scratch Exp82 configuration')
    # Preserve every recorded option, including diagnostics and optimization.
    return reference | {'num_iterations':STEPS, 'model_tag':BASE}


def training_command(config):
    command = [sys.executable, '-u', '-m', 'scripts.base_train']
    for key,value in config.items():
        if value is None or value is False:
            continue
        flag = '--'+key.replace('_','-')
        command.append(flag if value is True else f'{flag}={value}')
    return command


def terminal_muon(steps):
    """Expected last-update metadata of the unchanged d12/batch-512 schedules."""
    warmdown=round(.65*steps)
    progress=(warmdown-1)/warmdown
    return {'momentum':.97*(1-progress)+.90*progress,
            'weight_decay':.28*.5*(1+math.cos(math.pi*(steps-1)/steps))}


def check_terminal_layout(layout, steps):
    expected=terminal_muon(steps)
    for group in layout['groups']:
        if group['kind']=='muon':
            for name,value in expected.items():
                if not math.isclose(group[name],value,rel_tol=1e-10,abs_tol=1e-14):
                    raise ValueError(f'Unexpected terminal pretraining Muon {name}')
                # Only validated horizon-dependent values are excluded from the
                # structural comparison. The actual optimizer state is untouched.
                del group[name]


def budget(observed=None):
    costs = post.budget(observed=observed, base_steps=STEPS)
    return costs | {'new_pretraining_flops':costs['inherited_parent'],
                    'new_experiment_flops':costs['projected_total'],
                    'exact_planned_flop_sum':sum(int(v) for v in
                        [costs['inherited_parent'], *costs['planned_stage_flops']]),
                    'new_pretraining_slots':STEPS*512*1024,
                    'budget_percent':100*costs['projected_total']/post.LIMIT,
                    'guarded_budget_percent':100*costs['guarded_total']/post.LIMIT}


def unused(root):
    post.unused(root,'92',initial=True)
    folder = Path(root)/'base_checkpoints'/BASE
    if folder.exists():
        raise FileExistsError(f'Existing Exp92 base; no continuation/overwrite: {folder}')


def stage_reports(reference):
    reports=[]
    for i,meta in enumerate(reference):
        stage=meta['compute_ledger']['stages'][-1]
        source='base' if i==0 else 'sft' if i==1 else 'rl'
        value=post.official_result(stage['model_tag'],source,stage['step'] if i<2 else None)
        post.validate_report(value,meta['compute_ledger']['train_flops'])
        reports.append(value)
    return reports


def preflight(root):
    started=time.time()
    root=Path(root).resolve()
    unused(root)
    provenance=post.provenance()
    flops=post.flops_preflight()
    plan,reference,_=post.reference_chain(root)
    expected=training_config(reference[0]['user_config'])
    if reference[0]['mixture'] != post.EXPERIMENTS['92']['mixture']:
        raise ValueError('Reference pretraining mixture differs')
    reference_optimizer=post.optimizer_preflight(root,'92',base_tag=post.REFERENCE_BASE,step=5040)
    manifests,frozen=post.data_checks(root,reference[-1]['compute_ledger']['stages'])
    prefix,captured=post.replay_reference(root,plan,reference[1])
    tokenizer=root/'tokenizer/tokenizer.pkl'
    if post.sha256_file(tokenizer) != plan['tokenizer_sha256']:
        raise ValueError('Tokenizer differs from the saved Control inventory')
    reports=stage_reports(reference)
    for path in [tokenizer,root/'tokenizer/token_bytes.pt',Path(post.PLAN),
        Path('results/exp34_sft_token_census.json'),Path('results/d12_exp82_seed123_sft50.prefix_audit.json'),
        *(Path('results')/f"{m['compute_ledger']['stages'][-1]['model_tag']}.json" for m in reference),
        *(Path(p) for p in ('scripts/base_train.py','scripts/chat_sft.py','scripts/exp92_pretraining.py',
            'scripts/exp90_91_mixture_transfer.py','scripts/exp89_replication.py','nanochat/gpt.py',
            'nanochat/common.py','nanochat/checkpoint_manager.py','nanochat/loss_eval.py',
            'nanochat/dataloader.py','nanochat/pretrain_seed.py','nanochat/sft_token_sampler.py',
            'nanochat/sft_prefix_audit.py','runs/exp92_seed123_6000_exp86_recipe.sh',
            'runs/exp90_91_mixture_transfer_common.sh','configs/mixtures/exp20_code_heavy.json'))]:
        frozen[str(path)]=post.sha256_file(path)
    reference_folder=root/'base_checkpoints'/post.REFERENCE_BASE
    for name in ('model_005040.pt','meta_005040.json','optim_005040_rank0.pt'):
        path=reference_folder/name
        frozen[str(path)]=post.sha256_file(path)
    observed=[s['flops'] for s in reference[-1]['compute_ledger']['stages'][1:]]
    return {'started_unix':started,'preflight_seconds':time.time()-started,
        'expected_user_config':expected,'training_command':training_command(expected),
        'reference_base_metadata':reference[0],'reference_stage_reports':reports,
        'reference_optimizer_preflight':reference_optimizer,
        'reference_pretraining_fingerprints':reference[0]['compute_ledger']['stages'][0]['data'],
        'reference_packed_tokens':reference[0].get('dataloader_state_dict',{}).get('packed_tokens'),
        'expected_sft_prefix':prefix,'reference_consumed_prefix_captured':captured is not None,
        'frozen_sha256':frozen,'provenance':provenance,'flops_check':flops,'manifests':manifests,
        'costs':budget(observed)}


def verify_base(root, require_metrics=False):
    audit=post.read(AUDIT)
    post.frozen_check(audit)
    if audit['expected_user_config'] != training_config(audit['reference_base_metadata']['user_config']):
        raise ValueError('Startup configuration no longer matches the original Exp82 recipe')
    _,meta=post.checkpoint(Path(root),'base',BASE,STEPS)
    post.base_compatibility('92',meta,audit['reference_base_metadata'])
    stage=meta['compute_ledger']['stages'][0]
    if (meta['user_config'] != audit['expected_user_config'] or
            stage['data'] != audit['reference_pretraining_fingerprints'] or
            meta.get('parent_ledger',{}).get('stages') != []):
        raise ValueError('Exp92 changed more than the pretraining horizon/tag or did not start from scratch')
    packed=meta.get('dataloader_state_dict',{}).get('packed_tokens')
    if (not isinstance(packed,dict) or set(packed) != {'finemath','codeparrot'} or
            any(type(v) is not int or v <= 0 for v in packed.values()) or sum(packed.values()) != STEPS*512*1024):
        raise ValueError('Missing or inconsistent consumed packed-source counters')
    optimizer=Path(root)/'base_checkpoints'/BASE/f'optim_{STEPS:06d}_rank0.pt'
    if not optimizer.is_file() or not optimizer.stat().st_size:
        raise FileNotFoundError('Missing Exp92 corresponding optimizer state')
    report=post.official_result(BASE,'base',STEPS)
    post.validate_report(report,meta['compute_ledger']['train_flops'])
    # Use actual fixed pretraining cost and the saved conservative remaining costs.
    if meta['compute_ledger']['train_flops']+sum(audit['costs']['guarded_stage_flops']) >= post.LIMIT:
        raise ValueError('Actual base leaves insufficient guarded post-training budget')
    if require_metrics:
        metrics=post.read(output('.metrics.json'))
        if metrics['checkpoint_uid'] != stage['uid']:
            raise ValueError('Pretraining metrics do not identify the completed base')
        for path,digest in metrics['file_sha256'].items():
            if post.sha256_file(path) != digest:
                raise ValueError('Exp92 base bytes changed after pretraining verification')
    return audit,meta,report


def finish(root):
    if output('.metrics.json').exists():
        raise FileExistsError(output('.metrics.json'))
    audit,meta,report=verify_base(root)
    log=output('.training.log').read_text()
    updates=[int(v) for v in re.findall(r'(?m)^step (\d+)/06000 ',log)]
    if updates != list(range(STEPS)):
        raise ValueError('Incomplete Exp92 pretraining update log')
    memory=re.search(r'Peak memory usage: ([\d.]+)MiB',log)
    loop=meta['loop_state']
    if memory is None or not all(math.isfinite(v) and v>0 for v in
            (float(memory[1]),meta['val_bpb'],loop['min_val_bpb'],loop['total_training_time'])):
        raise ValueError('Missing pretraining BPB, memory or runtime evidence')
    packed=meta['dataloader_state_dict']['packed_tokens']
    folder=Path(root)/'base_checkpoints'/BASE
    metrics={'checkpoint':f'base:{BASE}:{STEPS}','checkpoint_uid':meta['compute_ledger']['stages'][0]['uid'],
        'optimizer_updates':STEPS,'tokens':STEPS*512*1024,'packed_source_tokens':packed,
        'packed_source_proportions':{k:v/sum(packed.values()) for k,v in packed.items()},
        'nominal_mixture':meta['mixture'],'validation_bpb':meta['val_bpb'],'minimum_validation_bpb':loop['min_val_bpb'],
        'source_epochs':{k:v.get('epoch') for k,v in meta['dataloader_state_dict'].get('sources',{}).items()},
        'training_seconds':loop['total_training_time'],'peak_allocated_gpu_memory_mib':float(memory[1]),
        'cumulative_flops':meta['compute_ledger']['train_flops'],
        'wall_seconds_including_preflight_and_evaluation':time.time()-audit['started_unix'],
        'comparison_to_exp86':post.report_comparison(report,audit['reference_stage_reports'][0]),
        'file_sha256':{str(folder/name):post.sha256_file(folder/name) for name in
            ('model_006000.pt','meta_006000.json','optim_006000_rank0.pt')}}
    with output('.metrics.json').open('x') as stream:
        json.dump(metrics,stream,indent=2)
    print(json.dumps(metrics,indent=2))


def train(root):
    import torch
    audit=post.read(AUDIT)
    post.frozen_check(audit)
    if audit['expected_user_config'] != training_config(audit['reference_base_metadata']['user_config']):
        raise ValueError('Changed startup pretraining configuration')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Exp92 requires exactly one visible CUDA GPU')
    if (Path(root)/'base_checkpoints'/BASE).exists() or output('.json').exists():
        raise FileExistsError('Exp92 pretraining output already exists; do not resume')
    if audit['training_command'] != training_command(audit['expected_user_config']):
        raise ValueError('Saved training command differs from the verified configuration')
    subprocess.run(audit['training_command'],check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('budget','preflight','start','train','finish'))
    parser.add_argument('--base-dir',type=Path)
    args=parser.parse_args()
    if args.mode=='budget':
        print(json.dumps(budget(),indent=2));return
    if args.base_dir is None:
        parser.error('--base-dir required')
    if sys.flags.optimize:
        raise ValueError('Mandatory checks require assertions enabled')
    os.environ['NANOCHAT_BASE_DIR']=str(args.base_dir.resolve())
    if args.mode in ('start','preflight'):
        audit=preflight(args.base_dir)
        if args.mode=='start':
            with AUDIT.open('x') as stream:json.dump(audit,stream,indent=2)
        print(json.dumps(audit['costs'],indent=2))
    elif args.mode=='train':
        train(args.base_dir)
    else:
        finish(args.base_dir)


if __name__=='__main__':main()
