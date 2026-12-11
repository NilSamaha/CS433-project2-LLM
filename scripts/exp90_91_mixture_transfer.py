"""Exp86 post-training recipe on Exp21/Exp05 and the separately trained Exp92 base.

CPU preflight requires original Kuma artifacts, replays the saved Exp83Control
inventory and checks the corresponding optimizer. It uses the official synthetic
FLOP checker without training updates or checkpoint inference.
No missing artifact is reconstructed, substituted or retrained.
"""
import argparse
from contextlib import redirect_stdout
from dataclasses import asdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from nanochat import rl
from nanochat.datapipe import NGRAM, NGRAM_SHORT, exclude_signature, suite_signature
from nanochat.tokenizer import get_tokenizer
from scripts.exp81_control import prepared_jsonl_hash, sha256_file
from scripts.exp82_replication import checkpoint, official_result, BASE as REFERENCE_BASE
from scripts.exp83_refinement import plan_check, stage_check, TAGS as REFERENCE_TAGS
from scripts.exp86_87_math_refinement import parent_check, validate_child, validate_report
from scripts.exp86_audit import provenance
from scripts.exp89_replication import replay_prefix, compare_prefix, read
from scripts.plan_budget import build_model, stage_cost
from scripts.research_assurance import inspect_manifests, manifest_path
from scripts.sft_token_census import load_training_sources

EXPERIMENTS = {
    '90': {'base': 'd12_exp21_full_specialized_long', 'slug': 'exp21',
           'mixture': {'finemath': .5, 'codeparrot': .5},
           'mixture_file': 'configs/mixtures/exp17_full_specialized.json'},
    '91': {'base': 'd12_exp05_specialized', 'slug': 'exp05',
           'mixture': {'fineweb': .4, 'finemath': .3, 'codeparrot': .3},
           'mixture_file': 'configs/mixtures/exp05_specialized.json'},
    '92': {'base': 'd12_exp92_seed123_6000_base', 'slug': 'seed123_6000', 'steps': 6000,
           'mixture': {'finemath': .3, 'codeparrot': .7},
           'mixture_file': 'configs/mixtures/exp20_code_heavy.json'},
    '95': {'base': REFERENCE_BASE, 'slug': 'exp82_wd75', 'warmdown_ratio': .75,
           'mixture': {'finemath': .3, 'codeparrot': .7},
           'mixture_file': 'configs/mixtures/exp20_code_heavy.json'},
}
KINDS = ('sft', 'math', 'code', 'final_math')
TARGETS = (None, ('math', 30_000_000), ('code', 2_500_000), ('math', 2_500_000))
PLAN = 'results/exp83_sft_feasibility.json'
REFERENCE_FINAL = 'd12_exp86_exp84_math_rl_2p5m'
REFERENCE_FINAL_UID = 'b502593dd4eb42debf13a418908546dd'
LIMIT = 3e18
SFT_ARGS = {'num_iterations': 50, 'batch_size': 512, 'device_batch_size': 32,
            'max_seq_len': 1024, 'embedding_lr': .3, 'unembedding_lr': .008, 'matrix_lr': .02,
            'init_lr_frac': .8, 'warmup_ratio': 0., 'warmdown_ratio': .5, 'final_lr_frac': 0.,
            'mixture': 'gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1',
            'token_balanced_candidate': 'Exp83Control', 'val_every': 0, 'save_every': 25,
            'eval_every': 200, 'eval_tokens': 5_242_880}
REPO = Path(__file__).resolve().parents[1]


def base_step(experiment):
    return EXPERIMENTS[experiment].get('steps', 5040)


def sft_args(experiment):
    return SFT_ARGS | {'warmdown_ratio': EXPERIMENTS[experiment].get('warmdown_ratio', .5)}


def report_comparison(actual, reference):
    return {'reference_model': reference['model'],
        'reference_score': reference['summary']['final_score'],
        'score_change_points': 100*(actual['summary']['final_score']-reference['summary']['final_score']),
        'subsets': {name: {'reference_accuracy': ref['accuracy'],
            'accuracy': actual['summary']['subsets'][name]['accuracy'],
            'change_points': 100*(actual['summary']['subsets'][name]['accuracy']-ref['accuracy'])}
            for name, ref in reference['summary']['subsets'].items()}}


def tags(experiment):
    prefix = f"d12_exp{experiment}_{EXPERIMENTS[experiment]['slug']}"
    return tuple(prefix + suffix for suffix in ('_control_sft50', '_math_rl_30m',
                                                '_code_rl_2p5m', '_final_math_rl_2p5m'))


def audit_path(experiment):
    return Path(f'results/exp{experiment}.startup.json')


def prefix_path(experiment):
    return Path(f'results/exp{experiment}.sft_prefix.json')


def stage_paths(root, experiment, index):
    tag = tags(experiment)[index]
    return [Path(root) / ('chatsft_checkpoints' if index == 0 else 'chatrl_checkpoints') / tag,
            *(Path('results') / f'{tag}{suffix}' for suffix in
              ('.json', '.training.log', '.stage-startup.json', '.metrics.json'))]


def unused(root, experiment, first=0, initial=False, allow_pretraining=False):
    paths = []
    for i in range(first, 4):
        paths.extend(stage_paths(root, experiment, i))
    if first == 0:
        paths.append(prefix_path(experiment))
    if initial:
        paths.append(audit_path(experiment))
        # Include unexpected identifiers, not only the four intended tags.
        allowed = {Path('results')/f'{EXPERIMENTS[experiment]["base"]}{suffix}'
                   for suffix in ('.json', '.training.log', '.metrics.json')}
        allowed.add(Path('results/exp92.pretraining.startup.json'))
        for folder in (Path('results'), Path(root)/'chatsft_checkpoints', Path(root)/'chatrl_checkpoints'):
            paths.extend(p for p in folder.glob(f'*exp{experiment}[_.]*')
                         if not (experiment == '92' and allow_pretraining and p in allowed))
    for path in paths:
        if path.exists():
            raise FileExistsError(f'Existing Exp{experiment} output; preserve it: {path}')


def budget(parent_total=None, observed=None, first=0, base_steps=5040):
    model = build_model({})
    base = stage_cost({'stage': 'pretraining', 'steps': base_steps, 'batch_size': 512}, model)[1]
    planned = [stage_cost({'stage': 'sft', 'steps': 50, 'batch_size': 512}, model)[1]]
    planned.extend(stage_cost({'stage': 'rl', f'{domain}_tokens': count}, model)[1]
                   for domain, count in TARGETS[1:])
    observed = planned if observed is None else observed
    if len(observed) != 4 or any(not math.isfinite(v) or v <= 0 for v in observed):
        raise ValueError('Invalid reference stage costs')
    guards = [planned[0]] + [1.2 * max(p, o) for p, o in zip(planned[1:], observed[1:])]
    parent_total = base if parent_total is None else parent_total
    projected, guarded = parent_total + sum(planned[first:]), parent_total + sum(guards[first:])
    if not 0 < parent_total < LIMIT or guarded >= LIMIT:
        raise ValueError('Guarded cumulative FLOP budget exceeded')
    cumulative = parent_total
    by_stage = []
    for i in range(first, 4):
        cumulative += planned[i]
        by_stage.append({'kind': KINDS[i], 'planned_increment': planned[i],
                         'projected_cumulative': cumulative, 'budget_percent': 100*cumulative/LIMIT})
    return {'inherited_parent': parent_total, 'planned_stage_flops': planned,
            'guarded_stage_flops': guards, 'projected_total': projected, 'guarded_total': guarded,
            'incremental_exploration': sum(planned[first:]), 'by_stage': by_stage}


def base_compatibility(experiment, original, reference):
    spec = EXPERIMENTS[experiment]
    steps = base_step(experiment)
    if original['model_config'] != reference['model_config'] or original['model_config'] != asdict(build_model({}).config):
        raise ValueError('Pretrained architecture differs from Exp86')
    ledger = original['compute_ledger']
    if len(ledger['stages']) != 1:
        raise ValueError('Base must have exactly one original pretraining stage')
    stage = ledger['stages'][0]
    if (stage.get('stage') != 'base_train' or stage.get('parent') is not None or
            stage.get('init_from') is not None or stage.get('model_tag') != spec['base'] or
            stage.get('step') != steps or not isinstance(stage.get('uid'), str) or not stage['uid'] or
            original.get('mixture') != spec['mixture'] or stage.get('mixture') != spec['mixture'] or
            set(stage.get('data', {}).get('pretrain', {})) != set(spec['mixture']) or
            set(stage.get('data', {})) != {'pretrain'} or stage.get('tokens') != steps*512*1024 or
            not math.isclose(stage['flops'], ledger['train_flops'], rel_tol=1e-12) or
            not math.isclose(ledger['train_flops'], budget(base_steps=steps)['inherited_parent'], rel_tol=1e-12)):
        raise ValueError('Incorrect base ancestry, mixture, training tokens or compute')
    user = original['user_config']
    required = {'depth': 12, 'aspect_ratio': 64, 'head_dim': 128, 'max_seq_len': 1024,
                'window_pattern': 'L', 'num_iterations': steps, 'batch_size': 512,
                'device_batch_size': 32, 'model_tag': spec['base'], 'mixture': spec['mixture_file']}
    if any(user.get(k) != v for k, v in required.items()) or user.get('init_from') is not None:
        raise ValueError('Historical pretraining configuration differs from designated base')
    for key in ('embedding_lr', 'unembedding_lr', 'matrix_lr', 'scalar_lr', 'weight_decay',
                'warmup_steps', 'warmdown_ratio', 'final_lr_frac'):
        if key not in user or user[key] != reference['user_config'][key]:
            raise ValueError(f'Additional pretraining optimizer/schedule difference: {key}')
    if read(spec['mixture_file'])['sources'] != spec['mixture']:
        raise ValueError('Nominal mixture configuration changed')


def reference_chain(root):
    plan = plan_check(root, PLAN)
    for kind in ('sft', 'math'):
        stage_check(root, PLAN, 'Exp83Control', kind)
    code_step, code, _ = parent_check(root, '86')
    final_step, final = checkpoint(root, 'rl', REFERENCE_FINAL)
    validate_child(final, code, f'rl:{code["compute_ledger"]["stages"][-1]["model_tag"]}:{code_step}', 'math', 2_500_000)
    report = official_result(REFERENCE_FINAL, 'rl')
    validate_report(report, final['compute_ledger']['train_flops'])
    if (final['compute_ledger']['stages'][-1]['uid'] != REFERENCE_FINAL_UID or
            not math.isclose(100*report['summary']['final_score'], 41.1561, abs_tol=.000051) or
            not math.isclose(100*report['budget']['fraction_of_budget'], 70.0768, abs_tol=.000051)):
        raise ValueError('Exp86 audited reference identity or original outcome changed')
    metas = []
    for i, stage in enumerate(final['compute_ledger']['stages']):
        source = 'base' if i == 0 else 'sft' if i == 1 else 'rl'
        _, meta = checkpoint(root, source, stage['model_tag'], stage['step'])
        if meta['compute_ledger']['stages'] != final['compute_ledger']['stages'][:i+1]:
            raise ValueError('Reference inherited stage records changed')
        metas.append(meta)
    if len(metas) != 5 or final['compute_ledger']['stages'][0]['model_tag'] != REFERENCE_BASE:
        raise ValueError('Wrong complete Exp86 reference lineage')
    resolved = dict(metas[1]['user_config'])
    for key in ('embedding_lr', 'unembedding_lr', 'matrix_lr'):
        if resolved.get(key) is None:
            resolved[key] = metas[0]['user_config'][key]
    resolved['max_seq_len'] = metas[1]['max_seq_len']
    differences = {k: {'observed': resolved.get(k), 'expected': v}
                   for k,v in SFT_ARGS.items() if resolved.get(k) != v}
    if differences:
        raise ValueError(f'Resolved Exp83Control SFT configuration differs from matched recipe: {differences}')
    return plan, metas, report


def data_checks(root, stages):
    evidence = inspect_manifests(root, stages, verify_content=True)
    signature = suite_signature(['data/val'])
    hashes = {}
    for key, value in evidence.items():
        kind, name = key.split('/')
        path = manifest_path(root, kind, name)
        manifest = read(path)
        if manifest['spec'].get('registry') != name:
            raise ValueError(f'Unexpected catalog source: {key}')
        decontam = manifest.get('decontamination', {})
        if (decontam.get('suites') != signature or decontam.get('ngram') != NGRAM or
                decontam.get('ngram_short') != NGRAM_SHORT):
            raise ValueError(f'Decontamination definition differs: {key}')
        if kind == 'rl' and (manifest['spec'] != rl.PROBLEM_SOURCES[name] or
                decontam.get('exclude') != exclude_signature(rl.excluded_problems(name))):
            raise ValueError(f'Fixed RL definition/exclusions differ: {name}')
        if kind in ('sft', 'rl'):
            hashes[str(path.parent/'train.jsonl')] = prepared_jsonl_hash(root, kind, name)
        hashes[str(path)] = sha256_file(path)
    return evidence, hashes


def optimizer_layout(state):
    """Compare structure/hyperparameters, never momentum values between seeds."""
    if not state.get('state') or not state.get('param_groups'):
        raise ValueError('Empty saved optimizer state')
    groups = [{k: v for k, v in group.items() if k not in ('lr', 'initial_lr')}
              for group in state['param_groups']]
    layout = {str(key): {name: (list(value.shape) if hasattr(value, 'shape') else type(value).__name__)
                         for name, value in values.items()} for key, values in state['state'].items()}
    return {'groups': groups, 'state_shapes': layout}


def optimizer_preflight(root, experiment, base_tag=None, step=None):
    """Strict CPU weight load and optimizer restoration, without forward/update."""
    import torch
    from nanochat.checkpoint_manager import build_model as load_saved_model
    folder = Path(root)/'base_checkpoints'/(base_tag or EXPERIMENTS[experiment]['base'])
    step = base_step(experiment) if step is None else step
    saved = torch.load(folder/f'optim_{step:06d}_rank0.pt', map_location='cpu', weights_only=True)
    reference = torch.load(Path(root)/'base_checkpoints'/REFERENCE_BASE/'optim_005040_rank0.pt',
                           map_location='cpu', weights_only=True, mmap=True)
    layout = optimizer_layout(saved)
    reference_layout = optimizer_layout(reference)
    if experiment == '92':
        from scripts.exp92_pretraining import check_terminal_layout
        check_terminal_layout(layout, step)
        check_terminal_layout(reference_layout, 5040)
    if layout != reference_layout:
        raise ValueError('Saved base optimizer structure/hyperparameters differ from reference')
    del reference
    model, tokenizer, _ = load_saved_model(str(folder), step, torch.device('cpu'), phase='train')
    optimizer = model.setup_optimizer(embedding_lr=SFT_ARGS['embedding_lr'],
        unembedding_lr=SFT_ARGS['unembedding_lr'], matrix_lr=SFT_ARGS['matrix_lr'], weight_decay=0.)
    initial = [float(group['lr'])*SFT_ARGS['init_lr_frac'] for group in optimizer.param_groups]
    optimizer.load_state_dict(saved)
    # load_state_dict alone does not reject bad moment tensor shapes.
    for group in optimizer.param_groups:
        parameters = group['params']
        if group['kind'] == 'adamw':
            for p in parameters:
                state = optimizer.state[p]
                if not state or any(tuple(state[k].shape) != tuple(p.shape) for k in ('exp_avg','exp_avg_sq')):
                    raise ValueError('Missing or incompatible AdamW moments')
        elif group['kind'] == 'muon':
            shape = tuple(parameters[0].shape)
            factored = (shape[-2],1) if shape[-2] >= shape[-1] else (1,shape[-1])
            state = optimizer.state[parameters[0]]
            if (tuple(state['momentum_buffer'].shape) != (len(parameters),*shape) or
                    tuple(state['second_momentum_buffer'].shape) != (len(parameters),*factored)):
                raise ValueError('Incompatible Muon moments or non-single-GPU shard')
        else:
            raise ValueError('Unsupported optimizer kind')
    result = {'strict_cpu_model_load': True, 'saved_optimizer_loaded': True,
              'tokenizer_vocab_size': tokenizer.get_vocab_size(), 'initial_lrs': initial,
              'optimizer_kinds': [g['kind'] for g in optimizer.param_groups],
              'layout_sha256': hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()}
    if experiment == '92':
        result['inherited_muon_terminal_values'] = [{k:g[k] for k in ('momentum','weight_decay')}
                                                   for g in saved['param_groups'] if g['kind']=='muon']
    del optimizer, model, tokenizer, saved
    gc.collect()
    return result


def flops_preflight():
    checked = subprocess.run([sys.executable, '-m', 'scripts.check_flops', '--depth=12',
        '--aspect-ratio=64', '--head-dim=128', '--max-seq-len=1024', '--window-pattern=L'],
        text=True, capture_output=True, check=True)
    if 'OK: estimates match the measured FLOPs' not in checked.stdout:
        raise ValueError('Missing successful official FLOP-check evidence')
    return checked.stdout


def replay_reference(root, plan, reference_sft):
    tasks, _ = load_training_sources(root)
    try:
        expected = replay_prefix(plan['candidates']['Exp83Control'], tasks, get_tokenizer())
    finally:
        for task in tasks.values():
            if task._file is not None:
                task._file.close()
    if expected['supervised_targets'] != plan['candidates']['Exp83Control']['supervised_target_tokens']:
        raise ValueError('SFT replay differs from saved inventory supervision')
    captured = reference_sft.get('sft_prefix_audit')
    if captured is not None:
        compare_prefix(expected, captured)
    return expected, captured


def preflight(root, experiment):
    root = Path(root).resolve()
    unused(root, experiment, initial=True, allow_pretraining=experiment == '92')
    spec = EXPERIMENTS[experiment]
    step = base_step(experiment)
    folder = root/'base_checkpoints'/spec['base']
    files = {name: folder/f'{prefix}_{step:06d}{suffix}' for name, prefix, suffix in
             (('model','model','.pt'), ('metadata','meta','.json'), ('optimizer','optim','_rank0.pt'))}
    for path in files.values():
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f'Required existing base checkpoint/optimizer missing: {path}; do not retrain or substitute')
    if len(list(folder.glob(f'optim_{step:06d}_rank*.pt'))) != 1:
        raise ValueError('Matched SFT requires the original single-GPU optimizer shard')
    protected = provenance()
    flops_check = flops_preflight()
    plan, reference, reference_report = reference_chain(root)
    if experiment == '92':
        from scripts.exp92_pretraining import verify_base
        verify_base(root, require_metrics=True)  # binds the base to its from-scratch evidence
    _, original = checkpoint(root, 'base', spec['base'], step)
    base_compatibility(experiment, original, reference[0])
    historical = read(f'results/{spec["base"]}.json')
    validate_report(historical)
    if not math.isclose(historical['budget']['pretrain_flops'], original['compute_ledger']['train_flops'], rel_tol=1e-12):
        raise ValueError('Historical result and base checkpoint pretraining FLOPs differ')
    data_stages = [original['compute_ledger']['stages'][0]] + reference[-1]['compute_ledger']['stages'][1:]
    manifests, frozen = data_checks(root, data_stages)
    tokenizer_path = root/'tokenizer/tokenizer.pkl'
    if sha256_file(tokenizer_path) != plan['tokenizer_sha256']:
        raise ValueError('Fixed tokenizer differs from Exp83Control')
    expected, captured = replay_reference(root, plan, reference[1])
    optimizer = optimizer_preflight(root, experiment)
    observed = [s['flops'] for s in reference[-1]['compute_ledger']['stages'][1:]]
    costs = budget(original['compute_ledger']['train_flops'], observed)
    files.update(tokenizer=tokenizer_path, token_bytes=root/'tokenizer/token_bytes.pt', plan=Path(PLAN),
                 census=Path('results/exp34_sft_token_census.json'),
                 reference_prefix=Path('results/d12_exp82_seed123_sft50.prefix_audit.json'))
    for name, path in files.items():
        frozen[str(path)] = sha256_file(path)
    for name in ('scripts/exp90_91_mixture_transfer.py', 'scripts/chat_sft.py',
                 'scripts/exp89_replication.py', 'nanochat/sft_prefix_audit.py',
                 'nanochat/sft_token_sampler.py', 'nanochat/gpt.py', 'nanochat/checkpoint_manager.py',
                 'nanochat/common.py', 'nanochat/loss_eval.py', 'scripts/sft_token_census.py',
                 'scripts/exp83_refinement.py', 'scripts/exp82_replication.py',
                 'scripts/exp86_87_math_refinement.py', 'scripts/research_assurance.py',
                 'scripts/plan_budget.py', 'runs/exp90_91_mixture_transfer_common.sh',
                 f'runs/exp{experiment}_{spec["slug"]}_exp86_recipe.sh'):
        frozen[name] = sha256_file(name)
    frozen[spec['mixture_file']] = sha256_file(spec['mixture_file'])
    context = {}
    for tag in (() if experiment in ('92','95') else
                ('d12_exp89_exp48_control_sft50', 'd12_exp89_exp48_math_rl_30m', 'd12_exp89_exp48_code_rl_7p5m')):
        path = Path(f'results/{tag}.json')
        if path.exists():
            value = official_result(tag, 'sft' if 'sft50' in tag else 'rl', 50 if 'sft50' in tag else None)
            validate_report(value)
            context[tag] = value
    audit = {'experiment': experiment, 'parent': f'base:{spec["base"]}:{step}',
            'parent_metadata': original, 'parent_ledger': original['compute_ledger'],
            'frozen_sha256': frozen, 'provenance': protected, 'flops_check': flops_check, 'manifests': manifests,
            'reference_token_balanced': reference[1]['token_balanced'],
            'reference_report': reference_report, 'reference_final_ledger': reference[-1]['compute_ledger'],
            'reference_consumed_prefix_captured': captured is not None, 'expected_prefix': expected,
            'optimizer_preflight': optimizer, 'costs': costs, 'observed_reference_costs': observed,
            'historical_comparison': historical, 'exp89_original_results_available': context,
            'seed_recorded': original['user_config'].get('init_seed'),
            'packed_pretraining_exposure': original.get('dataloader_state_dict',{}).get('packed_tokens'),
            'reference_seed_recorded': reference[0]['user_config'].get('init_seed'),
            'reference_packed_pretraining_exposure': reference[0].get('dataloader_state_dict',{}).get('packed_tokens'),
            'limitations': ['Mixture, initialization seed and optimizer history may differ; not an isolated mixture ablation.',
                'Historical packed pretraining proportions need not equal nominal weights.',
                'If reference consumed SFT hashes are absent, equality is against the reconstructed validated inventory, not a recovered historical tensor capture.',
                'Fixed current tokenizer identity is verified; an absent historical per-base tokenizer hash cannot be reconstructed.',
                'Exp89 is contextual: its code horizon is 7.5M with no matching final-math stage. Missing original results are not fabricated.']}
    if experiment == '92':
        initial = read('results/exp92.pretraining.startup.json')
        if expected != initial['expected_sft_prefix']:
            raise ValueError('SFT replay changed between scratch preflight and post-training')
        audit['reference_stage_reports'] = initial['reference_stage_reports']
        audit['limitations'] = ['Same recorded seed/configuration; longer pretraining changes its LR/momentum/weight-decay trajectory and dataset exposure.',
                               'SFT equality uses the validated reconstructed Control inventory where historical consumed tensor hashes are absent.']
    if experiment == '95':
        from scripts.exp92_pretraining import stage_reports
        audit['reference_stage_reports'] = stage_reports(reference)
        audit['verified_reference_warmdown_ratio'] = reference[1]['user_config']['warmdown_ratio']
        audit['sft_args'] = sft_args(experiment)
        audit['limitations'] = ['Only SFT warmdown ratio changes from verified .50 to .75; later RL trajectories/costs can differ.',
                               'SFT data equality uses the reconstructed validated Control inventory where historical consumed hashes are absent.']
    return audit


def frozen_check(audit):
    for path, digest in audit['frozen_sha256'].items():
        if sha256_file(path) != digest:
            raise ValueError(f'Input or implementation changed since preflight: {path}')
    for path, hashes in audit['provenance']['protected_files'].items():
        if sha256_file(path) != hashes['runtime_sha256']:
            raise ValueError(f'Protected course file changed: {path}')
    if sys.flags.optimize:
        raise ValueError('Assertions must be enabled')


def compare_sft(audit, actual, warmdown_ratio=.5):
    compare_prefix(audit['expected_prefix'], actual)
    expected_optimizer = audit['optimizer_preflight']
    if (actual['schedule_iterations'] != 50 or actual['stop_iterations'] != 50 or
            actual['grad_accum_steps'] != 16 or actual['initial_lrs'] != expected_optimizer['initial_lrs'] or
            actual['optimizer_kinds'] != expected_optimizer['optimizer_kinds']):
        raise ValueError('SFT optimizer or schedule differs from reference recipe')
    for k, step in enumerate(actual['steps'], 1):
        progress = min((k*16+1)/800, 1.)  # same one-microbatch prefetch as Control
        multiplier = 1. if progress <= 1-warmdown_ratio else (1-progress)/warmdown_ratio
        if (step['step'] != k or not math.isclose(step['applied_lr_multiplier'], multiplier, abs_tol=1e-12) or
                not math.isclose(step['muon_momentum'], .85+.1*min((k-1)/300,1), abs_tol=1e-12) or
                len(step['applied_group_lrs']) != len(actual['initial_lrs']) or
                any(not math.isclose(lr, initial*multiplier, abs_tol=1e-12) for lr, initial in
                    zip(step['applied_group_lrs'], actual['initial_lrs']))):
            raise ValueError(f'SFT applied LR/momentum schedule changed at update {k}')


def verify_stage(root, experiment, index):
    audit = read(audit_path(experiment))
    frozen_check(audit)
    if index:
        parent_step, parent, parent_report = verify_stage(root, experiment, index-1)
        parent_tag, parent_source = tags(experiment)[index-1], 'sft' if index == 1 else 'rl'
    else:
        parent_tag, parent_source, parent_step = EXPERIMENTS[experiment]['base'], 'base', base_step(experiment)
        _, parent = checkpoint(Path(root), parent_source, parent_tag, parent_step)
        if parent != audit['parent_metadata']:
            raise ValueError('Base metadata changed since startup')
        parent_report = None
    tag = tags(experiment)[index]
    step, meta = checkpoint(Path(root), 'sft' if index == 0 else 'rl', tag, 50 if index == 0 else None)
    parent_id = f'{parent_source}:{parent_tag}:{parent_step}'
    ledger = meta['compute_ledger']
    if index == 0:
        last = ledger['stages'][-1]
        if (meta['model_config'] != parent['model_config'] or ledger['stages'][:-1] != parent['compute_ledger']['stages'] or
                last.get('parent') != parent_id or last.get('stage') != 'sft' or not last.get('uid') or
                last['uid'] in {s['uid'] for s in ledger['stages'][:-1]} or
                not math.isclose(last['flops'], audit['costs']['planned_stage_flops'][0], rel_tol=1e-12) or
                not math.isclose(ledger['train_flops'], parent['compute_ledger']['train_flops']+last['flops'], rel_tol=1e-12)):
            raise ValueError('SFT inherited ancestry, UID or FLOPs changed')
        user = meta['user_config']
        expected = sft_args(experiment) | {'source':'base', 'model_tag':parent_tag, 'model_step':parent_step,
            'output_tag':tag, 'load_optimizer':1, 'require_optimizer_state':1,
            'replicate_exp83_control':experiment != '95', 'token_balanced_plan':PLAN,
            'prefix_audit_output':str(prefix_path(experiment))}
        if any(user.get(k) != v for k,v in expected.items()) or meta['token_balanced'] != audit['reference_token_balanced']:
            raise ValueError('SFT configuration, saved optimizer requirement or inventory changed')
        if (last['data'] != audit['reference_final_ledger']['stages'][1]['data'] or
                last.get('tokens') != 50*512*1024 or
                last.get('token_balanced') != audit['reference_token_balanced']):
            raise ValueError('SFT ledger data, slots or packed inventory differs')
        actual = read(prefix_path(experiment))
        compare_sft(audit, actual, sft_args(experiment)['warmdown_ratio'])
        if meta['sft_prefix_audit'] != {k:v for k,v in actual.items() if k in meta['sft_prefix_audit']}:
            raise ValueError('Saved metadata and consumed SFT audit differ')
        optimizer = Path(root)/'chatsft_checkpoints'/tag/'optim_000050_rank0.pt'
        if not optimizer.is_file() or not optimizer.stat().st_size:
            raise ValueError('Missing preserved SFT optimizer checkpoint')
        if not math.isfinite(meta['val_bpb']):
            raise ValueError('Missing or invalid SFT validation BPB')
    else:
        domain, target = TARGETS[index]
        last = validate_child(meta, parent, parent_id, domain, target)
        expected_data = audit['reference_final_ledger']['stages'][index+1]['data']
        if last['data'] != expected_data:
            raise ValueError('Fixed RL training fingerprints changed')
    uids = [s.get('uid') for s in ledger['stages']]
    if ([s['model_tag'] for s in ledger['stages']] !=
            [EXPERIMENTS[experiment]['base'], *tags(experiment)[:index+1]] or
            any(not isinstance(uid,str) or not uid for uid in uids) or len(set(uids)) != len(uids)):
        raise ValueError('Unexpected full lineage identities or stage UIDs')
    if not 0 < ledger['train_flops'] < LIMIT or not math.isclose(ledger['train_flops'], sum(s['flops'] for s in ledger['stages']), rel_tol=1e-12):
        raise ValueError('Stage budget or ledger sum incorrect')
    report = official_result(tag, 'sft' if index == 0 else 'rl', step if index == 0 else None)
    validate_report(report, ledger['train_flops'])
    if index < 3:
        budget(ledger['train_flops'], audit['observed_reference_costs'], index+1)
    return step, meta, report


def start_stage(root, experiment, index):
    audit = read(audit_path(experiment))
    frozen_check(audit)
    unused(root, experiment, first=index)
    if index:
        parent_step, parent, parent_report = verify_stage(root, experiment, index-1)
        parent_tag, source = tags(experiment)[index-1], 'sft' if index == 1 else 'rl'
        for i in range(index):
            metrics_path = stage_paths(root, experiment, i)[-1]
            if read(metrics_path)['checkpoint_uid'] != parent['compute_ledger']['stages'][i+1]['uid']:
                raise ValueError('Missing or inconsistent predecessor metrics')
    else:
        parent_step, parent_tag, source = base_step(experiment), EXPERIMENTS[experiment]['base'], 'base'
        _, parent = checkpoint(Path(root), source, parent_tag, parent_step)
        if parent != audit['parent_metadata']:
            raise ValueError('Base metadata changed since startup')
        parent_report = None
    folder = Path(root)/('base_checkpoints' if source == 'base' else 'chatsft_checkpoints' if source == 'sft' else 'chatrl_checkpoints')/parent_tag
    record = {'parent':f'{source}:{parent_tag}:{parent_step}', 'parent_metadata':parent,
              'parent_report':parent_report, 'started_unix':time.time(),
              'parent_sha256':{str(folder/f'{prefix}_{parent_step:06d}{suffix}'):sha256_file(folder/f'{prefix}_{parent_step:06d}{suffix}')
                  for prefix,suffix in (('model','.pt'),('meta','.json'))},
              'costs':budget(parent['compute_ledger']['train_flops'], audit['observed_reference_costs'], index)}
    with stage_paths(root, experiment, index)[-2].open('x') as stream:
        json.dump(record, stream, indent=2)
    return parent_step


def finish_stage(root, experiment, index):
    path = stage_paths(root, experiment, index)[-1]
    if path.exists():
        raise FileExistsError(path)
    started = read(stage_paths(root, experiment, index)[-2])
    for source, digest in started['parent_sha256'].items():
        if sha256_file(source) != digest:
            raise ValueError('Parent checkpoint bytes changed during training')
    step, meta, report = verify_stage(root, experiment, index)
    if meta['compute_ledger']['stages'][:-1] != started['parent_metadata']['compute_ledger']['stages']:
        raise ValueError('Completed stage inherited a different parent')
    last = meta['compute_ledger']['stages'][-1]
    log = stage_paths(root, experiment, index)[2].read_text()
    rewards, training_seconds = [], None
    if index:
        domain = TARGETS[index][0]
        entries = re.findall(r'Step (\d+) \| (math|code) \| mean reward ([\d.]+).*?tokens \| (\d+)s',log)
        if [int(v[0]) for v in entries] != list(range(1,step+1)) or any(v[1] != domain for v in entries):
            raise ValueError('Incomplete or wrong-domain reward/update log')
        rewards = [{'step':int(a),'domain':b,'reward_rounded':float(c),'elapsed_seconds_rounded':int(d)} for a,b,c,d in entries]
        if any(not 0 <= value['reward_rounded'] <= 1 for value in rewards):
            raise ValueError('Invalid logged training reward')
        training_seconds = rewards[-1]['elapsed_seconds_rounded']
    else:
        match = re.search(r'Total training time: ([\d.]+)m',log)
        if match is None:
            raise ValueError('Missing SFT training runtime')
        training_seconds = 60*float(match[1])
    parent_report = started['parent_report']
    metrics = {'checkpoint':f'{"sft" if index == 0 else "rl"}:{tags(experiment)[index]}:{step}',
        'checkpoint_uid':last['uid'],'parent':started['parent'],'optimizer_updates':step,
        'realized_tokens':{k:last[k] for k in ('tokens','math_tokens','code_tokens') if k in last},
        'new_stage_flops':last['flops'],'rollout_flops':last.get('rollout_flops'),
        'cumulative_flops':meta['compute_ledger']['train_flops'],'budget_fraction':report['budget']['fraction_of_budget'],
        'validation_bpb':meta.get('val_bpb'),
        'minimum_validation_bpb': (float(re.search(r'Minimum validation bpb: ([\d.]+)',log)[1])
            if index == 0 and re.search(r'Minimum validation bpb: ([\d.]+)',log) else None),
        'training_reward_updates':rewards, 'training_reward_precision':'Fixed logger step means rounded to three decimals',
        'training_seconds_rounded':training_seconds,
        'wall_seconds_including_evaluation':time.time()-started['started_unix'],
        'score':report['summary']['final_score'],'parent_score':parent_report['summary']['final_score'] if parent_report else None,
        'score_change_points':100*(report['summary']['final_score']-parent_report['summary']['final_score']) if parent_report else None,
        'subsets':{name:{'accuracy':value['accuracy'], 'parent_accuracy':parent_report['summary']['subsets'][name]['accuracy'] if parent_report else None,
                        'change_points':100*(value['accuracy']-parent_report['summary']['subsets'][name]['accuracy']) if parent_report else None}
                   for name,value in report['summary']['subsets'].items()}}
    if experiment in ('92','95'):
        metrics['comparison_to_exp86'] = report_comparison(report, read(audit_path(experiment))['reference_stage_reports'][index+1])
    if experiment == '92':
        metrics['pipeline_wall_seconds_including_startup'] = time.time()-read('results/exp92.pretraining.startup.json')['started_unix']
    with path.open('x') as stream:
        json.dump(metrics,stream,indent=2)
    print(json.dumps({k:v for k,v in metrics.items() if k != 'training_reward_updates'},indent=2),file=sys.stderr)
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('budget','preflight','start','start-stage','finish-stage'))
    parser.add_argument('--experiment',choices=tuple(EXPERIMENTS),required=True)
    parser.add_argument('--base-dir',type=Path)
    parser.add_argument('--kind',choices=KINDS)
    args = parser.parse_args()
    if args.mode == 'budget':
        print(json.dumps(budget(base_steps=base_step(args.experiment)),indent=2));return
    if args.base_dir is None:
        parser.error('--base-dir required')
    if sys.flags.optimize:
        raise ValueError('Do not disable mandatory checks with python -O')
    os.environ['NANOCHAT_BASE_DIR'] = str(args.base_dir.resolve())
    if args.mode in ('preflight','start'):
        with redirect_stdout(sys.stderr):
            audit = preflight(args.base_dir,args.experiment)
        if args.mode == 'start':
            with audit_path(args.experiment).open('x') as stream:
                json.dump(audit,stream,indent=2)
        print(json.dumps({'experiment':args.experiment,'parent':audit['parent'],
            'costs':audit['costs'],'reference_consumed_prefix_captured':audit['reference_consumed_prefix_captured'],
            'limitations':audit['limitations']},indent=2))
    else:
        if args.kind is None:
            parser.error('--kind required for stage operations')
        with redirect_stdout(sys.stderr):
            step = (start_stage if args.mode == 'start-stage' else finish_stage)(args.base_dir,args.experiment,KINDS.index(args.kind))
        print(step)  # integer-only checkpoint selector


if __name__ == '__main__':
    main()
