"""Exp92 CPU correctness and real-runner orchestration fixtures; never train."""
import copy
import ast
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts import exp92_pretraining as exp92
from scripts import exp90_91_mixture_transfer as post
from scripts.evaluate import OFFICIAL_CONFIG
from tests.test_exp86_87_math_refinement import report

ROOT=Path(__file__).resolve().parents[1]


def reference_user():
    return {'run':'dummy','device_type':'','fp8':False,'fp8_recipe':'tensorwise',
        'mixture':'configs/mixtures/exp20_code_heavy.json','mixture_schedule':None,
        'mixture_max_deviation':.02,'log_packed_source_tokens':True,
        'depth':12,'aspect_ratio':64,'head_dim':128,'max_seq_len':1024,'window_pattern':'L',
        'init_from':None,'init_seed':123,'num_iterations':5040,'device_batch_size':32,'batch_size':512,
        'embedding_lr':.3,'unembedding_lr':.008,'weight_decay':.28,'matrix_lr':.02,'scalar_lr':.5,
        'warmup_steps':40,'warmdown_ratio':.65,'final_lr_frac':.05,'resume_from_step':-1,
        'eval_every':250,'eval_tokens':10485760,'sample_every':2000,'save_every':-1,
        'model_tag':'d12_exp82_seed123_base'}


class Exp92Tests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)
        before=Path.cwd();os.chdir(self.root);self.addCleanup(os.chdir,before)
        Path('results').mkdir()

    def completed_fixture(self):
        cfg=exp92.training_config(reference_user())
        stage={'stage':'base_train','uid':'exp92-base','model_tag':exp92.BASE,'step':6000,
            'tokens':6000*512*1024,'mixture':{'finemath':.3,'codeparrot':.7},'init_from':None,
            'data':{'pretrain':{'finemath':'fm','codeparrot':'cp'}},'flops':exp92.budget()['new_pretraining_flops']}
        meta={'step':6000,'user_config':cfg,'model_config':asdict(post.build_model({}).config),
            'mixture':stage['mixture'],'parent_ledger':{'stages':[],'train_flops':0},
            'compute_ledger':{'stages':[stage],'train_flops':stage['flops']},'val_bpb':.6,
            'loop_state':{'min_val_bpb':.59,'total_training_time':20000.},
            'dataloader_state_dict':{'packed_tokens':{'finemath':1200000000,'codeparrot':1945728000}}}
        folder=self.root/'base_checkpoints'/exp92.BASE;folder.mkdir(parents=True)
        (folder/'meta_006000.json').write_text(json.dumps(meta))
        for name in ('model_006000.pt','optim_006000_rank0.pt'):(folder/name).write_text('fixture bytes, not model weights')
        mixture=Path(cfg['mixture']);mixture.parent.mkdir(parents=True);mixture.write_text(json.dumps({'sources':stage['mixture']}))
        official=report(.02,stage['flops'])
        official.update(model=f'base:{exp92.BASE}:6000',suite='data/val',config=OFFICIAL_CONFIG)
        official['summary']['num_problems']=638
        official['budget'].update(pretrain_flops=stage['flops'],sft_flops=0,rl_flops=0,within_budget=True)
        exp92.output('.json').write_text(json.dumps(official))
        reference=copy.deepcopy(meta);reference['user_config']=reference_user()
        audit={'expected_user_config':cfg,'training_command':exp92.training_command(cfg),
            'reference_base_metadata':reference,'reference_pretraining_fingerprints':stage['data'],
            'reference_stage_reports':[official]*5,'frozen_sha256':{},'provenance':{'protected_files':{}},
            'costs':exp92.budget(),'started_unix':0}
        exp92.AUDIT.write_text(json.dumps(audit))
        exp92.output('.training.log').write_text(''.join(f'step {i:05d}/06000 (0.00%) | loss: 1\n' for i in range(6000))+
            'Peak memory usage: 17000.25MiB\nTotal training time: 333.33m\n')
        return meta,audit,folder

    def test_exact_original_configuration_except_two_designated_fields(self):
        original=reference_user();fresh=exp92.training_config(original)
        self.assertEqual({k for k in original if original[k]!=fresh[k]},{'num_iterations','model_tag'})
        self.assertEqual(original,reference_user())
        command=exp92.training_command(fresh)
        for arg in ('--num-iterations=6000','--init-seed=123','--batch-size=512','--log-packed-source-tokens',
                    '--embedding-lr=0.3','--unembedding-lr=0.008','--warmdown-ratio=0.65','--resume-from-step=-1'):
            self.assertIn(arg,command)
        self.assertFalse(any(x.startswith('--init-from') or x.startswith('--mixture-schedule') for x in command))
        for mutate in (lambda d:d.update(init_from='old:5040'),lambda d:d.update(resume_from_step=5040),
                       lambda d:d.update(init_seed=42),lambda d:d.update(log_packed_source_tokens=False)):
            bad=copy.deepcopy(original);mutate(bad)
            with self.assertRaises(ValueError):exp92.training_config(bad)

    def test_official_budget_counts_all_fresh_pretraining_and_safety_margin(self):
        costs=exp92.budget()
        self.assertEqual(costs['new_pretraining_flops'],2434327350607872000)
        self.assertEqual(costs['new_pretraining_slots'],3145728000)
        self.assertAlmostEqual(costs['new_experiment_flops'],2.491177910546938e18,delta=512)
        self.assertGreater(costs['guarded_total'],costs['projected_total'])
        self.assertLess(costs['guarded_total'],3e18)
        with self.assertRaises(ValueError):exp92.budget([2e16,1e18,1e18,1e18])

    def test_terminal_optimizer_metadata_matches_original_schedules_and_rejects_other_changes(self):
        tree=ast.parse((ROOT/'scripts/base_train.py').read_text())
        functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('get_muon_momentum','get_weight_decay')]
        for steps in (5040,6000):
            env={'args':SimpleNamespace(warmdown_ratio=.65),'num_iterations':steps,'weight_decay_scaled':.28,'math':math}
            exec(compile(ast.Module(body=functions,type_ignores=[]),'<original schedules>','exec'),env)
            expected=exp92.terminal_muon(steps)
            self.assertEqual(expected['momentum'],env['get_muon_momentum'](steps-1))
            self.assertEqual(expected['weight_decay'],env['get_weight_decay'](steps-1))
            layout={'groups':[{'kind':'muon','ns_steps':5,**expected}]}
            exp92.check_terminal_layout(layout,steps)
            self.assertEqual(layout['groups'][0],{'kind':'muon','ns_steps':5})
            bad={'groups':[{'kind':'muon',**expected,'weight_decay':.28}]}
            with self.assertRaises(ValueError):exp92.check_terminal_layout(bad,steps)

    def test_original_sources_and_pretraining_implementations_unchanged(self):
        for name in ('scripts/base_train.py','nanochat/dataloader.py','nanochat/pretrain_seed.py',
                     'nanochat/sft_token_sampler.py','nanochat/rl.py','scripts/chat_rl.py','scripts/evaluate.py'):
            self.assertEqual((ROOT/name).read_bytes(),subprocess.check_output(['git','show','790a9f3:'+name],cwd=ROOT))

    def test_actual_packing_bpb_memory_runtime_and_stage_comparison(self):
        meta,audit,folder=self.completed_fixture()
        exp92.finish(self.root)
        metrics=post.read(exp92.output('.metrics.json'))
        self.assertEqual(metrics['optimizer_updates'],6000)
        self.assertEqual(metrics['training_seconds'],20000.)
        self.assertEqual(metrics['peak_allocated_gpu_memory_mib'],17000.25)
        self.assertEqual(metrics['validation_bpb'],.6)
        self.assertNotAlmostEqual(metrics['packed_source_proportions']['finemath'],.3)
        self.assertAlmostEqual(sum(metrics['packed_source_proportions'].values()),1)
        self.assertEqual(len(metrics['comparison_to_exp86']['subsets']),4)
        exp92.verify_base(self.root,require_metrics=True)
        with self.assertRaises(FileExistsError):exp92.finish(self.root)
        (folder/'model_006000.pt').write_text('changed weights')
        with self.assertRaisesRegex(ValueError,'base bytes changed'):exp92.verify_base(self.root,require_metrics=True)

    def test_wrong_seed_resume_data_or_packed_counts_stop_before_sft(self):
        meta,audit,folder=self.completed_fixture()
        for mutate in (lambda m:m['user_config'].update(init_seed=42),
                       lambda m:m['user_config'].update(resume_from_step=5040),
                       lambda m:m['parent_ledger'].update(stages=[{'uid':'old'}]),
                       lambda m:m['compute_ledger']['stages'][0]['data']['pretrain'].update(finemath='wrong'),
                       lambda m:m['dataloader_state_dict']['packed_tokens'].update(finemath=1)):
            bad=copy.deepcopy(meta);mutate(bad)
            (folder/'meta_006000.json').write_text(json.dumps(bad))
            with self.assertRaises(ValueError):exp92.verify_base(self.root)
        (folder/'meta_006000.json').write_text(json.dumps(meta))
        (folder/'optim_006000_rank0.pt').unlink()
        with self.assertRaises(FileNotFoundError):exp92.verify_base(self.root)

    def test_incomplete_runtime_or_update_evidence_is_rejected(self):
        self.completed_fixture()
        log=exp92.output('.training.log');complete=log.read_text()
        log.write_text(complete.replace('step 00003/06000','removed 00003/06000'))
        with self.assertRaisesRegex(ValueError,'update log'):exp92.finish(self.root)
        log.write_text(complete.replace('Peak memory usage:','Missing memory:'))
        with self.assertRaisesRegex(ValueError,'memory'):exp92.finish(self.root)

    def test_only_owned_pretraining_outputs_are_allowed_for_posttraining(self):
        for path in (exp92.AUDIT,exp92.output('.json'),exp92.output('.training.log'),exp92.output('.metrics.json')):
            path.write_text('fixture evidence')
        post.unused(self.root,'92',initial=True,allow_pretraining=True)
        with self.assertRaises(FileExistsError):exp92.unused(self.root)
        post.prefix_path('92').write_text('existing SFT')
        with self.assertRaises(FileExistsError):post.unused(self.root,'92',initial=True,allow_pretraining=True)

    def test_scratch_startup_failure_never_launches_training(self):
        with patch.object(exp92.post,'provenance',side_effect=ValueError('protected mismatch')), \
             patch.object(exp92,'train') as train:
            with self.assertRaises(ValueError):exp92.preflight(self.root)
            train.assert_not_called()

    def test_missing_reference_optimizer_is_caught_before_pretraining(self):
        reference={'user_config':reference_user(),'mixture':post.EXPERIMENTS['92']['mixture']}
        with patch.object(post,'provenance',return_value={}),patch.object(post,'flops_preflight'), \
             patch.object(post,'reference_chain',return_value=({},[reference]*5,{})), \
             patch.object(post,'optimizer_preflight',side_effect=FileNotFoundError('reference optimizer')) as checked, \
             patch.object(post,'data_checks') as data:
            with self.assertRaises(FileNotFoundError):exp92.preflight(self.root)
            checked.assert_called_once_with(self.root.resolve(),'92',base_tag=post.REFERENCE_BASE,step=5040)
            data.assert_not_called()

    def test_train_uses_original_entrypoint_and_rejects_resume_and_non_gpu(self):
        meta,audit,folder=self.completed_fixture()
        shutil.rmtree(folder);exp92.output('.json').unlink()
        with patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1), \
             patch.object(exp92.subprocess,'run') as child:
            exp92.train(self.root)
            self.assertEqual(child.call_args.args[0],audit['training_command'])
            self.assertTrue(child.call_args.kwargs['check'])
        with patch('torch.cuda.is_available',return_value=False):
            with self.assertRaisesRegex(ValueError,'CUDA'):exp92.train(self.root)
        folder.mkdir()
        with patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1):
            with self.assertRaises(FileExistsError):exp92.train(self.root)

    def test_reused_final_stage_reports_same_stage_exp86_comparison(self):
        from tests.test_exp90_91_mixture_transfer import MixtureTransferTests
        from contextlib import redirect_stderr
        import io
        helper=MixtureTransferTests();helper.root=self.root
        metas,audit=helper.chain('92')
        refs=[report(.41,2.1e18)|{'model':f'fixture-reference-stage-{i}'} for i in range(5)]
        audit['reference_stage_reports']=refs
        post.audit_path('92').write_text(json.dumps(audit))
        exp92.AUDIT.write_text(json.dumps({'started_unix':0}))
        parent=metas[post.tags('92')[2]][1]
        paths=post.stage_paths(self.root,'92',3)
        paths[-2].write_text(json.dumps({'parent_metadata':parent,'parent_sha256':{},
            'parent':'rl:'+post.tags('92')[2]+':53','parent_report':report(.39,parent['compute_ledger']['train_flops']),
            'started_unix':0}))
        paths[2].write_text(''.join(f'Step {i} | math | mean reward 0.250 | tokens | {i}s\n' for i in range(1,69)))
        a,b,c=helper.chain_patches(metas)
        with a,b,c,redirect_stderr(io.StringIO()):
            self.assertEqual(post.finish_stage(self.root,'92',3),68)
        metrics=post.read(paths[-1])
        self.assertEqual(metrics['comparison_to_exp86']['reference_model'],'fixture-reference-stage-4')
        self.assertAlmostEqual(metrics['comparison_to_exp86']['score_change_points'],-1.)
        self.assertEqual(len(metrics['comparison_to_exp86']['subsets']),4)
        self.assertGreater(metrics['pipeline_wall_seconds_including_startup'],0)


class Exp92RunnerTests(unittest.TestCase):
    def run_fixture(self,failure='',preflight=False):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);repo=root/'repo';(repo/'runs').mkdir(parents=True);(repo/'scripts').mkdir()
            (repo/'.venv/bin').mkdir(parents=True);(repo/'.venv/bin/activate').write_text('true\n')
            (repo/'scripts/exp90_91_mixture_transfer.py').write_text('# fixture')
            common=repo/'runs/exp90_91_mixture_transfer_common.sh';shutil.copyfile(ROOT/'runs'/common.name,common)
            spool=root/'slurm_script';shutil.copyfile(ROOT/'runs/exp92_seed123_6000_exp86_recipe.sh',spool)
            bins=root/'bin';bins.mkdir();log=root/'commands'
            fake=bins/'python'
            fake.write_text('#!'+os.sys.executable+'\n'+r'''
import sys,os,json
args=sys.argv[1:]
with open(os.environ['FIXTURE_LOG'],'a') as f:f.write(json.dumps(args)+'\n')
module=args[args.index('-m')+1]
if module=='scripts.exp92_pretraining':
    mode=next(v for v in args if v in ('preflight','start','train','finish'))
    if os.environ['FIXTURE_FAILURE']=='base:'+mode:raise SystemExit(41)
elif module=='scripts.exp90_91_mixture_transfer':
    mode=next(v for v in args if v in ('start','start-stage','finish-stage','preflight'))
    kind=args[args.index('--kind')+1] if '--kind' in args else ''
    if os.environ['FIXTURE_FAILURE']=='post:'+mode+':'+kind:raise SystemExit(42)
    if mode in ('start-stage','finish-stage'):print({'sft':6000 if mode=='start-stage' else 50,'math':50 if mode=='start-stage' else 731,'code':731 if mode=='start-stage' else 53,'final_math':53 if mode=='start-stage' else 68}[kind])
''')
            fake.chmod(0o755)
            env=dict(os.environ,PATH=str(bins)+os.pathsep+os.environ['PATH'],SLURM_SUBMIT_DIR=str(repo),
                FIXTURE_LOG=str(log),FIXTURE_FAILURE=failure,EXP92_PREFLIGHT_ONLY='1' if preflight else '0',
                EXP90_91_PREFLIGHT_ONLY='1')  # stale legacy debug flag must not truncate Exp92
            result=subprocess.run(['bash',str(spool)],env=env,text=True,capture_output=True)
            return result,[json.loads(line) for line in log.read_text().splitlines()]

    def test_single_normal_job_checks_then_trains_and_evaluates_all_five_stages(self):
        result,commands=self.run_fixture();self.assertEqual(result.returncode,0,result.stderr)
        modules=[c[c.index('-m')+1] for c in commands]
        self.assertEqual(modules[:4],['scripts.exp92_pretraining','scripts.exp92_pretraining','scripts.evaluate','scripts.exp92_pretraining'])
        self.assertIn('start',commands[0]);self.assertIn('train',commands[1]);self.assertIn('finish',commands[3])
        self.assertEqual(modules.count('scripts.evaluate'),5)
        self.assertEqual(modules.count('scripts.chat_sft'),1);self.assertEqual(modules.count('scripts.chat_rl'),3)
        sft=commands[modules.index('scripts.chat_sft')];self.assertIn('--model-step=6000',sft)
        self.assertIn('--replicate-exp83-control',sft)
        rl=[c for c,m in zip(commands,modules) if m=='scripts.chat_rl']
        self.assertTrue(all('--code-tokens=0' in c for c in (rl[0],rl[2])))
        self.assertIn('--code-tokens=2500000',rl[1])

    def test_inline_failures_stop_later_stages_and_debug_mode_is_optional(self):
        for failure in ('base:start','base:train','base:finish','post:start:','post:finish-stage:sft'):
            result,commands=self.run_fixture(failure=failure);self.assertNotEqual(result.returncode,0)
            self.assertFalse(any('scripts.chat_rl' in c for c in commands))
            if failure.startswith('base:'):
                self.assertFalse(any('scripts.chat_sft' in c for c in commands))
        result,commands=self.run_fixture(preflight=True)
        self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(len(commands),1)
        self.assertIn('preflight',commands[0])

    def test_no_nested_jobs_and_one_l40s_gpu(self):
        text=(ROOT/'runs/exp92_seed123_6000_exp86_recipe.sh').read_text()
        for directive in ('--gres=gpu:1','--partition=l40s','--time=09:00:00'):
            self.assertIn('#SBATCH '+directive,text)
        self.assertNotIn('sbatch ',text)


if __name__=='__main__':unittest.main()
