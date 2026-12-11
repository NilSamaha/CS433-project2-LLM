"""CPU regression fixtures for the two designated mixture-transfer recipes."""
import argparse
import ast
import copy
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import io
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch

from nanochat.sft_prefix_audit import PrefixAudit
from nanochat.sft_token_sampler import render_plan_batch, plan_batch_examples
from scripts import exp90_91_mixture_transfer as transfer
from tests.test_exp86_87_math_refinement import report
from tests.test_sft_token_census import FixtureTokenizer

ROOT = Path(__file__).resolve().parents[1]
REPLAY_REVISION = 'd5b47df16688cc1fc10963fb131c2bbe7851b697'


class MixtureTransferTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        before = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir,before)
        Path('results').mkdir()

    def base(self, experiment):
        spec = transfer.EXPERIMENTS[experiment]
        steps = transfer.base_step(experiment)
        user = {'depth':12,'aspect_ratio':64,'head_dim':128,'max_seq_len':1024,'window_pattern':'L',
            'num_iterations':steps,'batch_size':512,'device_batch_size':32,'model_tag':spec['base'],
            'mixture':spec['mixture_file'],'embedding_lr':.3,'unembedding_lr':.008,'matrix_lr':.02,
            'scalar_lr':.5,'weight_decay':.28,'warmup_steps':40,'warmdown_ratio':.65,'final_lr_frac':.05}
        stage = {'stage':'base_train','uid':'base-'+experiment,'model_tag':spec['base'],'step':steps,
            'tokens':steps*512*1024,'mixture':spec['mixture'],
            'data':{'pretrain':{s:s+'-fp' for s in spec['mixture']}},'flops':transfer.budget(base_steps=steps)['inherited_parent']}
        path = Path(spec['mixture_file']);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps({'sources':spec['mixture']}))
        return {'step':steps,'model_config':asdict(transfer.build_model({}).config),
            'user_config':user,'mixture':spec['mixture'],'compute_ledger':{'stages':[stage],'train_flops':stage['flops']}}

    def prefix(self, warmdown_ratio=.5):
        tokenizer=FixtureTokenizer()
        conversation={'messages':[{'role':'user','content':'p'},{'role':'assistant','content':'a'}]}
        tasks={s:[conversation] for s in ('gsm8k','mbpp','tinygsm','smoltalk')}
        plan={'steps':50,'batch_size':16,'device_batch_size':1,'max_seq_len':9,
              'rows':[[(i%4,0)] for i in range(800)]}
        expected=transfer.replay_prefix(plan,tasks,tokenizer)
        audit=PrefixAudit(50,50,16)
        audit.initial_lrs=[.01,.02];audit.optimizer_kinds=['adamw','muon']
        for micro in range(800):
            x,y=render_plan_batch(plan,tasks,tokenizer,micro)
            audit.enqueue(plan_batch_examples(plan,tasks,tokenizer,micro));audit.consume(x,y)
            if (micro+1)%16==0:
                step=(micro+1)//16
                # Explicit reference schedule checkpoints include the prefetch offset.
                progress=min((step*16+1)/800,1.)
                multiplier=1 if progress<=1-warmdown_ratio else (1-progress)/warmdown_ratio
                momentum=.85+(step-1)/300*.1
                audit.record_applied_lr(step,multiplier,momentum,
                    [{'lr':v*multiplier} for v in audit.initial_lrs],max(0,2*(1-step/50)) if step>=25 else 1)
                audit.finish_step(step)
        actual=audit.summary()
        return expected,actual

    def chain(self,experiment):
        base=self.base(experiment)
        expected,actual=self.prefix(transfer.sft_args(experiment)['warmdown_ratio'])
        audit={'parent_metadata':base,'parent_ledger':base['compute_ledger'],'expected_prefix':expected,
               'optimizer_preflight':{'initial_lrs':actual['initial_lrs'],'optimizer_kinds':actual['optimizer_kinds']},
               'costs':transfer.budget(),'reference_token_balanced':{'rows_sha256':'reference'},
               'observed_reference_costs':transfer.budget()['planned_stage_flops']}
        metas={transfer.EXPERIMENTS[experiment]['base']:(transfer.base_step(experiment),base)}
        parent=base
        stages=[base['compute_ledger']['stages'][0]]
        for i,(tag,step) in enumerate(zip(transfer.tags(experiment),(50,731,53,68))):
            meta=copy.deepcopy(parent)
            parent_source='base' if i==0 else 'sft' if i==1 else 'rl'
            parent_tag=transfer.EXPERIMENTS[experiment]['base'] if i==0 else transfer.tags(experiment)[i-1]
            parent_step=transfer.base_step(experiment) if i==0 else metas[parent_tag][0]
            stage={'stage':'sft' if i==0 else 'rl','uid':f'{experiment}-stage-{i}',
                'parent':f'{parent_source}:{parent_tag}:{parent_step}','model_tag':tag,'step':step,
                'flops':transfer.budget()['planned_stage_flops'][i]}
            if i==0:
                stage.update(tokens=50*512*1024,data={'sft':{'gsm8k':'g','mbpp':'m','tinygsm':'t','smoltalk':'s'}},
                             token_balanced=audit['reference_token_balanced'])
                user=transfer.sft_args(experiment)|{'source':'base','model_tag':parent_tag,'model_step':parent_step,
                    'output_tag':tag,'load_optimizer':1,'require_optimizer_state':1,
                    'replicate_exp83_control':experiment!='95','token_balanced_plan':transfer.PLAN,
                    'prefix_audit_output':str(transfer.prefix_path(experiment))}
                meta.update(user_config=user,token_balanced=audit['reference_token_balanced'],sft_prefix_audit=actual,val_bpb=.5)
                optimizer=self.root/'chatsft_checkpoints'/tag/'optim_000050_rank0.pt'
                optimizer.parent.mkdir(parents=True);optimizer.write_text('saved optimizer fixture')
            else:
                domain,target=transfer.TARGETS[i]
                stage.update(math_tokens=target+1 if domain=='math' else 0,
                             code_tokens=target+1 if domain=='code' else 0,
                             data={'rl':{'gsm8k':'gsm'} if domain=='math' else {'mbpp':'mbpp','tinygsm':'tiny'}})
            meta['compute_ledger']['stages'].append(stage)
            meta['compute_ledger']['train_flops']+=stage['flops']
            metas[tag]=(step,meta);parent=meta;stages.append(stage)
        audit['reference_final_ledger']={'stages':stages}
        transfer.audit_path(experiment).write_text(json.dumps(audit))
        transfer.prefix_path(experiment).write_text(json.dumps(actual))
        return metas,audit

    def chain_patches(self,metas):
        return (patch.object(transfer,'frozen_check'),
                patch.object(transfer,'checkpoint',side_effect=lambda root,source,tag,step=None:metas[tag]),
                patch.object(transfer,'official_result',side_effect=lambda tag,*args:report(.4,metas[tag][1]['compute_ledger']['train_flops'])))

    def test_both_designated_bases_and_three_rl_targets(self):
        self.assertEqual(set(transfer.EXPERIMENTS),{'90','91','92','95'})
        self.assertEqual(transfer.TARGETS[1:],(('math',30_000_000),('code',2_500_000),('math',2_500_000)))
        for experiment in transfer.EXPERIMENTS:
            with self.subTest(experiment=experiment):
                base=self.base(experiment)
                transfer.base_compatibility(experiment,base,base)
                self.assertEqual(len(set(transfer.tags(experiment))),4)
                self.assertTrue(all('exp'+experiment in tag for tag in transfer.tags(experiment)))

    def test_rejects_wrong_base_recipe_ancestry_architecture_and_compute(self):
        reference=self.base('90')
        for mutate in (
            lambda m:m['model_config'].update(n_embd=640),
            lambda m:m.update(mixture={'finemath':.3,'codeparrot':.7}),
            lambda m:m['user_config'].update(num_iterations=2520),
            lambda m:m['user_config'].update(unembedding_lr=.004),
            lambda m:m['compute_ledger']['stages'][0].update(init_from='other'),
            lambda m:m['compute_ledger']['stages'][0].update(tokens=1),
            lambda m:m['compute_ledger'].update(train_flops=2.5e18),
        ):
            bad=copy.deepcopy(reference);mutate(bad)
            with self.assertRaises(ValueError):transfer.base_compatibility('90',bad,reference)

    def test_missing_model_or_optimizer_stops_before_reference_replay(self):
        for experiment in transfer.EXPERIMENTS:
            folder=self.root/'base_checkpoints'/transfer.EXPERIMENTS[experiment]['base']
            folder.mkdir(parents=True)
            with patch.object(transfer,'reference_chain') as replay:
                with self.assertRaises(FileNotFoundError):transfer.preflight(self.root,experiment)
                for name in (f'model_{transfer.base_step(experiment):06d}.pt',f'meta_{transfer.base_step(experiment):06d}.json'):
                    (folder/name).write_text('fixture')
                with self.assertRaisesRegex(FileNotFoundError,'optimizer missing'):transfer.preflight(self.root,experiment)
                replay.assert_not_called()

    def test_overwrite_guards_preserve_every_stage_and_unexpected_identifier(self):
        for experiment in transfer.EXPERIMENTS:
            paths=[transfer.audit_path(experiment),transfer.prefix_path(experiment),Path(f'results/unexpected_exp{experiment}.json')]
            for i in range(4):paths.extend(transfer.stage_paths(self.root,experiment,i))
            for path in paths:
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text('preserve')
                with self.assertRaises(FileExistsError):transfer.unused(self.root,experiment,initial=True)
                self.assertEqual(path.read_text(),'preserve');path.unlink()

    def test_identical_packed_inputs_masks_updates_and_applied_lr_are_required(self):
        expected,actual=self.prefix()
        audit={'expected_prefix':expected,'optimizer_preflight':{'initial_lrs':actual['initial_lrs'],'optimizer_kinds':actual['optimizer_kinds']}}
        transfer.compare_sft(audit,actual)
        self.assertAlmostEqual(actual['steps'][24]['applied_lr_multiplier'],.9975)
        self.assertEqual(actual['steps'][-1]['applied_lr_multiplier'],0)
        for mutate in (
            lambda a:a['steps'][12].update(xy_sha256='changed mask'),
            lambda a:a.update(optimizer_updates=49),
            lambda a:a['steps'][24].update(applied_lr_multiplier=1.),
            lambda a:a['steps'][3].update(muon_momentum=.95),
            lambda a:a.update(initial_lrs=[.001,.002]),
        ):
            bad=copy.deepcopy(actual);mutate(bad)
            with self.assertRaises(ValueError):transfer.compare_sft(audit,bad)

    def test_complete_four_stage_lineage_and_rejects_corruptions(self):
        for experiment in transfer.EXPERIMENTS:
            metas,audit=self.chain(experiment)
            a,b,c=self.chain_patches(metas)
            with a,b,c:
                self.assertEqual(transfer.verify_stage(self.root,experiment,3)[0],68)
                tag=transfer.tags(experiment)[3];saved=copy.deepcopy(metas[tag])
                for mutate in (
                    lambda m:m['compute_ledger']['stages'][0].update(uid='forged'),
                    lambda m:m['compute_ledger']['stages'][-1].update(parent='rl:wrong:53'),
                    lambda m:m['compute_ledger']['stages'][-1].update(uid=m['compute_ledger']['stages'][0]['uid']),
                    lambda m:m['compute_ledger']['stages'][-1].update(code_tokens=1),
                    lambda m:m['compute_ledger']['stages'][-1].update(math_tokens=1),
                    lambda m:m['compute_ledger']['stages'][-1].update(data={'rl':{'gsm8k':'changed'}}),
                    lambda m:m['compute_ledger'].update(train_flops=3.1e18),
                ):
                    bad=copy.deepcopy(saved[1]);mutate(bad);metas[tag]=(saved[0],bad)
                    with self.assertRaises(ValueError):transfer.verify_stage(self.root,experiment,3)
                metas[tag]=saved
                sft=metas[transfer.tags(experiment)[0]][1]
                sft['user_config']['require_optimizer_state']=0
                with self.assertRaisesRegex(ValueError,'configuration'):transfer.verify_stage(self.root,experiment,3)

    def test_frozen_bytes_and_protected_files_are_rechecked(self):
        path=Path('input');path.write_text('original')
        audit={'frozen_sha256':{str(path):transfer.sha256_file(path)},'provenance':{'protected_files':{}}}
        transfer.frozen_check(audit);path.write_text('changed')
        with self.assertRaisesRegex(ValueError,'changed'):transfer.frozen_check(audit)
        audit={'frozen_sha256':{},'provenance':{'protected_files':{str(path):{'runtime_sha256':'original'}}}}
        with self.assertRaisesRegex(ValueError,'Protected'):transfer.frozen_check(audit)

    def test_actual_parent_budget_before_each_remaining_stage(self):
        cost=transfer.budget()
        self.assertAlmostEqual(cost['projected_total'],2.101685534449678e18,delta=512)
        self.assertAlmostEqual(cost['incremental_exploration'],5.68505599390656e16,delta=512)
        for first in range(4):
            self.assertLess(transfer.budget(2.1e18,first=first)['guarded_total'],3e18)
        with self.assertRaisesRegex(ValueError,'budget'):transfer.budget(2.999e18,first=3)

    def test_saved_optimizer_layout_rejects_empty_and_distinguishes_bad_moments(self):
        state={'param_groups':[{'kind':'adamw','params':[0],'betas':(.8,.96),'lr':.001}],
               'state':{0:{'step':5040,'exp_avg':torch.zeros(2),'exp_avg_sq':torch.ones(2)}}}
        same=copy.deepcopy(state);same['state'][0]['exp_avg'].fill_(5);same['param_groups'][0]['lr']=0
        self.assertEqual(transfer.optimizer_layout(state),transfer.optimizer_layout(same))
        same['state'][0]['exp_avg']=torch.zeros(3)
        self.assertNotEqual(transfer.optimizer_layout(state),transfer.optimizer_layout(same))
        with self.assertRaises(ValueError):transfer.optimizer_layout({'state':{},'param_groups':[]})

    def test_exp83_control_training_packing_masks_optimizer_and_schedule_are_unchanged(self):
        # Compare with the implementation used before Exp90/91. Only replay-base
        # authorization/help may differ, not any training/data-loader function.
        original=subprocess.check_output(['git','show',REPLAY_REVISION+':scripts/chat_sft.py'],cwd=ROOT,text=True)
        current=(ROOT/'scripts/chat_sft.py').read_text()
        old_tree,new_tree=ast.parse(original),ast.parse(current)
        functions=lambda tree:{n.name:ast.dump(n,include_attributes=False) for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
        self.assertEqual(functions(old_tree),functions(new_tree))
        loops=lambda tree:[ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,(ast.For,ast.While))]
        self.assertEqual(loops(old_tree),loops(new_tree))
        optimizer_load=lambda tree:next(ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.If) and ast.unparse(n.test)=='args.load_optimizer')
        self.assertEqual(optimizer_load(old_tree),optimizer_load(new_tree))
        for path in ('nanochat/sft_token_sampler.py','nanochat/sft_prefix_audit.py','nanochat/gpt.py','nanochat/optim.py'):
            self.assertEqual(subprocess.check_output(['git','show',REPLAY_REVISION+':'+path],cwd=ROOT),(ROOT/path).read_bytes())
        # Run the actual parent-selector statements without running model code.
        def select(tree,candidate,replay,tag):
            branch=next(n for n in tree.body if isinstance(n,ast.If) and ast.unparse(n.test)=='args.token_balanced_plan is not None')
            first=next(i for i,n in enumerate(branch.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='exp83' for t in n.targets))
            code=ast.Module(body=branch.body[first:first+3],type_ignores=[])
            env={'args':argparse.Namespace(token_balanced_candidate=candidate,replicate_exp83_control=replay,model_tag=tag)}
            exec(compile(code,'<selector regression>','exec'),env)
            return env['expected_tag'],env['expected_step'],env['expected_iterations']
        for candidate in ('Exp83Control','Exp83Treatment','Exp34Control'):
            self.assertEqual(select(old_tree,candidate,False,'d12_exp82_seed123_base'),select(new_tree,candidate,False,'d12_exp82_seed123_base'))
        self.assertEqual(select(new_tree,'Exp83Control',False,'d12_exp82_seed123_base'),('d12_exp82_seed123_base',5040,50))
        self.assertEqual(select(old_tree,'Exp83Control',True,'d12_exp48_code_heavy_long_base'),select(new_tree,'Exp83Control',True,'d12_exp48_code_heavy_long_base'))
        for experiment in ('90','91','92'):
            tag=transfer.EXPERIMENTS[experiment]['base']
            self.assertEqual(select(new_tree,'Exp83Control',True,tag),(tag,transfer.base_step(experiment),50))

    def test_stage_cli_stdout_is_only_integer(self):
        out,err=io.StringIO(),io.StringIO()
        def noisy(*args):print('diagnostic');return 731
        with patch.object(transfer,'start_stage',side_effect=noisy),patch.dict(os.environ), \
             patch('sys.argv',['transfer','start-stage','--experiment','90','--kind','code','--base-dir',str(self.root)]), \
             redirect_stdout(out),redirect_stderr(err):transfer.main()
        self.assertEqual(out.getvalue(),'731\n');self.assertIn('diagnostic',err.getvalue())

    def test_real_sft_entry_rejects_unapproved_replay_before_compute_init(self):
        for experiment in ('90','91'):
            result=subprocess.run([os.sys.executable,'-m','scripts.chat_sft',
                '--replicate-exp83-control','--model-tag=wrong','--device-type=cpu'],
                cwd=ROOT,text=True,capture_output=True,env=dict(os.environ,NANOCHAT_BASE_DIR=str(self.root)))
            self.assertNotEqual(result.returncode,0)
            self.assertIn('requires a designated base',result.stderr)
            self.assertNotIn('COMPUTE_DTYPE:',result.stdout)

    def test_completed_stage_metrics_preserve_bpb_rewards_tokens_and_all_subsets(self):
        metas,audit=self.chain('90')
        a,b,c=self.chain_patches(metas)
        with a,b,c,redirect_stderr(io.StringIO()):
            for index in range(4):
                tag=transfer.tags('90')[index]
                step,meta=metas[tag]
                parent=metas[transfer.EXPERIMENTS['90']['base']][1] if index==0 else metas[transfer.tags('90')[index-1]][1]
                previous=None if index==0 else report(.39,parent['compute_ledger']['train_flops'])
                start={'parent':meta['compute_ledger']['stages'][-1]['parent'],
                       'parent_metadata':parent,'parent_report':previous,'parent_sha256':{},'started_unix':0}
                paths=transfer.stage_paths(self.root,'90',index)
                paths[-2].write_text(json.dumps(start))
                if index:
                    domain=transfer.TARGETS[index][0]
                    paths[2].write_text(''.join(f'Step {i} | {domain} | mean reward 0.250 | math 1/2 code 0/0 tokens | {i}s\n' for i in range(1,step+1)))
                else:
                    paths[2].write_text('Total training time: 1.23m\nMinimum validation bpb: 0.4500\n')
                self.assertEqual(transfer.finish_stage(self.root,'90',index),step)
                metrics=json.loads(paths[-1].read_text())
                self.assertEqual(metrics['optimizer_updates'],step)
                self.assertEqual(set(metrics['subsets']),{'math/arithmetic','math/gsm8k_easy','code/python_math','code/mbpp_easy'})
                self.assertEqual(metrics['cumulative_flops'],meta['compute_ledger']['train_flops'])
                if index:
                    self.assertEqual(len(metrics['training_reward_updates']),step)
                    self.assertEqual(metrics['training_reward_updates'][-1]['reward_rounded'],.25)
                    self.assertAlmostEqual(metrics['score_change_points'],1.)
                else:
                    self.assertEqual(metrics['validation_bpb'],.5)
                    self.assertEqual(metrics['minimum_validation_bpb'],.45)
                with self.assertRaises(FileExistsError):transfer.finish_stage(self.root,'90',index)

    def test_missing_reward_updates_or_changed_parent_bytes_reject_finish(self):
        metas,audit=self.chain('90');index=1
        paths=transfer.stage_paths(self.root,'90',index)
        parent=metas[transfer.tags('90')[0]][1]
        source=Path('parent.pt');source.write_text('original parent bytes')
        start={'parent':'sft:'+transfer.tags('90')[0]+':50','parent_metadata':parent,
               'parent_report':report(.39,parent['compute_ledger']['train_flops']),
               'parent_sha256':{str(source):transfer.sha256_file(source)},'started_unix':0}
        paths[-2].write_text(json.dumps(start));paths[2].write_text('Step 1 | math | mean reward 0.250 | tokens | 1s\n')
        a,b,c=self.chain_patches(metas)
        with a,b,c:
            with self.assertRaisesRegex(ValueError,'Incomplete'):transfer.finish_stage(self.root,'90',index)
            source.write_text('changed')
            with self.assertRaisesRegex(ValueError,'Parent checkpoint bytes'):transfer.finish_stage(self.root,'90',index)
            self.assertFalse(paths[-1].exists())

    def test_start_stage_checks_actual_parent_and_budget_and_preserves_gate(self):
        metas,audit=self.chain('90');sft=transfer.tags('90')[0]
        folder=self.root/'chatsft_checkpoints'/sft
        (folder/'model_000050.pt').write_text('weights fixture')
        (folder/'meta_000050.json').write_text(json.dumps(metas[sft][1]))
        transfer.stage_paths(self.root,'90',0)[-1].write_text(json.dumps({'checkpoint_uid':'90-stage-0'}))
        a,b,c=self.chain_patches(metas)
        with a,b,c:
            self.assertEqual(transfer.start_stage(self.root,'90',1),50)
            gate=transfer.stage_paths(self.root,'90',1)[-2]
            value=json.loads(gate.read_text())
            self.assertEqual(value['parent'],'sft:'+sft+':50')
            self.assertLess(value['costs']['guarded_total'],3e18)
            with self.assertRaises(FileExistsError):transfer.start_stage(self.root,'90',1)

    def test_content_catalog_decontamination_and_fixed_rl_exclusions(self):
        val=Path('data/val');val.mkdir(parents=True);(val/'math_val.jsonl').write_text('fixture validation bytes')
        folder=self.root/'data/rl/gsm8k';folder.mkdir(parents=True)
        train=folder/'train.jsonl';train.write_text('fixture prepared bytes')
        manifest={'pipeline_version':1,'spec':transfer.rl.PROBLEM_SOURCES['gsm8k'],
            'outputs':[{'file':'train.jsonl','content_sha256':transfer.sha256_file(train)}],
            'decontamination':{'suites':transfer.suite_signature(['data/val']),
                'ngram':transfer.NGRAM,'ngram_short':transfer.NGRAM_SHORT,
                'exclude':transfer.exclude_signature(transfer.rl.excluded_problems('gsm8k'))}}
        def save(value):
            value=copy.deepcopy(value)
            value['fingerprint']=hashlib.sha256(json.dumps({'spec':value['spec'],'version':value['pipeline_version'],
                'outputs':[(o['file'],o['content_sha256']) for o in value['outputs']]},sort_keys=True).encode()).hexdigest()
            (folder/'manifest.json').write_text(json.dumps(value))
            return [{'data':{'rl':{'gsm8k':value['fingerprint']}}}]
        stages=save(manifest)
        evidence,frozen=transfer.data_checks(self.root,stages)
        self.assertTrue(evidence['rl/gsm8k']['content_verified']);self.assertIn(str(train),frozen)
        for mutate in (lambda m:m['decontamination'].update(exclude='wrong'),
                       lambda m:m['decontamination'].update(ngram=1),
                       lambda m:m.update(spec={'registry':'external'})):
            bad=copy.deepcopy(manifest);mutate(bad)
            with self.assertRaises(ValueError):transfer.data_checks(self.root,save(bad))
        stages=save(manifest);train.write_text('tampered')
        with self.assertRaisesRegex(ValueError,'bytes'):transfer.data_checks(self.root,stages)

    def test_official_flop_check_failure_or_missing_success_is_fatal(self):
        command=subprocess.CompletedProcess([],0,stdout='OK: estimates match the measured FLOPs',stderr='')
        with patch.object(transfer.subprocess,'run',return_value=command) as run:
            self.assertIn('OK:',transfer.flops_preflight())
            self.assertIn('--max-seq-len=1024',run.call_args.args[0])
        command.stdout='no result'
        with patch.object(transfer.subprocess,'run',return_value=command):
            with self.assertRaises(ValueError):transfer.flops_preflight()
        with patch.object(transfer.subprocess,'run',side_effect=subprocess.CalledProcessError(1,[])):
            with self.assertRaises(subprocess.CalledProcessError):transfer.flops_preflight()


class MixtureRunnerTests(unittest.TestCase):
    def run_fixture(self,experiment='90',failure='',preflight=False):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);repo=root/'repo';(repo/'scripts').mkdir(parents=True);(repo/'runs').mkdir()
            (repo/'.venv/bin').mkdir(parents=True);(repo/'.venv/bin/activate').write_text('true\n')
            (repo/'scripts/exp90_91_mixture_transfer.py').write_text('# fixture')
            common=repo/'runs/exp90_91_mixture_transfer_common.sh'
            shutil.copyfile(ROOT/'runs'/common.name,common)
            label={'90':'exp21','91':'exp05','95':'exp82_wd75'}[experiment]
            wrapper=f'exp{experiment}_{label}_exp86_recipe.sh'
            spool=root/'slurm_script';shutil.copyfile(ROOT/'runs'/wrapper,spool)
            binaries=root/'bin';binaries.mkdir();log=root/'commands.jsonl'
            python=binaries/'python'
            python.write_text('#!'+str(Path(os.sys.executable))+'\n'+r'''
import sys,os,json
args=sys.argv[1:]
with open(os.environ['FIXTURE_LOG'],'a') as f:f.write(json.dumps(args)+'\n')
module=args[args.index('-m')+1]
if module=='scripts.exp90_91_mixture_transfer':
    mode=next(a for a in args if a in ('preflight','start','start-stage','finish-stage'))
    kind=args[args.index('--kind')+1] if '--kind' in args else ''
    if os.environ.get('FIXTURE_FAILURE')==mode+':'+kind:raise SystemExit(42)
    if mode in ('start-stage','finish-stage'):print({'sft':5040 if mode=='start-stage' else 50,'math':50 if mode=='start-stage' else 731,'code':731 if mode=='start-stage' else 53,'final_math':53 if mode=='start-stage' else 68}[kind])
elif module in ('scripts.chat_sft','scripts.chat_rl','scripts.evaluate'):
    if os.environ.get('FIXTURE_FAILURE')==module:raise SystemExit(43)
''')
            python.chmod(0o755)
            env=dict(os.environ,PATH=str(binaries)+os.pathsep+os.environ['PATH'],SLURM_SUBMIT_DIR=str(repo),
                FIXTURE_LOG=str(log),FIXTURE_FAILURE=failure,EXP90_91_PREFLIGHT_ONLY='1' if preflight else '0')
            result=subprocess.run(['bash',str(spool)],env=env,capture_output=True,text=True)
            return result,[json.loads(line) for line in log.read_text().splitlines()]

    def test_both_spooled_runners_match_four_stage_recipe_and_evaluate_every_stage(self):
        for experiment in ('90','91'):
            result,commands=self.run_fixture(experiment)
            self.assertEqual(result.returncode,0,result.stderr)
            modules=[row[row.index('-m')+1] for row in commands]
            self.assertEqual(modules.count('scripts.chat_sft'),1)
            self.assertEqual(modules.count('scripts.chat_rl'),3)
            self.assertEqual(modules.count('scripts.evaluate'),4)
            self.assertNotIn('scripts.base_train',modules)
            rl=[row for row,module in zip(commands,modules) if module=='scripts.chat_rl']
            self.assertEqual([(next(a for a in row if a.startswith('--math-tokens=')),next(a for a in row if a.startswith('--code-tokens='))) for row in rl],
                [('--math-tokens=30000000','--code-tokens=0'),('--math-tokens=0','--code-tokens=2500000'),('--math-tokens=2500000','--code-tokens=0')])
            sft=next(row for row,module in zip(commands,modules) if module=='scripts.chat_sft')
            for option in ('--require-optimizer-state=1','--num-iterations=50','--unembedding-lr=0.008','--replicate-exp83-control'):
                self.assertIn(option,sft)

    def test_preflight_only_and_failed_checks_never_train(self):
        result,commands=self.run_fixture(preflight=True)
        self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(len(commands),1)
        for failure in ('start:','start-stage:sft'):
            result,commands=self.run_fixture(failure=failure)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse(any('scripts.chat_sft' in row or 'scripts.chat_rl' in row for row in commands))

    def test_every_stage_gate_and_training_or_evaluation_failure_stops_successors(self):
        for failure in ('finish-stage:sft','start-stage:math','finish-stage:math','start-stage:code',
                        'finish-stage:code','start-stage:final_math','scripts.chat_rl','scripts.evaluate'):
            result,commands=self.run_fixture(failure=failure)
            self.assertNotEqual(result.returncode,0,(failure,result.stderr))
            rl=[row for row in commands if 'scripts.chat_rl' in row]
            expected_max=0 if failure in ('finish-stage:sft','start-stage:math','scripts.evaluate') else 1 if failure in ('finish-stage:math','start-stage:code','scripts.chat_rl') else 2
            self.assertLessEqual(len(rl),expected_max)

    def test_kuma_resources_and_no_nested_submissions(self):
        for name in ('exp90_exp21_exp86_recipe.sh','exp91_exp05_exp86_recipe.sh'):
            text=(ROOT/'runs'/name).read_text()
            for directive in ('--partition=l40s','--qos=academic','--gres=gpu:1','--time=03:00:00'):
                self.assertIn('#SBATCH '+directive,text)
        text=(ROOT/'runs/exp90_91_mixture_transfer_common.sh').read_text()
        self.assertNotIn('sbatch ',text)


if __name__=='__main__':unittest.main()
