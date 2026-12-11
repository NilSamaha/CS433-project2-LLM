"""Targeted checks for the three recipe configurations; no training/inference."""
import copy
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import exp86_87_math_refinement as short
from scripts import exp90_91_mixture_transfer as post
from tests.test_exp86_87_math_refinement import report,CONFIG

ROOT=Path(__file__).resolve().parents[1]


def reference_models():
    tags=[post.REFERENCE_BASE,'d12_exp83_control_sft50','d12_exp83_control_math_rl_30m',
          'd12_exp84_exp83control_code_rl_2p5m',post.REFERENCE_FINAL]
    costs=[2.0448349745106125e18,2.02860612550656e16,3.1891601956170096e16,2686450313274288.,2605997781313056.]
    steps=[5040,50,772,51,67];stages=[];models={}
    for i,(tag,cost,step) in enumerate(zip(tags,costs,steps)):
        domain='code' if i==3 else 'math'
        stage={'uid':post.REFERENCE_FINAL_UID if i==4 else f'fixture-{i}',
            'stage':'base_train' if i==0 else 'sft' if i==1 else 'rl','model_tag':tag,'step':step,'flops':cost}
        if i:
            source='base' if i==1 else 'sft' if i==2 else 'rl'
            stage['parent']=f'{source}:{tags[i-1]}:{steps[i-1]}'
        if i>=2:
            stage.update(math_tokens=(30004923 if i==2 else 2504928) if domain=='math' else 0,
                         code_tokens=2500845 if domain=='code' else 0,
                         data={'rl':{'gsm8k':'gsm'} if domain=='math' else {'tinygsm':'tiny','mbpp':'mbpp'}})
        stages.append(stage)
        models[tag]={'model_config':CONFIG,'compute_ledger':{'stages':copy.deepcopy(stages),'train_flops':sum(s['flops'] for s in stages)}}
    models[tags[1]].update(user_config=copy.deepcopy(post.SFT_ARGS),max_seq_len=1024)
    return models


class RefinementTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name);before=Path.cwd();os.chdir(self.root);self.addCleanup(os.chdir,before)
        Path('results').mkdir();self.models=reference_models();self.parent=self.models[post.REFERENCE_FINAL]
        self.parent_report=report(.4115613553113553,self.parent['compute_ledger']['train_flops'])
        folder=self.root/'chatrl_checkpoints'/post.REFERENCE_FINAL;folder.mkdir(parents=True)
        (folder/'model_000067.pt').write_text('fixture checkpoint')
        (folder/'meta_000067.json').write_text(json.dumps(self.parent))
        tokenizer=self.root/'tokenizer/tokenizer.pkl';tokenizer.parent.mkdir();tokenizer.write_text('fixture tokenizer')

    def test_parent_resolution_delegates_to_existing_full_exp86_chain(self):
        with patch.object(post,'reference_chain',return_value=({},list(self.models.values()),self.parent_report)) as verify:
            for exp in ('93','94'):
                step,meta,official=short.parent_check(self.root,exp)
                self.assertEqual(step,67);self.assertEqual(meta,self.parent);self.assertEqual(official,self.parent_report)
            self.assertEqual(verify.call_count,2)
        self.assertEqual(short.refinement('93'),('code',1000000))
        self.assertEqual(short.refinement('94'),('math',1000000))

    def test_each_refinement_checks_domain_data_and_records_realized_metrics(self):
        for exp in ('93','94'):
            with self.subTest(experiment=exp):
                domain,target=short.refinement(exp)
                data={'rl':{'tinygsm':'tiny','mbpp':'mbpp'} if domain=='code' else {'gsm8k':'gsm'}}
                with patch.object(post,'reference_chain',return_value=({},list(self.models.values()),self.parent_report)), \
                     patch.object(post,'data_checks',return_value=({},{})) as data_check, \
                     patch.object(post,'provenance',return_value={'protected_files':{}}):
                    audit=short.preflight(self.root,exp)
                    self.assertEqual(audit['rl_data'],data)
                    self.assertEqual(data_check.call_args.args[1][0]['uid'],
                                     'fixture-3' if domain=='code' else post.REFERENCE_FINAL_UID)
                    paths=short.outputs(self.root,exp);paths[3].write_text(json.dumps(audit))
                    child=copy.deepcopy(self.parent)
                    stage={'uid':f'child-{exp}','stage':'rl','step':25,'model_tag':short.EXPERIMENTS[exp][0],
                        'parent':audit['parent'],'math_tokens':target+123 if domain=='math' else 0,
                        'code_tokens':target+123 if domain=='code' else 0,'flops':1.1e15,'data':data}
                    child['compute_ledger']['stages'].append(stage);child['compute_ledger']['train_flops']+=stage['flops']
                    folder=paths[0];folder.mkdir(parents=True)
                    (folder/'model_000025.pt').write_text('fixture child')
                    (folder/'meta_000025.json').write_text(json.dumps(child))
                    paths[2].write_text('\n'.join(f'Step {i} | {domain} | mean reward 0.250 | tokens | {i}s' for i in range(1,26)))
                    final=report(.42,child['compute_ledger']['train_flops'])
                    with patch.object(short,'official_result',return_value=final),redirect_stdout(io.StringIO()):
                        short.finish(self.root,exp)
                    metrics=json.loads(paths[-1].read_text())
                    self.assertEqual(metrics[f'realized_{domain}_tokens'],target+123)
                    self.assertEqual(metrics['optimizer_updates'],25)
                    self.assertEqual(len(metrics['training_reward_updates']),25)
                    self.assertEqual(len(metrics['subsets']),4)
                    self.assertAlmostEqual(metrics['score_change_points'],100*(.42-.4115613553113553))
                    with self.assertRaises(FileExistsError):short.preflight(self.root,exp)

    def test_parent_hash_changes_stop_refinement_analysis(self):
        exp='94'
        with patch.object(post,'reference_chain',return_value=({},list(self.models.values()),self.parent_report)), \
             patch.object(post,'data_checks',return_value=({},{})), \
             patch.object(post,'provenance',return_value={'protected_files':{}}):
            audit=short.preflight(self.root,exp)
        short.outputs(self.root,exp)[3].write_text(json.dumps(audit))
        (self.root/'chatrl_checkpoints'/post.REFERENCE_FINAL/'model_000067.pt').write_text('changed')
        with self.assertRaisesRegex(ValueError,'changed'):short.finish(self.root,exp)

    def test_reported_reference_schedule_mismatch_is_fatal(self):
        code=self.models['d12_exp84_exp83control_code_rl_2p5m']
        self.models['d12_exp83_control_sft50']['user_config']['warmdown_ratio']=.6
        def checkpoint(root,source,tag,step=None):
            meta=self.models[tag];return meta['compute_ledger']['stages'][-1]['step'],meta
        with patch.object(post,'plan_check',return_value={}),patch.object(post,'stage_check'), \
             patch.object(post,'parent_check',return_value=(51,code,{})), \
             patch.object(post,'checkpoint',side_effect=checkpoint), \
             patch.object(post,'official_result',return_value=self.parent_report):
            with self.assertRaisesRegex(ValueError,"warmdown_ratio.*observed.*0.6.*expected.*0.5"):
                post.reference_chain(self.root)

    def test_warmdown_changes_only_schedule_and_preserves_all_packed_inputs(self):
        from tests.test_exp90_91_mixture_transfer import MixtureTransferTests
        helper=MixtureTransferTests();helper.root=self.root
        old,control=helper.prefix(.5);new,treatment=helper.prefix(.75)
        self.assertEqual(old,new)
        self.assertEqual(control['xy_prefix_sha256'],treatment['xy_prefix_sha256'])
        self.assertEqual([s['xy_sha256'] for s in control['steps']],[s['xy_sha256'] for s in treatment['steps']])
        self.assertEqual({k for k,v in post.sft_args('95').items() if v!=post.SFT_ARGS[k]},{'warmdown_ratio'})
        self.assertEqual(post.SFT_ARGS['warmdown_ratio'],.5)
        self.assertEqual(treatment['optimizer_updates'],50)
        self.assertLess(treatment['steps'][12]['applied_lr_multiplier'],1.)
        audit={'expected_prefix':new,'optimizer_preflight':{'initial_lrs':treatment['initial_lrs'],'optimizer_kinds':treatment['optimizer_kinds']}}
        post.compare_sft(audit,treatment,.75)
        with self.assertRaises(ValueError):post.compare_sft(audit,treatment,.5)
        changed=copy.deepcopy(treatment);changed['steps'][3]['xy_sha256']='bad mask'
        with self.assertRaises(ValueError):post.compare_sft(audit,changed,.75)

    def test_budget_uses_one_million_tokens_or_the_existing_full_recipe(self):
        for exp in ('93','94'):
            c=short.budget(exp,self.parent['compute_ledger']['train_flops'])
            self.assertEqual(c['planned_increment'],1044699962400000.)
            self.assertAlmostEqual(c['projected_total'],2.1033497857788355e18,delta=512)
            self.assertLess(c['guarded_total'],3e18)
        self.assertAlmostEqual(post.budget()['projected_total'],2.101685534449678e18,delta=512)

    def test_training_and_compute_implementations_remain_byte_identical(self):
        for path in ('scripts/chat_sft.py','scripts/chat_rl.py','scripts/base_train.py','nanochat/compute.py',
                     'scripts/plan_budget.py','nanochat/rl.py','scripts/evaluate.py','nanochat/sft_token_sampler.py'):
            self.assertEqual((ROOT/path).read_bytes(),subprocess.check_output(['git','show','51de5f4:'+path],cwd=ROOT))


class RunnerTests(unittest.TestCase):
    def test_exp95_reuses_full_runner_and_changes_only_requested_sft_flag(self):
        from tests.test_exp90_91_mixture_transfer import MixtureRunnerTests
        result,commands=MixtureRunnerTests().run_fixture('95')
        self.assertEqual(result.returncode,0,result.stderr)
        sft=next(c for c in commands if 'scripts.chat_sft' in c)
        self.assertIn('--model-tag=d12_exp82_seed123_base',sft)
        self.assertIn('--warmdown-ratio=0.75',sft)
        self.assertIn('--num-iterations=50',sft);self.assertIn('--require-optimizer-state=1',sft)
        self.assertNotIn('--replicate-exp83-control',sft)  # original Control already authorizes Exp82
        self.assertEqual(sum('scripts.chat_rl' in c for c in commands),3)
        self.assertEqual(sum('scripts.evaluate' in c for c in commands),4)

    def test_short_runners_use_one_inline_checked_stage(self):
        for exp,domain in (('93','code'),('94','math')):
            with tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);repo=root/'repo';(repo/'runs').mkdir(parents=True);(repo/'scripts').mkdir()
                (repo/'.venv/bin').mkdir(parents=True);(repo/'.venv/bin/activate').write_text('true\n')
                (repo/'scripts/exp86_87_math_refinement.py').write_text('# fixture')
                common=(ROOT/'runs/exp86_87_math_refinement_common.sh').read_text()
                # Keep the real orchestration; redirect only its existing venv location.
                common=common.replace('$HOME/projects/CS433-project2-LLM/.venv/bin/activate','$repo_dir/.venv/bin/activate')
                (repo/'runs/exp86_87_math_refinement_common.sh').write_text(common)
                spool=root/'slurm';shutil.copyfile(ROOT/f'runs/exp{exp}_exp86_{domain}_rl_1m.sh',spool)
                binaries=root/'bin';binaries.mkdir();log=root/'commands'
                fake=binaries/'python'
                fake.write_text('#!'+os.sys.executable+'\n'+r'''
import sys,os,json
args=sys.argv[1:]
with open(os.environ['FIXTURE_LOG'],'a') as f:f.write(json.dumps(args)+'\n')
if 'start' in args:
    if os.environ.get('FAIL_START')=='1':raise SystemExit(42)
    print(67)
''');fake.chmod(0o755)
                env=dict(os.environ,PATH=str(binaries)+os.pathsep+os.environ['PATH'],SLURM_SUBMIT_DIR=str(repo),
                    FIXTURE_LOG=str(log),EXP86_87_PREFLIGHT_ONLY='0')
                for fail in ('0','1'):
                    log.write_text('');env['FAIL_START']=fail
                    result=subprocess.run(['bash',str(spool)],env=env,text=True,capture_output=True)
                    commands=[json.loads(l) for l in log.read_text().splitlines()]
                    if fail=='1':
                        self.assertNotEqual(result.returncode,0)
                        self.assertFalse(any('scripts.chat_rl' in c for c in commands));continue
                    self.assertEqual(result.returncode,0,result.stderr)
                    self.assertIn('start',commands[0])
                    rl=next(c for c in commands if 'scripts.chat_rl' in c)
                    self.assertIn('--model-tag=d12_exp86_exp84_math_rl_2p5m',rl)
                    self.assertIn(f'--{domain}-tokens=1000000',rl)
                    self.assertIn(f'--{"math" if domain=="code" else "code"}-tokens=0',rl)
                    self.assertEqual(sum('scripts.evaluate' in c for c in commands),1)


if __name__=='__main__':unittest.main()
