"""Fresh game rollouts, categorical policy updates, and periodic fixed game validation."""
import json
import math
import os
import signal
import argparse
import sys
import subprocess
import threading
import time
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import tinker
import torch
from rl.learning import build, score_centering_loss
from policy import CookbookRenderer
CODE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out-dir', required=True)
parser.add_argument('--checkpoint', help='optional Tinker checkpoint path; otherwise start from the base model')
parser.add_argument('--model', default='thinkingmachines/Inkling-2-Mini:peft:262144')
parser.add_argument('--rank', type=int, default=32)
parser.add_argument('--project-id', help='optional Tinker project ID')
parser.add_argument('--tokenizer', default='thinkingmachines/Inkling-2-Small')
parser.add_argument('--updates', type=int, default=8)
parser.add_argument('--workers', type=int, default=16)
parser.add_argument('--decisions-per-episode', type=int, default=32)
parser.add_argument('--frame-cap', type=int, default=7200)
parser.add_argument('--learning-rate', type=float, default=1e-7)
parser.add_argument('--max-learning-rate', type=float, default=1e-6)
parser.add_argument('--kl-coeff', type=float, default=.05)
parser.add_argument('--budget-usd', type=float, default=200)
parser.add_argument('--port', type=int, default=18481)
parser.add_argument('--validate-every', type=int, default=4)
parser.add_argument('--eval-opponents', default='cpu:7,cpu:8,cpu:9', help='comma-separated cpu:<level>, phillip:<model>, or hal:<bundle>')
parser.add_argument('--prefill-price', type=float, default=.15, help='USD per million uncached input tokens')
parser.add_argument('--sample-price', type=float, default=.5, help='USD per million output tokens')
parser.add_argument('--train-price', type=float, default=1.5, help='USD per million training tokens')
parser.add_argument('--tasks-file', help='list of starting tasks, reseeded each round; defaults to CPU levels 7,8,9')
args = parser.parse_args()
if args.updates<1 or args.workers<1 or args.frame_cap<1 or args.decisions_per_episode<1 or args.validate_every<1 or args.budget_usd<=0 or min(args.prefill_price,args.sample_price,args.train_price)<=0:
    parser.error('counts, frame cap, budget, and validation interval must be positive')
if not os.environ.get('TINKER_API_KEY'):parser.error('set TINKER_API_KEY in the environment')
ROOT = Path(args.out_dir).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
if (ROOT/'status.json').exists():parser.error('choose a new output directory; existing runs are preserved')
PLAN = dict(updates=args.updates, decisions_per_episode=args.decisions_per_episode,
    initial_learning_rate=args.learning_rate, maximum_learning_rate=args.max_learning_rate,
    maximum_estimated_gross_usd=args.budget_usd, prefill_per_million=args.prefill_price,
    sample_per_million=args.sample_price, train_per_million=args.train_price, melee_python=sys.executable)
(ROOT/'config.json').write_text(json.dumps(vars(args),indent=2)+'\n')
PREVIOUS = CODE

state={'status':'starting','pid':os.getpid(),'started_at':time.time(),'updates':[],'evaluations':[],
       'sampling_requests':0,'estimated_gross_usd':0.,'sampling_errors':0}
lock=threading.Lock();sampler=None
def save():
    with lock:
        p=ROOT/'status.tmp';p.write_text(json.dumps(state,indent=2,allow_nan=False)+'\n');p.replace(ROOT/'status.json')
def charge(amount):
    with lock:
        if state['estimated_gross_usd']+amount>PLAN['maximum_estimated_gross_usd']:raise RuntimeError('Configured usage budget reached')
        state['estimated_gross_usd']+=amount

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*_):pass
    def do_POST(self):
        try:
            assert self.path=='/v1/completions'
            length=int(self.headers['Content-Length']);assert 0<length<1000000
            d=json.loads(self.rfile.read(length));tokens=d['prompt'];ids=d['logprob_token_ids']
            assert d['model']=='melee-current' and 1<len(tokens)<16000 and len(ids)==20 and len(set(ids))==20
            assert all(type(x)is int and x>=0 for x in tokens+ids)
            charge(((len(tokens)+1)*PLAN['prefill_per_million']+PLAN['sample_per_million'])/1e6)
            targets=torch.full((len(tokens),20),-1,dtype=torch.int64);targets[-1]=torch.tensor(ids)
            response=sampler.sample(prompt=tinker.ModelInput.from_ints(tokens+[ids[0]]),num_samples=1,
                sampling_params=tinker.SamplingParams(max_tokens=1),
                target_prompt_logprobs=tinker.TensorData.from_torch_sparse(targets,pad_value=-1)).result(timeout=120)
            scores=response.target_prompt_logprobs.to_torch()[-1].tolist()
            assert all(math.isfinite(x) for x in scores)
            body={'model':d['model'],'choices':[{'prompt_token_ids':tokens,'token_ids':[ids[0]],
                'logprobs':{'top_logprobs':[{f'token_id:{k}':v for k,v in zip(ids,scores)}]}}]}
            with lock:state['sampling_requests']+=1
            self.send_response(200)
        except Exception as e:
            with lock:state['sampling_errors']+=1
            body={'error':type(e).__name__+': '+str(e)[:150]};self.send_response(503)
        payload=json.dumps(body).encode();self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)

def score(datums):
    count=sum(d.model_input.length for d in datums)
    charge(count*PLAN['train_per_million']/1e6)
    inputs=[replace(d,loss_fn_inputs={'target_tokens':d.loss_fn_inputs['target_tokens'],
        'weights':tinker.TensorData.from_torch(torch.zeros_like(d.loss_fn_inputs['weights'].to_torch()))}) for d in datums]
    result=trainer.forward(inputs,'cross_entropy').result()
    return [o['logprobs'].to_torch()[-1].double().softmax(-1).tolist() for o in result.loss_fn_outputs]
def distance(a,b):
    values=sorted(sum(abs(x-y) for x,y in zip(p,q))/2 for p,q in zip(a,b,strict=True))
    return {'mean':sum(values)/len(values),'p95':values[math.ceil(.95*len(values))-1],'max':max(values)}
def run_command(command,log,timeout):
    with log.open('w') as stream:
        child=subprocess.Popen(command,env=game_env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        with lock:state.setdefault('child_pids',{})[log.name]=child.pid
        save();deadline=time.monotonic()+timeout
        try:
            while child.poll() is None:
                if time.monotonic()>deadline:raise TimeoutError('Emulator batch stalled')
                save();time.sleep(10)
            return child.returncode
        finally:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            with lock:state['child_pids'].pop(log.name,None)

def policy_args():
    result=[]
    for pair in [f'url=http://127.0.0.1:{args.port}/v1/completions','api_key=local','model=melee-current',
                 'timeout=120','tokenizer='+args.tokenizer,'sample=true','temperature=1',
                 'tasks='+str(PREVIOUS/'prompts/default.json')]:result+=['--policy-arg',pair]
    return result
def evaluate(step):
    state['status']='validating';save();rows=[]
    def arm(pair):
            opponent,stage=pair
            level = int(opponent.split(':')[1]) if opponent.startswith('cpu:') else 0
            kind = 'cpu' if level else opponent
            label=f'eval-s{step:02d}-{opponent.replace(":","-").replace("/","_")}-{stage}'
            command=[PLAN['melee_python'],str(PREVIOUS/'run_grid.py'),'--policy','baseten',*policy_args(),
                '--label',label,'--out-dir',str(ROOT/'validation'),'--games','4','--workers','4',
                '--stage',stage,'--seed',str(40000+(stage=='BATTLEFIELD')),'--cpu-character','FOX','--stocks','2',
                '--timer-minutes','8','--decide-every','1','--delay','9','--repress','hands','--opponent',kind,'--levels',str(level or 1),
                '--opponent-threads','1','--hal-profile','ranked','--game-timeout','10800','--retries','1','--max-policy-failure-rate','0']
            rc=run_command(command,ROOT/(label+'.log'),14400)
            files=list((ROOT/'validation'/label/'results').glob('*.json'))
            results=[json.loads(p.read_text()) for p in files if not p.name.endswith('.error.json')]
            return {'opponent':opponent,'stage':stage,'planned':4,'completed':len(results),'wins':sum(d['win'] for d in results),
                'errors':sum(p.name.endswith('.error.json') for p in files),'returncode':rc}
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(arm,[(o,s) for o in args.eval_opponents.split(',') for s in ['FINAL_DESTINATION','BATTLEFIELD']]))
    state['evaluations'].append({'step':step,'rows':rows});save()

service=None;server=None;succeeded=False
def interrupted(*_):raise KeyboardInterrupt('Training stopped by signal')
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
game_env=os.environ.copy();game_env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
save()
try:
    service = tinker.ServiceClient(**({'project_id':args.project_id} if args.project_id else {}))
    trainer = (service.create_training_client_from_state(args.checkpoint).result() if args.checkpoint
               else service.create_lora_training_client(base_model=args.model, rank=args.rank).result())
    state['training_model_id'] = str(trainer.model_id)
    sampler = trainer.save_weights_and_get_sampling_client().result()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler);server.daemon_threads=True
    threading.Thread(target=server.serve_forever,daemon=True).start()
    # Exercise the actual hosted sampler once before paying for emulator rollouts.
    renderer=CookbookRenderer(args.tokenizer)
    tokens,ids=renderer('Choose a safe Captain Falcon controller input.',[(str(i),str(i)) for i in range(20)])
    import urllib.request
    request=urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/completions',data=json.dumps({'model':'melee-current','prompt':tokens,'logprob_token_ids':ids}).encode(),headers={'Content-Type':'application/json'})
    assert json.load(urllib.request.urlopen(request,timeout=150))['model']=='melee-current'
    state['sampler_verified']=True;save()
    # Save the parent sampler for a matched evaluation after training has begun.
    parent_sampler=sampler
    lr=PLAN['initial_learning_rate'];empty_batches=0
    for step in range(1,PLAN['updates']+1):
        directory=ROOT/f'rollouts-{step:02d}';directory.mkdir(exist_ok=False)
        base_tasks = (json.loads(Path(args.tasks_file).read_text()) if args.tasks_file else
            [{'cpu_level':level,'cpu_character':'FOX','stage':stage} for level in [7,8,9]
             for stage in ['FINAL_DESTINATION','BATTLEFIELD']])
        tasks = [{**task,'emulator_seed':50000+step*100+index} for index,task in enumerate(base_tasks)]
        taskfile=directory/'tasks.json';taskfile.write_text(json.dumps(tasks,indent=2))
        state.update(status='collecting',round=step,learning_rate=lr);save()
        command=[PLAN['melee_python'],str(PREVIOUS/'rl/collect.py'),'local','--round-dir',str(directory),
            '--tasks-file',str(taskfile),'--policy','baseten',*policy_args(),
            '--group-size','4','--workers',str(args.workers),'--decide-every','1','--frame-cap',str(args.frame_cap),'--delay','9',
            '--episode-timeout','10800','--retries','1','--repress','hands','--policy-seed-base',str(50000+step)]
        rc=run_command(command,directory/'capture.log',24000)
        datums,targets,coverage=build(directory,decisions=PLAN['decisions_per_episode'],seed=step,tokenizer=args.tokenizer)
        entry={'round':step,'capture_returncode':rc,'coverage':coverage,'learning_rate':lr}
        state['updates'].append(entry);save()
        if not datums:
            empty_batches+=1;entry['status']='no_informative_completed_groups';save()
            if empty_batches>=3:raise RuntimeError('Three empty rollout batches; needs diagnosis')
            continue
        empty_batches=0
        count=sum(d.model_input.length for d in datums)
        entry.update(datums=len(datums),input_tokens=count,status='updating');state['status']='training';save()
        before=score(datums);behavior=[t['q'] for t in targets]
        entry['sampler_learner_tv']=distance(before,behavior)
        if entry['sampler_learner_tv']['mean']>.03 or entry['sampler_learner_tv']['p95']>.1:raise RuntimeError('Current sampler and learner disagree')
        charge(2*count*PLAN['train_per_million']/1e6)
        trained_future=trainer.forward_backward_custom(datums,lambda _data,scores:score_centering_loss(targets,scores,args.kl_coeff))
        optimized_future=trainer.optim_step(tinker.AdamParams(learning_rate=lr,beta1=.9,beta2=.95,eps=1e-8,weight_decay=.01,grad_clip_norm=1.))
        trained,optimized=trained_future.result(),optimized_future.result()
        entry['metrics']=trained.metrics;entry['optimizer_metrics']=optimized.metrics
        after=score(datums);entry['update_tv']=distance(before,after)
        if entry['update_tv']['mean']>.05 or entry['update_tv']['p95']>.15:raise RuntimeError('Unstable update; preserve checkpoint and diagnose')
        saved=trainer.save_state(f'step-{step}').result()
        private=ROOT/f'checkpoint-{step:02d}-private.json';private.write_text(json.dumps({'provider':'tinker','path':saved.path}));private.chmod(0o600)
        entry['status']='checkpoint_saved';save()
        sampler=trainer.save_weights_and_get_sampling_client().result()
        if entry['update_tv']['mean']<.005:lr=min(lr*1.5,PLAN['maximum_learning_rate'])
        elif entry['update_tv']['mean']>.025:lr=max(lr*.5,1e-8)
        if step%args.validate_every==0 or step==args.updates:
            current_sampler=sampler
            if not state['evaluations']:
                sampler=parent_sampler;evaluate(0)
            sampler=current_sampler;evaluate(step)
    state['status']='completed_pending_checkpoint_selection';succeeded=True
except BaseException as e:
    state.update(status='stopped',error_type=type(e).__name__,error=str(e)[:500])
    raise
finally:
    if server is not None:server.shutdown();server.server_close()
    if service is not None:
        try:
            service.close('success' if succeeded else 'errored',detail='Smash RL training').result(timeout=45)
            state['cleanup']='remote session closed'
        except Exception as e:state['cleanup_error']=type(e).__name__
    state['finished_at']=time.time();save()
