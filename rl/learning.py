"""Convert valid completed game captures; truncations and errors remain in coverage."""
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT)]
import rollout
import tinker
import torch
from policy import CookbookRenderer

def completed(episode):
    if not episode['usable']:return 'unusable'
    if episode['reward']['cap_hit']:return 'truncated'
    return 'completed'

def build(directory, decisions=32, seed=0, tokenizer="thinkingmachines/Inkling-2-Small"):
    renderer=CookbookRenderer(tokenizer)
    grouped=defaultdict(list);rng=random.Random(seed)
    report={'completed':0,'truncated':0,'unusable':0,'invalid':[],
            'errors':len(list((directory/'results').glob('*.error.json'))),'groups':[]}
    for path in sorted((directory/'episodes').glob('*.json.gz')):
        try:
            episode=rollout.read_episode(path)
            state=completed(episode);report[state]+=1
            if state!='completed':continue
            assert not rollout.verify_prompts(episode), 'prompt reconstruction failed'
            task=episode['task'];opponent=task.get('opponent','cpu')
            assert task['delay']==9 and task['decide_every']==1 and task['repress']=='hands'
            if opponent.startswith('hal:'):assert episode['result']['opponent_config']['profile']=='ranked'
            eligible=[i for i,d in enumerate(episode['decisions']) if d['f']<=episode['reward']['frames']-task['delay']]
            assert eligible
            samples=[]
            for index in sorted(rng.sample(eligible,min(decisions,len(eligible)))):
                d=episode['decisions'][index];q=d['q'];selected=d['a']
                assert not d['fb'] and q is not None
                assert len(q)==20 and all(math.isfinite(v) and v>=0 for v in q) and abs(sum(q)-1)<1e-6
                tokens,ids=renderer(rollout.model_text(episode,index),episode['prompt']['choices'])
                assert len(tokens)==d['n'], 'token count changed'
                samples.append({"tokens": tokens, "ids": ids, "q": q, "selected": selected})
            key=(opponent,task['stage'],task['emulator_seed'])
            grouped[key].append({'samples': samples, 'reward': episode['reward']['reward']})
        except Exception as error:
            report['invalid'].append({'file':path.name,'reason':str(error)[:200]})
    groups=[]
    for key,members in grouped.items():
        varied=max(t['reward'] for t in members)-min(t['reward'] for t in members)>1e-6
        keep=len(members)>=2 and varied
        report['groups'].append({'key':key,'size':len(members),'informative':keep,'rewards':[t['reward'] for t in members]})
        if keep:groups.append(members)
    datums, targets = [], []
    for group in groups:
        mean = sum(t['reward'] for t in group) / len(group)
        for trajectory in group:
            advantage = trajectory['reward'] - mean
            for sample in trajectory['samples']:
                ids = torch.zeros((len(sample['tokens']), len(sample['ids'])), dtype=torch.int64)
                ids[-1] = torch.tensor(sample['ids'])
                datums.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(sample['tokens']),
                    loss_fn_inputs={'target_tokens': tinker.TensorData.from_torch_sparse(ids),
                                    'weights': tinker.TensorData.from_torch_sparse(torch.zeros_like(ids, dtype=torch.float32))}))
                targets.append({'q': sample['q'], 'selected': sample['selected'], 'advantage': advantage})
    return datums, targets, report


def score_centering_loss(targets, logprobs, kl_coeff=0.05):
    """Categorical score centering with KL to the recorded behavior policy."""
    losses, kls, entropies = [], [], []
    assert len(targets) == len(logprobs) and targets
    for target, scores in zip(targets, logprobs, strict=True):
        scores = scores[-1].double()
        assert scores.numel() == len(target['q']) and torch.isfinite(scores).all()
        logp = scores.log_softmax(-1)
        q = torch.tensor(target['q'], dtype=logp.dtype, device=logp.device)
        q = q / q.sum()
        policy = -target['advantage'] * (logp[target['selected']] - (q * logp).sum())
        kl = torch.xlogy(q, q).sum() - (q * logp).sum()
        losses.append(policy + kl_coeff * kl)
        kls.append(kl.detach());entropies.append(-(logp.exp() * logp).sum().detach())
    loss = torch.stack(losses).mean()
    return loss, {'score_centering/loss': loss.detach().item(),
                  'score_centering/kl': torch.stack(kls).mean().item(),
                  'score_centering/entropy': torch.stack(entropies).mean().item()}
