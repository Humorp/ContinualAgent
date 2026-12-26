"""Shared frozen-prefix cache, isolated LoRA fits, and read-only rollout evaluation."""
from design import *
import argparse,time,math,os,gc
import torch
from collections import OrderedDict

def log(*args):
    print(time.strftime('%H:%M:%S'),*args,flush=True)

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False),encoding='utf8')
    tmp.replace(path)

class Stack:
    def __init__(self,model):
        from qwen38_qlora_core import load_model
        self.tok,self.net,self.digits=load_model(model,PARENT,train=True)
        self.base=self.net.get_base_model()
        self.body=self.base.model
        self.params={k:p for k,p in self.net.named_parameters() if p.requires_grad}
        assert sum(p.numel() for p in self.params.values())==942080
        assert all('lora_' in k and int(k.split('layers.')[1].split('.')[0])>=47 for k in self.params)
        self.initial=self.snapshot()
        self.cache=OrderedDict()
        self.hits=self.misses=0
        self.lower=list(self.body.layers[:47])
        class Pass(torch.nn.Module):
            def forward(self,x,**kwargs):
                return x
        self.noop=Pass()
        self.bypass=False
        self.head=self.base.lm_head
        W=self.head._hf_hook.weights_map['weight'] if self.head.weight.device.type=='meta' else self.head.weight
        assert self.head.bias is None
        self.out=W[self.digits].contiguous().to('cuda')
        assert self.body.config.attention_dropout==0
    def snapshot(self):
        return {k:p.detach().cpu().clone() for k,p in self.params.items()}
    @torch.no_grad()
    def restore(self,state):
        assert self.params.keys()==state.keys()
        for k,p in self.params.items():
            p.copy_(state[k])
            p.grad=None
    def switch(self,bypass):
        if self.bypass!=bypass:
            for i,m in enumerate(self.lower):
                self.body.layers[i]=self.noop if bypass else m
            self.bypass=bypass
    def scores(self,prompt):
        from qwen38_qlora_core import prompt_ids
        if prompt in self.cache:
            self.hits+=1
            self.cache.move_to_end(prompt)
            self.switch(True)
            h=self.body(inputs_embeds=self.cache[prompt].to('cuda'),use_cache=False).last_hidden_state
        else:
            self.misses+=1
            self.switch(False)
            def capture(m,args):
                self.cache[prompt]=args[0].detach().cpu().clone()
            handle=self.body.layers[47].register_forward_pre_hook(capture)
            try:
                h=self.body(input_ids=prompt_ids(self.tok,prompt),use_cache=False).last_hidden_state
            finally:
                handle.remove()
            if len(self.cache)>1300:
                self.cache.popitem(last=False)
        return torch.nn.functional.linear(h[0,-1].to(self.out.dtype),self.out).float()
    def verify(self,prompt):
        self.net.train()
        a=self.scores(prompt)
        a[0].backward()
        g={k:p.grad.detach().cpu().clone() for k,p in self.params.items()}
        self.net.zero_grad(set_to_none=True)
        b=self.scores(prompt)
        b[0].backward()
        diff=max((g[k]-p.grad.detach().cpu()).abs().max().item() for k,p in self.params.items())
        assert torch.equal(a,b) and diff==0 and any(v.abs().max()>0 for v in g.values()),(a,b,diff)
        self.net.zero_grad(set_to_none=True)
        log('Frozen activation reuse verified, max score/gradient difference',0,diff)
    def fit(self,meta,cfg):
        from safetensors.torch import save_file
        name=meta['name']
        out=TRIAL/'fits'/name
        path=out/'adapter_model.safetensors'
        if (out/'metrics.json').exists():
            assert sha(path)==read(out/'metrics.json')['sha256']
            return
        torch.manual_seed(meta['seed'])
        self.restore(self.initial)
        self.net.train()
        opt=torch.optim.AdamW(self.params.values(),lr=cfg['lr'])
        batch=read(TRIAL/'inputs'/(name+'.json'))
        start=time.time()
        losses=[]
        ck=out/'resume.pt'
        out.mkdir(parents=True,exist_ok=True)
        if ck.exists():
            state=torch.load(ck,map_location='cpu',weights_only=True)
            self.restore(state['weights'])
            opt.load_state_dict(state['optimizer'])
            losses=state['losses']
        for i in range(len(losses),len(batch)):
            row=batch[i]
            z=self.scores(row['prompt'])
            loss=-z.log_softmax(0)[int(row['completion'])-1]
            (loss/4).backward()
            losses.append(loss.item())
            if (i+1)%4==0:
                torch.nn.utils.clip_grad_norm_(self.params.values(),1.,error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
                log(name,'step',(i+1)//4,'loss',round(sum(losses[-4:])/4,5),'elapsed',round(time.time()-start))
                if (i+1)%16==0:
                    torch.save(dict(weights=self.snapshot(),optimizer=opt.state_dict(),losses=losses),ck.with_suffix('.tmp'))
                    ck.with_suffix('.tmp').replace(ck)
        final=self.snapshot()
        norm=math.sqrt(sum((final[k]-self.initial[k]).float().square().sum().item() for k in final))
        assert math.isfinite(norm) and norm>0 and len(losses)==96
        weights={k.replace('.default.','.'):v for k,v in final.items()}
        assert set(weights)==set(load_file(str(PARENT/path.name)))
        save_file(weights,str(path),metadata={'format':'pt'})
        save(out/'adapter_config.json',read(PARENT/'adapter_config.json'))
        save(out/'metrics.json',dict(**meta,updates=len(losses)//4,losses=losses,delta_norm=norm,
             sha256=sha(path),parent=cfg['parent'],input_sha256=cfg['files'][name+'.json'],cache_hits=self.hits,cache_misses=self.misses))
        log('completed fit',name,norm)
    @torch.no_grad()
    def evaluate(self,name):
        out=TRIAL/'eval'/name
        out.mkdir(parents=True,exist_ok=True)
        if name=='parent':
            self.restore(self.initial)
        else:
            d=TRIAL/'fits'/name
            saved=load_file(str(d/'adapter_model.safetensors'))
            self.restore({k:saved[k.replace('.default.','.')] for k in self.params})
        self.net.eval()
        panel=read(TRIAL/'inputs'/'panel.json')
        for i,entry in enumerate(panel):
            fp=out/f'{i:03d}.json'
            if fp.exists():
                continue
            env=ServiceStream().start(entry)
            z=[]
            while not env.done:
                x=self.scores(numbered_action_prompt(observe(env),ACTIONS))
                z.append(x.tolist())
                env.step(ACTIONS[x.argmax().item()])
            result=score(env) if entry['regime']=='reconcile_v2' else dict(success=env.success,calls=env.steps)
            save(fp,dict(i=i,name=name,task=entry['task_id'],phase=entry['phase'],scores=z,
                         actions=[e['action'] for e in env.events],**result))
            if i%5==4 or i==42:
                log('evaluation',name,i+1,'of',len(panel),'hits',self.hits,'misses',self.misses)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,required=True)
    model=p.parse_args().model
    if not (PARENT/'adapter_model.safetensors').is_file():
        p.error('GPU fitting requires the original parent adapter under adapters/parent/')
    cfg=plan()
    assert sha(model/'config.json')==read(ROOT/'data'/'backbone.json')['files']['config.json']
    log('loading',model.name)
    import torch
    from safetensors.torch import load_file
    torch.manual_seed(17)
    net=Stack(model)
    log('backbone loaded')
    net.verify(read(TRIAL/'inputs'/(cfg['fits'][0]['name']+'.json'))[0]['prompt'])
    for spec in cfg['fits']:
        net.fit(spec,cfg)
    net.cache.clear()
    gc.collect()
    torch.cuda.empty_cache()
    for name in ['parent']+[x['name'] for x in cfg['fits']]:
        net.evaluate(name)
    log('all stages complete')
