"""Evaluation of the six released GRU classifiers. No prediction targets are inputs."""
import numpy as np

def _parameters(model,prefix):
    return {k[len(prefix)+1:]:model[k] for k in model if k.startswith(prefix+'_')}

def infer(model,states,paths,prefix):
    """Evaluate all paths per starting state with NumPy. Columns follow paths."""
    w=_parameters(model,prefix)
    x=((states.astype(np.float64)-w['mu'])/w['sd']).astype(np.float32)
    if x.ndim!=2 or x.shape[1]!=29 or not np.isfinite(x).all():
        raise ValueError('Bad normalized starting state')
    start=np.tanh(x@w['initial.weight'].T+w['initial.bias'])
    token=w['embedding.weight'][:3]@w['recurrent.weight_ih_l0'].T+w['recurrent.bias_ih_l0']
    def sigmoid(z):
        return 1/(1+np.exp(-z))
    # A prefix and all its extensions share the same recurrent state.
    cache={'':start}
    def hidden(path):
        if path not in cache:
            h=hidden(path[:-1])
            r,z,n=np.split(h@w['recurrent.weight_hh_l0'].T+w['recurrent.bias_hh_l0'],3,axis=1)
            ir,iz,inn=np.split(token['ABC'.index(path[-1])],3)
            candidate=np.tanh(inn+sigmoid(ir+r)*n)
            cache[path]=candidate+sigmoid(iz+z)*(h-candidate)
        return cache[path]
    logits=np.stack([(hidden(p)@w['risk.weight'].T+w['risk.bias']).ravel() for p in paths],axis=1)
    return sigmoid(logits.astype(np.float64) if prefix=='DIRECT_REFIT' else logits).astype(np.float64)

def cuda_infer(model,states,paths,prefix,*,development=False):
    """Replay the original batch geometry and arithmetic on compatible CUDA systems."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA explicitly requested but unavailable')
    if len(states)%100:
        raise ValueError("CUDA replay requires complete test blocks")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    w={k:torch.from_numpy(v).to('cuda') for k,v in _parameters(model,prefix).items()}
    with torch.inference_mode():
        gru=torch.nn.GRU(8,64,batch_first=True,device='cuda')
        gru.load_state_dict({k[10:]:v for k,v in w.items() if k.startswith("recurrent.")})
        gru.eval()
        seq=torch.tensor([['ABC '.index(c) for c in p.ljust(5)] for p in paths],device='cuda').repeat_interleave(100,dim=0)
        lens=torch.tensor([len(p) for p in paths],device='cuda').repeat_interleave(100)
        ind=torch.arange(len(seq),device='cuda')
        embed=torch.nn.functional.embedding(seq,w['embedding.weight'],padding_idx=3)
        if development and prefix=="DIRECT_REFIT":
            # The original development call evaluated 20,000 rows in two tiles.
            x=torch.as_tensor(states,dtype=torch.float64,device='cuda')
            x=((x-w['mu'])/w['sd']).float().view(-1,100,29)
            tiled=x[:,None,:,:].expand(-1,len(paths),-1,-1).reshape(-1,29)
            idx=torch.arange(len(tiled),device='cuda')%len(seq)
            result=[]
            for tile,ii in zip(tiled.split(16384),idx.split(16384),strict=True):
                h=torch.nn.functional.linear(tile,w['initial.weight'],w['initial.bias']).tanh()
                all_h,_=gru(embed[ii],h.unsqueeze(0))
                last=all_h[torch.arange(len(tile),device='cuda'),lens[ii]-1]
                logit=torch.nn.functional.linear(last,w['risk.weight'],w['risk.bias']).flatten()
                result.append(logit.double().sigmoid())
            return torch.cat(result).reshape(-1,len(paths),100).transpose(1,2).reshape(-1,len(paths)).cpu().numpy()
        pred=[]
        for start in range(0,len(states),100):
            x=torch.as_tensor(states[start:start+100],dtype=torch.float64,device='cuda')
            x=((x-w['mu'])/w['sd']).float().repeat(len(paths),1)
            h=torch.nn.functional.linear(x,w['initial.weight'],w['initial.bias']).tanh()
            all_h,_=gru(embed,h.unsqueeze(0))
            logit=torch.nn.functional.linear(all_h[ind,lens-1],w['risk.weight'],w['risk.bias']).flatten()
            prob=(logit.double() if prefix=='DIRECT_REFIT' else logit).sigmoid()
            pred.append(prob.view(len(paths),100).T.double().cpu().numpy())
    return np.concatenate(pred)

def cuda_development(model,states,paths,prefix):
    return cuda_infer(model,states,paths,prefix,development=True)
