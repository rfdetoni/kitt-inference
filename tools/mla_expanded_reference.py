"""Independent F32 expanded-K/V Youtu calculation from dequantized GGUF.
Requires numpy and gguf 0.19.0. Takes raw prompt/teacher tokens from llama fixture.
"""
import argparse, json
from pathlib import Path
import numpy as np
from gguf import GGUFReader, dequantize

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("model");p.add_argument("fixture");p.add_argument("out")
a=p.parse_args()
fixture=json.loads(Path(a.fixture).read_text())
gguf=GGUFReader(a.model)
tensors={t.name:t for t in gguf.tensors}
def weight(n, rows=None):
    t=tensors[n]
    return np.asarray(dequantize(t.data if rows is None else t.data[rows],t.tensor_type),dtype=np.float32)
def rms(x,w): return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+np.float32(1e-6))*w
ids=[]; group=[]; position=[]; score_rows=[]
for i,c in enumerate(fixture["cases"]):
    n=len(c["prompt"]); toks=c["prompt"]+c["expected"][:-1]
    score_rows.extend(range(len(ids)+n-1,len(ids)+len(toks)))
    ids.extend(toks);group.extend([i]*len(toks));position.extend(range(len(toks)))
ids=np.array(ids); pos=np.array(position); group=np.array(group)
mask=(group[:,None]==group[None,:]) & (pos[:,None]>=pos[None,:])
freq=np.power(1600000., -2.*np.arange(32)/64.)
cs=np.cos(pos[:,None]*freq).astype(np.float32)[:,None,:]
sn=np.sin(pos[:,None]*freq).astype(np.float32)[:,None,:]
def rotate(x):
    result=np.empty_like(x)
    result[...,::2]=x[...,::2]*cs-x[...,1::2]*sn
    result[...,1::2]=x[...,::2]*sn+x[...,1::2]*cs
    return result
x=weight("token_embd.weight",ids)
for i in range(32):
    def w(s):return weight(f"blk.{i}.{s}.weight")
    n=rms(x,w("attn_norm"))
    q=(rms(n @ w("attn_q_a").T,w("attn_q_a_norm")) @ w("attn_q_b").T).reshape(-1,16,192)
    kv=n @ w("attn_kv_a_mqa").T
    latent=rms(kv[:,:512],w("attn_kv_a_norm"))
    # Explicit reconstructed K,V (not absorbed query or latent-value sum).
    key=np.einsum("tr,hrk->thk",latent,w("attn_k_b"),optimize=True)
    value=np.einsum("tr,hvr->thv",latent,w("attn_v_b"),optimize=True)
    qp=rotate(q[:,:,128:]); kp=rotate(kv[:,None,512:])
    score=(np.einsum("thk,shk->hts",q[:,:,:128],key,optimize=True)
           +np.einsum("thk,sk->hts",qp,kp[:,0,:],optimize=True))/np.float32(np.sqrt(192.))
    score=np.where(mask[None,:,:],score,-np.inf)
    score=np.exp(score-score.max(axis=-1,keepdims=True)); score/=score.sum(axis=-1,keepdims=True)
    att=np.einsum("hts,shv->thv",score,value,optimize=True).reshape(-1,2048)
    x=x+att @ w("attn_output").T
    n=rms(x,w("ffn_norm"))
    gate=n @ w("ffn_gate").T
    up=n @ w("ffn_up").T
    x=x+((gate/(1.+np.exp(-gate)))*up) @ w("ffn_down").T
    if i%8==7: print("layer",i+1,flush=True)
x=rms(x[score_rows],weight("output_norm.weight"))
output="output.weight" if "output.weight" in tensors else "token_embd.weight"
logits=np.empty((len(score_rows),128256),dtype=np.float32)
for start in range(0,128256,1024):
    end=min(128256,start+1024)
    logits[:,start:end]=x @ weight(output,slice(start,end)).T
out=[]; offset=0
for c in fixture["cases"]:
    rows=logits[offset:offset+len(c["expected"])]
    ids_out=[]; top=[]
    for l in rows:
        m=l.max();norm=m+np.log(np.exp(l-m).sum())
        idx=np.argsort(l)[-5:][::-1]
        ids_out.append(int(idx[0]));top.append([[int(j),float(l[j]-norm)] for j in idx])
    print(c["text"],ids_out,"llama",c["expected"],flush=True)
    # Keep teacher-forcing IDs fixed: they need not match this reference's greedy IDs.
    out.append({"text":c["text"],"prompt":c["prompt"],"teacher":c["expected"],"expected":ids_out,"top5":top})
    offset+=len(c["expected"])
Path(a.out).write_text(json.dumps({"checkpoint_sha256":fixture["checkpoint_sha256"],"reference":"independent NumPy expanded-KV graph, F32 dequantized weights and activations, gguf 0.19.0; teacher tokens fixed to llama.cpp fixture", "cases":out},ensure_ascii=False,indent=2)+"\n")
