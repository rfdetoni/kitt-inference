"""Pinned Ouro Q4_K_M independent NumPy graph, not a KITT/llama.cpp binding.
Usage: OPENBLAS_NUM_THREADS=2 python generate_ouro_real_reference.py GGUF OUT.json
"""
import hashlib, json, math, struct, sys
from pathlib import Path
import numpy as np

SHA = '5151e6a6c398e661f67f254be725700c27242461533ba4d8e4d13e33784fc3fe'
path, out = map(Path, sys.argv[1:3])
with path.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest() == SHA
    f.seek(0)
    assert f.read(4) == b'GGUF' and struct.unpack('<I',f.read(4))[0] == 3
    nt,nm = struct.unpack('<QQ',f.read(16))
    def u(n=8): return int.from_bytes(f.read(n),'little')
    def s(): return f.read(u()).decode('utf8')
    def v(t):
        if t==8:return s()
        if t==9:
            tt=u(4);return [v(tt) for _ in range(u())]
        fmt='<'+['B','b','H','h','I','i','f','?','x','x','Q','q','d'][t]
        return struct.unpack(fmt,f.read(struct.calcsize(fmt)))[0]
    meta={s():v(u(4)) for _ in range(nm)}
    tensors={}
    for _ in range(nt):
        name=s(); dims=tuple(u() for _ in range(u(4))); typ=u(4); offset=u()
        tensors[name]=(dims,typ,offset)
    alignment=meta.get('general.alignment',32)
    data=math.ceil(f.tell()/alignment)*alignment
assert meta['general.architecture']=='ouro' and meta['ouro.num_loops']==4 and meta['ouro.block_count']==24
assert not meta['ouro.skip_loop_final_norm']
N,H,D=2048,16,128
EPS=np.float32(meta['ouro.attention.layer_norm_rms_epsilon'])

def f16(b):return b.copy().view('<f2').reshape(-1,1).astype(np.float32)
def dequant(b,t):
    vals=np.empty((len(b),256),np.float32)
    if t==12:
        d,dm=f16(b[:,0:2]),f16(b[:,2:4]);sm=b[:,4:16];q=b[:,16:]
        for j in range(8):
            if j<4:s=sm[:,j]&63;mi=sm[:,j+4]&63
            else:s=(sm[:,j+4]&15)|((sm[:,j-4]>>6)<<4);mi=(sm[:,j+4]>>4)|((sm[:,j]>>6)<<4)
            qu=q[:,(j//2)*32:(j//2+1)*32]
            qu=(qu>>4) if j%2 else (qu&15)
            vals[:,j*32:(j+1)*32]=d*s[:,None]*qu-dm*mi[:,None]
    elif t==14:
        d=f16(b[:,208:210]);sc=b[:,192:208].view(np.int8)
        for n in range(2):
            ql=b[:,n*64:(n+1)*64];qh=b[:,128+n*32:160+n*32]
            qs=[(ql[:,:32]&15)|((qh&3)<<4),(ql[:,32:]&15)|(((qh>>2)&3)<<4),(ql[:,:32]>>4)|(((qh>>4)&3)<<4),(ql[:,32:]>>4)|(((qh>>6)&3)<<4)]
            for j,q in enumerate(qs):
                scale=np.repeat(sc[:,n*8+j*2:n*8+j*2+2],16,axis=1)
                vals[:,n*128+j*32:n*128+(j+1)*32]=d*scale*(q.astype(np.float32)-32)
    else:raise ValueError(t)
    return vals

def vector(name):
    dims,t,o=tensors[name];assert t==0 and len(dims)==1
    return np.memmap(path,'<f4','r',offset=data+o,shape=dims)
def matrix(name,start,end):
    (cols,rows),t,o=tensors[name]
    if t==0:return np.memmap(path,'<f4','r',offset=data+o+start*cols*4,shape=(end-start,cols))
    bs={12:144,14:210}[t];assert cols%256==0;bpr=cols//256
    b=np.memmap(path,np.uint8,'r',offset=data+o+start*bpr*bs,shape=((end-start)*bpr,bs))
    return dequant(b,t).reshape(end-start,cols)
def mat(x,name):
    cols,rows=tensors[name][0];assert x.shape[-1]==cols
    outputs=np.empty((*x.shape[:-1],rows),np.float32)
    xf=x.reshape(-1,cols);of=outputs.reshape(-1,rows)
    for start in range(0,rows,1024):
        end=min(start+1024,rows);of[:,start:end]=xf@matrix(name,start,end).T
    return outputs
def rms(x,w):return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True,dtype=np.float32)+EPS)*w
prompts=[('2 + 2 =',[34,1232,216,34,446,216]),('The capital of France is',[504,3575,282,4649,314,7042])]
T=len(prompts[0][1]);B=len(prompts)
freq=1_000_000.0**(-2*np.arange(D//2,dtype=np.float64)/D)
angles=np.arange(T)[:,None]*freq[None,:]
cos=np.cos(angles).astype(np.float32)[None,:,None,:];sin=np.sin(angles).astype(np.float32)[None,:,None,:]
def rope(z):
    z=z.reshape(B,T,H,D//2,2);a=z[...,0];b=z[...,1]
    return np.stack((a*cos-b*sin,a*sin+b*cos),axis=-1).reshape(B,T,H,D)
x=np.stack([np.stack([matrix('token_embd.weight',i,i+1)[0] for i in ids]) for _,ids in prompts])
final=vector('output_norm.weight'); mask=np.triu(np.ones((T,T),dtype=bool),k=1)
for loop in range(4):
    for layer in range(24):
        p=f'blk.{layer}.'
        h=rms(x,vector(p+'attn_norm.weight'));q=rope(mat(h,p+'attn_q.weight'));k=rope(mat(h,p+'attn_k.weight'));v=mat(h,p+'attn_v.weight').reshape(B,T,H,D)
        a=np.einsum('bthd,bshd->bhts',q,k)*np.float32(1/math.sqrt(D));a=np.where(mask[None,None,:,:],-np.inf,a)
        a=np.exp(a-np.max(a,axis=-1,keepdims=True));a/=np.sum(a,axis=-1,keepdims=True)
        o=np.einsum('bhts,bshd->bthd',a,v).reshape(B,T,N)
        x=x+rms(mat(o,p+'attn_output.weight'),vector(p+'post_attention_norm.weight'))
        h=rms(x,vector(p+'ffn_norm.weight'));g=mat(h,p+'ffn_gate.weight');up=mat(h,p+'ffn_up.weight')
        x=x+rms(mat((g/(1+np.exp(-g)))*up,p+'ffn_down.weight'),vector(p+'post_ffw_norm.weight'))
        assert np.all(np.isfinite(x))
    x=rms(x,final);print(f'loop {loop+1}/4',flush=True)
logits=mat(x,'output.weight');cases=[]
for b,(text,ids) in enumerate(prompts):
    steps=[]
    for pos in [-2,-1]:
        ls=logits[b,pos];logp=ls-(np.max(ls)+np.log(np.sum(np.exp(ls-np.max(ls)))))
        top=np.argsort(ls)[-5:][::-1]
        steps.append({'argmax':int(top[0]),'top5':[[int(i),float(logp[i])] for i in top]})
    assert steps[0]['argmax']==ids[-1]
    cases.append({'text':text,'prompt':ids[:-1],'continuation':[step['argmax'] for step in steps],'steps':steps})
out.write_text(json.dumps({'model_sha256':SHA,'loop_count':4,'cases':cases},indent=2)+'\n')
