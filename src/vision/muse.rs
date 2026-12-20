//! Muse Glimmer 1.5 perception transformer. Raster storage with groups of
//! windows, two temporal patch kernels, independent width/height rotations,
//! and channel-major pixel shuffle. Matmuls use the existing vision backend.
use super::{VisionProjector, PreprocessedImage, FfnKind, activate, layer_norm_all, matmul, attention, resize_bilinear_f32};
use crate::weights::Tensor;
use anyhow::{Context, ensure};
use rayon::prelude::*;

pub fn grid_size(w: usize, h: usize, align: usize, cap: usize) -> (usize, usize) {
    let (w,h)=(w.max(1) as f64,h.max(1) as f64);
    let ratio = h/w;
    let (mut x, mut y) = (w/align as f64,h/align as f64);
    if x*y > cap as f64 { x = (cap as f64/ratio).sqrt(); y=x*ratio; }
    let mut best = None;
    for ny in [y.floor(),y.ceil()] { for nx in [x.floor(),x.ceil()] {
        let (nx,ny) = (nx as usize,ny as usize);
        if nx==0 || ny==0 || nx.saturating_mul(ny)>cap { continue; }
        let d=(ny as f64/nx as f64-ratio).abs();
        if best.is_none_or(|(bx,by,bd)| d<bd || (d==bd && nx*ny>bx*by)) { best=Some((nx,ny,d)); }
    }}
    let (x,y,_) = best.unwrap_or_else(|| {
        let x=(x.round() as usize).clamp(1,cap);
        let y=(y.round() as usize).clamp(1,(cap/x).max(1));
        (x,y,0.0)
    });
    (x*align,y*align)
}

// Vision uses adjacent pairs (GGML normal RoPE), not text's NeoX pairing.
fn rope_half(x:&mut [f32],pos:usize,base:f32){
    let d=x.len() as f32;
    for (i,pair) in x.chunks_exact_mut(2).enumerate(){
        let (s,c)=(pos as f32*base.powf(-2.*i as f32/d)).sin_cos();
        let (a,b)=(pair[0],pair[1]);pair[0]=a*c-b*s;pair[1]=a*s+b*c;
    }
}

fn linear(p: &VisionProjector, name: &str, x: &[f32], rows: usize, out: usize, bias: bool) -> anyhow::Result<Vec<f32>> {
    let t = p.model.tensor(&format!("{name}.weight"))?;
    ensure!(x.len()==rows*t.cols && t.rows==out, "{name}: incompatible projection");
    let mut dst=vec![0.0;rows*out];
    matmul(&t,x,rows,&mut dst);
    if bias {
        let b=p.model.to_f32(&format!("{name}.bias"))?;
        ensure!(b.len()==out,"{name}: incompatible bias");
        dst.par_chunks_mut(out).for_each(|r| for (v,b) in r.iter_mut().zip(&b) {*v+=b;});
    }
    Ok(dst)
}
fn norm(p:&VisionProjector,name:&str,x:&[f32])->anyhow::Result<Vec<f32>>{
    let c=p.cfg();
    let w=p.model.to_f32(&format!("{name}.weight"))?;
    let b=p.model.to_f32(&format!("{name}.bias"))?;
    ensure!(w.len()==c.n_embd && b.len()==c.n_embd,"{name}: incompatible normalization");
    Ok(layer_norm_all(x,c.n_embd,&w,&b,c.eps))
}
fn patch(t:&Tensor<'_>, x:&[f32], count:usize, e:usize)->anyhow::Result<Vec<f32>>{
    ensure!(t.rows==e && x.len()==count*t.cols,"Muse patch tensor dimensions");
    let mut out=vec![0.;count*e];
    matmul(t,x,count,&mut out);
    Ok(out)
}

pub(super) fn encode(p:&VisionProjector,a:&PreprocessedImage,b:&PreprocessedImage,pool:usize)->anyhow::Result<Vec<Vec<f32>>>{
    let c=p.cfg(); let (e,ps,m,hd)=(c.n_embd,c.patch_size,c.n_merge,c.d_head);
    ensure!(a.width==b.width && a.height==b.height && a.width%(ps*m*pool)==0 && a.height%(ps*m*pool)==0,"Muse frame alignment");
    let (nx,ny)=(a.width/ps,a.height/ps); let n=nx*ny;
    ensure!(n>0 && a.rgb.len()==3*a.width*a.height && b.rgb.len()==a.rgb.len(),"invalid Muse RGB");
    let pa=3*ps*ps;
    let gather=|im:&PreprocessedImage| -> Vec<f32> {
        (0..n).into_par_iter().flat_map_iter(|i| {
            let (ox,oy)=(i%nx*ps,i/nx*ps);
            (0..pa).map(move |j| im.rgb[((oy+(j/ps)%ps)*im.width+ox+j%ps)*3+j/(ps*ps)])
        }).collect()
    };
    let mut x=patch(&p.model.tensor_as("v.patch_embd.weight",Some(pa))?,&gather(a),n,e)?;
    let z=patch(&p.model.tensor_as("v.patch_embd.weight.1",Some(pa))?,&gather(b),n,e)?;
    for (v,z) in x.iter_mut().zip(z) {*v+=z;}
    let pos=p.model.to_f32("v.position_embd.weight")?;
    let side=((pos.len()/e) as f64).sqrt() as usize;
    ensure!(side>0 && side*side*e==pos.len(),"Muse position grid not square");
    // 1.5 uses conventional width then height, unlike the 1.0 projector.
    let pos=resize_bilinear_f32(&pos,e,side,side,nx,ny);
    for (v,z) in x.iter_mut().zip(pos) {*v+=z;}
    let mut order=Vec::with_capacity(n); let mut windows=vec![];
    for y in (0..ny).step_by(side) {for w in (0..nx).step_by(side){
        let start=order.len();
        for yy in y..(y+side).min(ny) {for xx in w..(w+side).min(nx){order.push(yy*nx+xx);}}
        windows.push(start..order.len());
    }}
    let x0=norm(p,"v.pre_ln",&x)?;
    let mut x:Vec<f32>=order.iter().flat_map(|&i|x0[i*e..(i+1)*e].iter().copied()).collect();
    let scale=1./(hd as f32).sqrt();
    for il in 0..c.n_layer {
        let base=format!("v.blk.{il}");
        let h=norm(p,&format!("{base}.ln1"),&x)?;
        let mut q=linear(p,&format!("{base}.attn_q"),&h,n,e,true)?;
        let mut k=linear(p,&format!("{base}.attn_k"),&h,n,e,true)?;
        let v=linear(p,&format!("{base}.attn_v"),&h,n,e,true)?;
        for arr in [&mut q,&mut k] {
            arr.par_chunks_mut(e).zip(&order).for_each(|(r,&i)| {
                for h in r.chunks_exact_mut(hd){
                    let (a,b)=h.split_at_mut(hd/2);
                    rope_half(a,i%nx+1,c.rope_theta);
                    rope_half(b,i/nx+1,c.rope_theta);
                }
            });
        }
        let av=if (il+1)%4==0 || il+1==c.n_layer {
            attention(&q,&k,&v,n,c.n_head,hd,scale)
        }else{
            let mut dst=Vec::with_capacity(n*e);
            for w in &windows {
                let r=w.start*e..w.end*e;
                dst.extend(attention(&q[r.clone()],&k[r.clone()],&v[r],w.len(),c.n_head,hd,scale));
            }
            dst
        };
        let o=linear(p,&format!("{base}.attn_out"),&av,n,e,true)?;
        for (a,b) in x.iter_mut().zip(o){*a+=b;}
        let h=norm(p,&format!("{base}.ln2"),&x)?;
        let mut up=linear(p,&format!("{base}.ffn_up"),&h,n,c.n_ff,true)?;
        up.par_iter_mut().for_each(|v|*v=activate(FfnKind::GeluErf,*v));
        let o=linear(p,&format!("{base}.ffn_down"),&up,n,e,true)?;
        for (a,b) in x.iter_mut().zip(o){*a+=b;}
    }
    let x=norm(p,"v.post_ln",&x)?;
    let mut raster=vec![0.;x.len()];
    for (i,&j) in order.iter().enumerate(){raster[j*e..(j+1)*e].copy_from_slice(&x[i*e..(i+1)*e]);}
    let (mx,my)=(nx/(m*pool),ny/(m*pool));
    let rows=mx*my;
    let mut shuffled=vec![0.;rows*e*m*m];
    shuffled.par_chunks_mut(e*m*m).enumerate().for_each(|(i,dst)| {
        let (ox,oy)=(i%mx*m*pool,i/mx*m*pool);
        for ry in 0..m {for rx in 0..m {for dy in 0..pool {for dx in 0..pool {
            let a=((oy+ry*pool+dy)*nx+ox+rx*pool+dx)*e;
            for ch in 0..e {dst[ch*m*m+ry*m+rx]+=raster[a+ch]/(pool*pool) as f32;}
        }}}}
    });
    let hidden=p.model.tensor("mm.0.weight")?.rows;
    let mut x=linear(p,"mm.0",&shuffled,rows,hidden,false)?;
    x.par_iter_mut().for_each(|v|*v=activate(FfnKind::GeluErf,*v));
    let hidden=p.model.tensor("mm.1.weight")?.rows;
    let mut x=linear(p,"mm.1",&x,rows,hidden,false)?;
    x.par_iter_mut().for_each(|v|*v=activate(FfnKind::GeluErf,*v));
    let x=linear(p,"mm.2",&x,rows,c.projection_dim,false).context("Muse vision projection")?;
    Ok(x.chunks_exact(c.projection_dim).map(<[f32]>::to_vec).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn grid_preserves_alignment_and_cap() {
        for (w,h) in [(1000,500),(100,100),(1,100000),(100000,1)] {
            let (x,y)=grid_size(w,h,28,1024);
            assert!(x>0&&y>0&&x%28==0&&y%28==0&&x/28*(y/28)<=1024);
        }
        assert_eq!(grid_size(896,896,28,1024),(896,896));
    }
}
