//! Optional pinned staging for immutable XKV export rows.
use super::Gpu;
use crate::backend::{Buf, XkvReadback};
use anyhow::ensure;
use cudarc::driver::{CudaEvent, CudaStream, PinnedHostSlice, result, sys};
use std::sync::Arc;

struct PairReadback {
    forward: Arc<CudaStream>,
    copy: Arc<CudaStream>,
    done: CudaEvent,
    data: PinnedHostSlice<u8>,
    tensor_bytes: usize,
}

pub(super) fn readback(g: &Gpu, tensor_bytes: usize) -> anyhow::Result<Option<Box<dyn XkvReadback>>> {
    if !(64 << 10..=8 << 20).contains(&tensor_bytes) {
        return Ok(None);
    }
    let bytes = tensor_bytes * 2;
    // Optional page locking; ordinary synchronous readback remains available.
    let Ok(mut data) = (unsafe { g.ctx.alloc_pinned_with_flags::<u8>(bytes, 0) }) else {
        return Ok(None);
    };
    // SAFETY: CUDA allocated the entire range; initialize it before making
    // a Rust slice and do so before any DMA can reference it.
    unsafe { data.as_mut_ptr()?.write_bytes(0, bytes) };
    let copy = g.stream.fork()?;
    let done = g.ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC))?;
    Ok(Some(Box::new(PairReadback { forward: g.stream.clone(), copy, done, data, tensor_bytes })))
}

impl XkvReadback for PairReadback {
    fn read_pair(&mut self, k: &Buf, v: &Buf) -> anyhow::Result<(&[u8], &[u8])> {
        let n = self.tensor_bytes;
        ensure!(n <= k.len() && n <= v.len(), "XKV readback exceeds device tensor");
        self.copy.join(&self.forward)?;
        let (key, value) = self.data.as_mut_slice()?.split_at_mut(n);
        // SAFETY: each checked device slice belongs to the caller's CUDA
        // backend and outlives the calls. Destinations are disjoint pinned u8
        // storage. Neither is touched or released before completion below.
        let submitted = unsafe {
            result::memcpy_dtoh_async(key, k.addr(), self.copy.cu_stream()).and_then(|()|
                result::memcpy_dtoh_async(value, v.addr(), self.copy.cu_stream()))
        };
        if let Err(error) = submitted.and_then(|()| self.done.record(&self.copy)) {
            // The first copy can be in flight even if the second one failed.
            self.copy.synchronize()?;
            return Err(error.into());
        }
        if let Err(error) = self.done.synchronize() {
            self.copy.synchronize()?;
            return Err(error.into());
        }
        Ok(self.data.as_slice()?.split_at(n))
    }
}

#[cfg(test)]
mod tests {
    use crate::backend;
    #[test]
    #[ignore = "requires physical CUDA and the pinned host allocator"]
    fn cuda_xkv_pinned_readback_reuses_storage_and_preserves_bytes() {
        const N: usize = 128 << 10;
        let g = backend::open(Some("cuda"), 0).unwrap();
        let k = g.alloc(N).unwrap();
        let v = g.alloc(N).unwrap();
        let mut transfer = g.xkv_readback(N).unwrap().expect("pinned readback unavailable");
        for n in [7u8, 29] {
            let data: Vec<u8> = (0..N).map(|i| (i as u8).wrapping_mul(n)).collect();
            let other: Vec<u8> = data.iter().map(|b| !b).collect();
            g.htod(&data, &k, 0).unwrap();
            g.htod(&other, &v, 0).unwrap();
            let (key, value) = transfer.read_pair(&k, &v).unwrap();
            assert_eq!(key, data.as_slice());
            assert_eq!(value, other.as_slice());
        }
    }
}
