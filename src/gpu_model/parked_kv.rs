//! Host-only immutable KV blocks for parked histories. GPU slots remain
//! contiguous; disk/handoff encodings still see a flat byte sequence.

use std::{collections::HashSet, mem::size_of, sync::Arc};

const BLOCK_BYTES: usize = 256 << 10;

#[derive(Clone)]
struct Block {
    bytes: Arc<[u8]>,
    crc: u32,
}

/// New snapshots are one flat allocation. Promote only matching blocks, so
/// unrelated chats and short prefixes keep the original single-copy path.
#[derive(Clone)]
pub(super) struct KvCopy {
    blocks: Vec<Block>,
    tail: Vec<u8>,
}

impl From<Vec<u8>> for KvCopy {
    fn from(tail: Vec<u8>) -> Self {
        Self {
            blocks: Vec::new(),
            tail,
        }
    }
}

impl KvCopy {
    pub(super) fn len(&self) -> usize {
        self.blocks.len() * BLOCK_BYTES + self.tail.len()
    }

    pub(super) fn chunks(&self) -> impl Iterator<Item = &[u8]> {
        self.blocks
            .iter()
            .map(|b| b.bytes.as_ref())
            .chain([self.tail.as_slice()])
            .filter(|d| !d.is_empty())
    }

    pub(super) fn prefix(&self, len: usize) -> Self {
        let shared = (len / BLOCK_BYTES).min(self.blocks.len());
        let need = len - shared * BLOCK_BYTES;
        let mut tail = Vec::with_capacity(need);
        if need > 0 {
            for block in self.chunks().skip(shared) {
                let take = (need - tail.len()).min(block.len());
                tail.extend_from_slice(&block[..take]);
                if tail.len() == need {
                    break;
                }
            }
        }
        Self {
            blocks: self.blocks[..shared].to_vec(),
            tail,
        }
    }

    fn block(&self, i: usize) -> (&[u8], Option<u32>) {
        if let Some(block) = self.blocks.get(i) {
            return (&block.bytes, Some(block.crc));
        }
        let at = (i - self.blocks.len()) * BLOCK_BYTES;
        (&self.tail[at..at + BLOCK_BYTES], None)
    }

    fn promote(&mut self, blocks: usize) {
        let bytes = blocks.saturating_sub(self.blocks.len()) * BLOCK_BYTES;
        if bytes == 0 {
            return;
        }
        let tail = self.tail.split_off(bytes);
        self.blocks
            .extend(self.tail.chunks_exact(BLOCK_BYTES).map(|bytes| Block {
                bytes: Arc::from(bytes),
                crc: crc32fast::hash(bytes),
            }));
        self.tail = tail;
    }

    /// The caller first checks exact token prefix, owner, and buffer layout.
    /// CRC cheaply screens changes; byte equality (not a hash) authorizes
    /// sharing. Stop at the first divergent block, even if later bytes match.
    pub(super) fn share_prefix(&mut self, old: &mut Self, bytes: usize) -> usize {
        let max = bytes.min(self.len()).min(old.len()) / BLOCK_BYTES;
        let count = (0..max)
            .take_while(|&i| {
                if let (Some(a), Some(b)) = (self.blocks.get(i), old.blocks.get(i))
                    && Arc::ptr_eq(&a.bytes, &b.bytes)
                {
                    return true;
                }
                let (a, ca) = self.block(i);
                let (b, cb) = old.block(i);
                ca.unwrap_or_else(|| crc32fast::hash(a)) == cb.unwrap_or_else(|| crc32fast::hash(b))
                    && a == b
            })
            .count();
        if count == 0 {
            return 0;
        }
        old.promote(count);
        let bytes = count.saturating_sub(self.blocks.len()) * BLOCK_BYTES;
        if bytes > 0 {
            self.tail = self.tail.split_off(bytes);
        }
        for (i, block) in old.blocks[..count].iter().enumerate() {
            if i < self.blocks.len() {
                self.blocks[i] = block.clone();
            } else {
                self.blocks.push(block.clone());
            }
        }
        count * BLOCK_BYTES
    }

    /// Account for retained allocations, not each snapshot's logical bytes.
    /// The Arc pointer is used only to count storage, never to identify data.
    pub(super) fn memory_bytes(&self, seen: &mut HashSet<*const [u8]>) -> usize {
        self.tail
            .capacity()
            .saturating_add(self.blocks.capacity().saturating_mul(size_of::<Block>()))
            .saturating_add(
                self.blocks
                    .iter()
                    .filter(|b| seen.insert(Arc::as_ptr(&b.bytes)))
                    .map(|b| b.bytes.len() + 2 * size_of::<usize>())
                    .sum::<usize>(),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flatten(copy: &KvCopy) -> Vec<u8> {
        copy.chunks().flatten().copied().collect()
    }

    #[test]
    fn exact_prefix_shares_reads_and_partial_prefix_is_stable() {
        let prefix = vec![42; 3 * BLOCK_BYTES];
        let (mut left, mut right) = (prefix.clone(), prefix);
        left.extend([2; 64]);
        right.extend([3; 128]);
        let (mut a, mut b) = (KvCopy::from(left.clone()), KvCopy::from(right.clone()));
        assert_eq!(
            b.share_prefix(&mut a, 3 * BLOCK_BYTES + 32),
            3 * BLOCK_BYTES
        );
        assert_eq!(flatten(&a), left);
        assert_eq!(flatten(&b), right);
        assert_eq!(
            flatten(&b.prefix(2 * BLOCK_BYTES + 7)),
            right[..2 * BLOCK_BYTES + 7]
        );
        assert_eq!(flatten(&b.prefix(right.len())), right);
        let mut seen = HashSet::new();
        assert!(a.memory_bytes(&mut seen) + b.memory_bytes(&mut seen) < 4 * BLOCK_BYTES);
        drop(a);
        assert_eq!(flatten(&b), right);
    }

    #[test]
    fn divergent_block_stops_even_with_equal_following_bytes() {
        let a = vec![42; 3 * BLOCK_BYTES];
        let mut b = a.clone();
        b[BLOCK_BYTES + 17] = 57;
        let (mut a, mut copy) = (KvCopy::from(a), KvCopy::from(b.clone()));
        assert_eq!(copy.share_prefix(&mut a, b.len()), BLOCK_BYTES);
        assert_eq!(flatten(&copy), b);
    }
}
