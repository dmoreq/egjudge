//! Bounded in-memory LRU cache for L2-normalised embeddings.
//!
//! Avoids re-tokenising and re-running the encoder when the same canonical
//! helper or snippet appears across multiple pairs in `serve` or `--stdin`.

use std::collections::{HashMap, VecDeque};

const DEFAULT_CAPACITY: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CacheKey {
    hash: u64,
    len: usize,
    max_len: usize,
}

impl CacheKey {
    fn new(text: &str, max_len: usize) -> Self {
        Self {
            hash: fnv1a64(text.as_bytes()),
            len: text.len(),
            max_len,
        }
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub entries: usize,
    pub capacity: usize,
}

pub struct EmbedCache {
    capacity: usize,
    order: VecDeque<CacheKey>,
    entries: HashMap<CacheKey, Vec<f32>>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl Default for EmbedCache {
    fn default() -> Self {
        Self::new(DEFAULT_CAPACITY)
    }
}

impl EmbedCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            order: VecDeque::with_capacity(capacity),
            entries: HashMap::with_capacity(capacity),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            entries: self.entries.len(),
            capacity: self.capacity,
        }
    }

    pub fn get(&mut self, text: &str, max_len: usize) -> Option<Vec<f32>> {
        if self.capacity == 0 {
            self.misses += 1;
            return None;
        }
        let key = CacheKey::new(text, max_len);
        let Some(value) = self.entries.get(&key).cloned() else {
            self.misses += 1;
            return None;
        };
        self.hits += 1;
        self.touch(key);
        Some(value)
    }

    pub fn insert(&mut self, text: &str, max_len: usize, embedding: Vec<f32>) {
        if self.capacity == 0 {
            return;
        }
        let key = CacheKey::new(text, max_len);
        if let std::collections::hash_map::Entry::Occupied(mut entry) = self.entries.entry(key) {
            entry.insert(embedding);
            self.touch(key);
            return;
        }
        if self.order.len() >= self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
                self.evictions += 1;
            }
        }
        self.order.push_back(key);
        self.entries.insert(key, embedding);
    }

    fn touch(&mut self, key: CacheKey) {
        if self.order.back() == Some(&key) {
            return;
        }
        self.order.retain(|k| *k != key);
        self.order.push_back(key);
    }
}

#[cfg(test)]
mod tests {
    use super::EmbedCache;

    #[test]
    fn hit_refreshes_lru_order() {
        let mut cache = EmbedCache::new(2);
        cache.insert("a", 512, vec![1.0]);
        cache.insert("b", 512, vec![2.0]);
        assert_eq!(cache.get("a", 512), Some(vec![1.0]));
        cache.insert("c", 512, vec![3.0]);
        assert_eq!(cache.get("a", 512), Some(vec![1.0]));
        assert_eq!(cache.get("b", 512), None);
        assert_eq!(cache.get("c", 512), Some(vec![3.0]));
    }

    #[test]
    fn max_len_isolates_entries() {
        let mut cache = EmbedCache::new(4);
        cache.insert("fn foo() {}", 512, vec![1.0]);
        assert_eq!(cache.get("fn foo() {}", 2048), None);
        assert_eq!(cache.get("fn foo() {}", 512), Some(vec![1.0]));
    }

    #[test]
    fn zero_capacity_is_a_noop() {
        let mut cache = EmbedCache::new(0);
        cache.insert("a", 512, vec![1.0]);
        assert_eq!(cache.get("a", 512), None);
    }
}
