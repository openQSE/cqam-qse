//! A bounded cache that drops the least recently used entry first. The
//! toolchain's caches share it: the compiler's compiled circuits, the mock
//! QPU's outcome distributions, the simulator's checked `qcustom`
//! matrices.
//!
//! A cache is bounded by its entry count and by its entries' bytes (as
//! their owner estimates them), and counts what it did ([`CacheStats`]).
//! It compares keys in full: a hit is an equal key, never one whose hash
//! merely collides. A key type that is costly to compare should compare a
//! hash of itself first, as `cqam_micro`'s program key does.
//!
//! No cache may change a result: whatever it returns is what computing
//! anew would give. [`CacheLimits::OFF`] keeps nothing (`--no-cache`).

use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};

/// A mebibyte, for byte limits.
pub const MIB: usize = 1 << 20;

/// How large a cache may grow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheLimits {
    /// Entries, at most.
    pub entries: usize,
    /// Bytes of all entries together, at most. An entry larger than this
    /// is not kept.
    pub bytes: usize,
}

impl CacheLimits {
    /// A cache that keeps nothing: every lookup misses.
    pub const OFF: CacheLimits = CacheLimits { entries: 0, bytes: 0 };

    /// At most `entries` entries of `bytes` bytes in all.
    pub const fn new(entries: usize, bytes: usize) -> Self {
        CacheLimits { entries, bytes }
    }

    /// Whether the cache keeps nothing.
    pub fn is_off(&self) -> bool {
        self.entries == 0 || self.bytes == 0
    }
}

/// A key compared in full: an encoding of what it stands for, bit for
/// bit, and a hash of the encoding, compared first so that unequal keys
/// mostly differ at once. Equal keys mean equal encodings, never merely
/// equal hashes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactKey {
    hash: u64,
    bytes: Vec<u8>,
}

impl ExactKey {
    /// The key of what `encode` writes to an [`Encoder`].
    pub fn of(encode: impl FnOnce(&mut Encoder)) -> Self {
        let mut encoder = Encoder(Vec::new());
        encode(&mut encoder);
        let mut h = DefaultHasher::new();
        encoder.0.hash(&mut h);
        ExactKey { hash: h.finish(), bytes: encoder.0 }
    }

    /// The bytes the key holds, for a cache's byte limit.
    pub fn size(&self) -> usize {
        size_of::<Self>() + self.bytes.len()
    }
}

/// A `Hasher` that keeps every byte written to it: a value fed to it
/// through `Hash`, or an `encode` method taking any `Hasher`, is encoded.
/// It cannot hash: [`ExactKey::of`] hashes what it keeps.
pub struct Encoder(Vec<u8>);

impl Hasher for Encoder {
    fn write(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    fn finish(&self) -> u64 {
        unreachable!("an Encoder encodes; ExactKey::of hashes what it keeps")
    }
}

/// What a cache did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Lookups that found their key.
    pub hits: u64,
    /// Lookups that did not.
    pub misses: u64,
    /// Entries dropped to make room for another.
    pub evictions: u64,
}

impl CacheStats {
    /// The counts of `self` and `other` together.
    pub fn merged(self, other: CacheStats) -> CacheStats {
        CacheStats {
            hits: self.hits + other.hits,
            misses: self.misses + other.misses,
            evictions: self.evictions + other.evictions,
        }
    }
}

impl fmt::Display for CacheStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count =
            |n: u64, one: &str, many: &str| format!("{} {}", n, if n == 1 { one } else { many });
        write!(
            f,
            "{}, {}, {}",
            count(self.hits, "hit", "hits"),
            count(self.misses, "miss", "misses"),
            count(self.evictions, "eviction", "evictions")
        )
    }
}

/// One entry: its key, its value and their estimated size.
#[derive(Debug, Clone)]
struct Entry<K, V> {
    key: K,
    value: V,
    bytes: usize,
}

/// A cache bounded by [`CacheLimits`], least recently used out.
///
/// Lookups scan the entries, which suits the few hundred entries a cache
/// here holds: comparing a key is the cost, and a hash map would compare
/// as many on a collision-free hit anyway.
#[derive(Debug, Clone)]
pub struct Lru<K, V> {
    /// The entries, least recently used first.
    entries: Vec<Entry<K, V>>,
    limits: CacheLimits,
    /// The entries' bytes together.
    bytes: usize,
    stats: CacheStats,
}

impl<K: PartialEq, V> Lru<K, V> {
    /// An empty cache within `limits`.
    pub fn new(limits: CacheLimits) -> Self {
        Lru { entries: Vec::new(), limits, bytes: 0, stats: CacheStats::default() }
    }

    /// The cache's limits.
    pub fn limits(&self) -> CacheLimits {
        self.limits
    }

    /// Bound the cache by `limits` from now on, dropping the least
    /// recently used entries that no longer fit (not counted as
    /// evictions: nothing took their place).
    pub fn set_limits(&mut self, limits: CacheLimits) {
        self.limits = limits;
        while !self.entries.is_empty()
            && (self.entries.len() > limits.entries || self.bytes > limits.bytes)
        {
            let entry = self.entries.remove(0);
            self.bytes -= entry.bytes;
        }
    }

    /// The value cached for `key`, now the most recently used, or `None`.
    pub fn get(&mut self, key: &K) -> Option<&V> {
        match self.entries.iter().position(|e| e.key == *key) {
            Some(pos) => {
                self.stats.hits += 1;
                let entry = self.entries.remove(pos);
                self.entries.push(entry);
                self.entries.last().map(|e| &e.value)
            }
            None => {
                self.stats.misses += 1;
                None
            }
        }
    }

    /// Cache `value` for `key`, an estimated `bytes` bytes, replacing any
    /// value `key` had. Least recently used entries make room; a value
    /// larger than the byte limit is not kept.
    pub fn insert(&mut self, key: K, value: V, bytes: usize) {
        if self.limits.is_off() || bytes > self.limits.bytes {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            let old = self.entries.remove(pos);
            self.bytes -= old.bytes;
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.limits.entries || self.bytes + bytes > self.limits.bytes)
        {
            let entry = self.entries.remove(0);
            self.bytes -= entry.bytes;
            self.stats.evictions += 1;
        }
        self.bytes += bytes;
        self.entries.push(Entry { key, value, bytes });
    }

    /// The entries cached.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing is cached.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The cached entries' bytes together.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// What the cache did so far.
    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    /// Drop every entry. The statistics are kept.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }
}
