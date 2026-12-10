//! The bounded cache: limits by entries and bytes, least recently used
//! out, and its statistics.

use cqam_core::lru::{CacheLimits, CacheStats, Lru};

#[test]
fn a_cached_value_is_found_and_a_missing_one_is_not() {
    let mut cache = Lru::new(CacheLimits::new(4, 100));
    cache.insert(1, "one", 10);
    assert_eq!(cache.get(&1), Some(&"one"));
    assert_eq!(cache.get(&2), None);
    assert_eq!(cache.stats(), CacheStats { hits: 1, misses: 1, evictions: 0 });
}

#[test]
fn the_least_recently_used_entry_goes_first() {
    let mut cache = Lru::new(CacheLimits::new(3, 100));
    for k in 1..=3 {
        cache.insert(k, k, 1);
    }
    let _ = cache.get(&1); // 2 is now the least recently used
    cache.insert(4, 4, 1);
    assert_eq!(cache.get(&2), None);
    assert!(cache.get(&1).is_some() && cache.get(&3).is_some() && cache.get(&4).is_some());
    assert_eq!(cache.stats().evictions, 1);
}

#[test]
fn bytes_bound_the_cache_as_entries_do() {
    let mut cache = Lru::new(CacheLimits::new(10, 100));
    cache.insert(1, (), 60);
    cache.insert(2, (), 30);
    cache.insert(3, (), 30); // 120 > 100: entry 1 goes
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.bytes(), 60);
    assert_eq!(cache.get(&1), None);
    assert_eq!(cache.stats().evictions, 1);
}

#[test]
fn a_value_larger_than_the_limit_is_not_kept_and_evicts_nothing() {
    let mut cache = Lru::new(CacheLimits::new(10, 100));
    cache.insert(1, (), 50);
    cache.insert(2, (), 101);
    assert_eq!(cache.get(&2), None);
    assert!(cache.get(&1).is_some());
    assert_eq!(cache.stats().evictions, 0);
}

#[test]
fn inserting_a_key_again_replaces_its_value() {
    let mut cache = Lru::new(CacheLimits::new(10, 100));
    cache.insert(1, "old", 40);
    cache.insert(1, "new", 20);
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.bytes(), 20);
    assert_eq!(cache.get(&1), Some(&"new"));
    assert_eq!(cache.stats().evictions, 0);
}

#[test]
fn an_off_cache_keeps_nothing_and_counts_its_misses() {
    let mut cache = Lru::new(CacheLimits::OFF);
    cache.insert(1, (), 1);
    assert_eq!(cache.get(&1), None);
    assert!(cache.is_empty());
    assert_eq!(cache.stats(), CacheStats { hits: 0, misses: 1, evictions: 0 });
}

#[test]
fn smaller_limits_drop_what_no_longer_fits() {
    let mut cache = Lru::new(CacheLimits::new(10, 100));
    for k in 1..=5 {
        cache.insert(k, (), 10);
    }
    cache.set_limits(CacheLimits::new(2, 100));
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.bytes(), 20);
    assert!(cache.get(&4).is_some() && cache.get(&5).is_some());
    cache.set_limits(CacheLimits::OFF);
    assert!(cache.is_empty());
    assert_eq!(cache.stats().evictions, 0);
}

#[test]
fn stats_merge_and_print() {
    let a = CacheStats { hits: 1, misses: 2, evictions: 3 };
    let b = CacheStats { hits: 10, misses: 20, evictions: 30 };
    assert_eq!(a.merged(b), CacheStats { hits: 11, misses: 22, evictions: 33 });
    assert_eq!(a.to_string(), "1 hit, 2 misses, 3 evictions");
    assert_eq!(b.to_string(), "10 hits, 20 misses, 30 evictions");
    let one = CacheStats { hits: 0, misses: 1, evictions: 1 };
    assert_eq!(one.to_string(), "0 hits, 1 miss, 1 eviction");
}
