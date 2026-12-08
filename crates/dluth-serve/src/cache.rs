//! Bounded-memory LRU cache of committed conversation prefixes.
//!
//! Entries sit in order from least recently used (front) to most recently used (back).
//! When adding a new entry would exceed the byte budget, the oldest entries are dropped
//! first until it fits. An entry larger than the entire budget is not cached and does not
//! evict smaller entries already held.

/// One cached prefix and its associated backend state.
pub struct CacheEntry<S> {
    pub tokens: Vec<u32>,
    pub state: S,
    pub bytes: usize,
}

/// Least-recently-used prefix cache bounded by a host-memory byte budget.
pub struct PrefixCache<S> {
    budget: usize,
    used: usize,
    entries: Vec<CacheEntry<S>>,
}

impl<S> PrefixCache<S> {
    /// Creates an empty cache that keeps at most `budget` bytes (`0` disables caching).
    pub fn new(budget: usize) -> Self {
        PrefixCache { budget, used: 0, entries: Vec::new() }
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget
    }

    pub fn used_bytes(&self) -> usize {
        self.used
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.used = 0;
    }

    /// Returns the index of the longest-prefix entry for which `predicate` holds, breaking
    /// ties in favor of the most recently used entry.
    pub fn find_best(&self, mut predicate: impl FnMut(&CacheEntry<S>) -> bool) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (i, entry) in self.entries.iter().enumerate() {
            if !predicate(entry) {
                continue;
            }
            let len = entry.tokens.len();
            if best.is_none_or(|(_, best_len)| len >= best_len) {
                best = Some((i, len));
            }
        }
        best.map(|(i, _)| i)
    }

    /// Returns the index of the entry with the longest strict token prefix of `tokens`
    /// (`tokens.len() > entry.tokens.len() && tokens.starts_with(&entry.tokens)`).
    pub fn find_longest_prefix(&self, tokens: &[u32]) -> Option<usize> {
        self.find_best(|entry| {
            !entry.tokens.is_empty() && tokens.len() > entry.tokens.len() && tokens.starts_with(&entry.tokens)
        })
    }

    /// Borrows entry `index` without changing recency.
    pub fn get(&self, index: usize) -> Option<&CacheEntry<S>> {
        self.entries.get(index)
    }

    /// Marks entry `index` as most recently used and returns a reference to it.
    pub fn touch(&mut self, index: usize) -> &CacheEntry<S> {
        let last = self.entries.len() - 1;
        if index != last {
            let entry = self.entries.remove(index);
            self.entries.push(entry);
        }
        self.entries.last().expect("non-empty after touch")
    }

    /// Removes entry `index` and reclaims its accounted bytes.
    pub fn remove(&mut self, index: usize) -> CacheEntry<S> {
        let removed = self.entries.remove(index);
        self.used = self.used.saturating_sub(removed.bytes);
        removed
    }

    /// Inserts `(tokens, state)` occupying `bytes`, evicting the oldest entries first when
    /// needed to stay within `budget`. Returns `true` if the entry was stored.
    pub fn insert(&mut self, tokens: Vec<u32>, state: S, bytes: usize) -> bool {
        if self.budget == 0 || bytes > self.budget {
            return false;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == tokens) {
            self.remove(pos);
        }
        while self.used.saturating_add(bytes) > self.budget && !self.entries.is_empty() {
            self.remove(0);
        }
        self.used += bytes;
        self.entries.push(CacheEntry { tokens, state, bytes });
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evicts_oldest_first_when_budget_is_reached() {
        let mut cache = PrefixCache::new(200);
        assert!(cache.insert(vec![1, 2], "a", 100));
        assert!(cache.insert(vec![3, 4], "b", 100));
        assert_eq!((cache.len(), cache.used_bytes()), (2, 200));

        // Adding "c" must drop "a" (oldest) and keep "b".
        assert!(cache.insert(vec![5, 6], "c", 100));
        assert_eq!((cache.len(), cache.used_bytes()), (2, 200));
        assert!(cache.find_longest_prefix(&[1, 2, 9]).is_none(), "oldest entry must be evicted");
        assert!(cache.find_longest_prefix(&[3, 4, 9]).is_some(), "newer entry must stay");
        assert!(cache.find_longest_prefix(&[5, 6, 9]).is_some());
    }

    #[test]
    fn touching_an_entry_refreshes_its_recency() {
        let mut cache = PrefixCache::new(200);
        cache.insert(vec![1, 2], "a", 100);
        cache.insert(vec![3, 4], "b", 100);

        // Touching "a" makes "b" the oldest entry.
        let idx = cache.find_longest_prefix(&[1, 2, 9]).unwrap();
        assert_eq!(cache.touch(idx).state, "a");

        cache.insert(vec![5, 6], "c", 100);
        assert!(cache.find_longest_prefix(&[1, 2, 9]).is_some(), "touched entry must stay");
        assert!(cache.find_longest_prefix(&[3, 4, 9]).is_none(), "least recently used entry must drop");
    }

    #[test]
    fn picks_longest_strict_prefix_and_ignores_oversized_or_zero_budget() {
        let mut cache = PrefixCache::new(250);
        cache.insert(vec![1, 2], "short", 100);
        cache.insert(vec![1, 2, 3, 4], "long", 100);

        // Exact length is not a strict prefix; strictly longer picks "long".
        assert_eq!(cache.find_longest_prefix(&[1, 2]), None);
        let idx = cache.find_longest_prefix(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(cache.get(idx).unwrap().state, "long");

        // An entry larger than the budget is skipped without evicting existing entries.
        assert!(!cache.insert(vec![9], "huge", 300));
        assert_eq!((cache.len(), cache.used_bytes()), (2, 200));

        // Re-inserting an identical token prefix replaces it cleanly without growing usage.
        assert!(cache.insert(vec![1, 2], "short-v2", 100));
        assert_eq!((cache.len(), cache.used_bytes()), (2, 200));

        // Zero budget disables caching completely.
        let mut disabled = PrefixCache::new(0);
        assert!(!disabled.insert(vec![1], "x", 10));
        assert!(disabled.is_empty());
    }
}
