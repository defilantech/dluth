//! Bounded-memory LRU cache of committed conversation prefixes.
//!
//! Entries sit in order from least recently used (front) to most recently used (back).
//! When adding a new entry would exceed the byte budget, the oldest entries are dropped
//! first until it fits. An entry larger than the entire budget is not cached and does not
//! evict smaller entries already held.

/// Content-addressed key for one media span inside a cached token prefix.
///
/// Two different images of the same resolution expand to identical `<|image_pad|>` token
/// sequences; pairing every span with its raw-byte SHA-256 prevents prefix-cache collisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaKey {
    /// Token index of `<|vision_start|>`.
    pub start: usize,
    /// Exclusive token index right after `<|vision_end|>`.
    pub end: usize,
    /// SHA-256 digest of the raw encoded media bytes.
    pub sha256: [u8; 32],
}

/// Returns whether `prefix_media` matches every media span inside `tokens[..prefix_len]`
/// of a candidate prompt whose spans are `prompt_media`. Returns `false` if any prompt span
/// straddles `prefix_len` or has a different range or digest.
pub fn media_prefix_matches(prefix_len: usize, prefix_media: &[MediaKey], prompt_media: &[MediaKey]) -> bool {
    if prompt_media.iter().any(|m| m.start < prefix_len && m.end > prefix_len) {
        return false;
    }
    let mut in_prefix = prompt_media.iter().filter(|m| m.end <= prefix_len);
    for want in prefix_media {
        if in_prefix.next() != Some(want) {
            return false;
        }
    }
    in_prefix.next().is_none()
}

/// One cached prefix and its associated backend state.
pub struct CacheEntry<S> {
    pub tokens: Vec<u32>,
    pub media: Vec<MediaKey>,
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

    /// Evicts oldest entries until `used + reserved + incoming <= budget` (or the cache is empty),
    /// returning the evicted entries so callers can free their host/worker memory before
    /// allocating `incoming`.
    ///
    /// When `budget == 0` or `incoming > budget`, evicts nothing and returns an empty vector.
    pub fn evict_to_fit(&mut self, incoming: usize, reserved: usize) -> Vec<CacheEntry<S>> {
        if self.budget == 0 || incoming > self.budget {
            return Vec::new();
        }
        let target = self.budget.saturating_sub(incoming).saturating_sub(reserved);
        let mut evicted = Vec::new();
        while self.used > target && !self.entries.is_empty() {
            evicted.push(self.remove(0));
        }
        evicted
    }

    /// Inserts `(tokens, state)` with no media spans, evicting the oldest entries first when
    /// needed to stay within `budget`. Returns `true` if the entry was stored.
    pub fn insert(&mut self, tokens: Vec<u32>, state: S, bytes: usize) -> bool {
        self.insert_with_media(tokens, Vec::new(), state, bytes)
    }

    /// Like [`insert`], returning `(stored, evicted)` so callers can release backend-side state
    /// associated with any replaced or evicted entries.
    pub fn insert_evicting(&mut self, tokens: Vec<u32>, state: S, bytes: usize) -> (bool, Vec<CacheEntry<S>>) {
        self.insert_with_media_evicting(tokens, Vec::new(), state, bytes)
    }

    /// Inserts `(tokens, media, state)` occupying `bytes`, evicting the oldest entries first
    /// when needed to stay within `budget`. Entries with identical tokens but different media
    /// digests are kept distinct.
    pub fn insert_with_media(&mut self, tokens: Vec<u32>, media: Vec<MediaKey>, state: S, bytes: usize) -> bool {
        self.insert_with_media_evicting(tokens, media, state, bytes).0
    }

    /// Like [`insert_with_media`], returning `(stored, evicted)`.
    pub fn insert_with_media_evicting(
        &mut self,
        tokens: Vec<u32>,
        media: Vec<MediaKey>,
        state: S,
        bytes: usize,
    ) -> (bool, Vec<CacheEntry<S>>) {
        if self.budget == 0 || bytes > self.budget {
            return (false, Vec::new());
        }
        let mut evicted = Vec::new();
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == tokens && e.media == media) {
            evicted.push(self.remove(pos));
        }
        while self.used.saturating_add(bytes) > self.budget && !self.entries.is_empty() {
            evicted.push(self.remove(0));
        }
        self.used += bytes;
        self.entries.push(CacheEntry { tokens, media, state, bytes });
        (true, evicted)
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

    #[test]
    fn evict_to_fit_respects_reserved_and_skips_oversized() {
        let mut cache = PrefixCache::new(300);
        cache.insert(vec![1], "a", 100);
        cache.insert(vec![2], "b", 100);
        cache.insert(vec![3], "c", 100);

        // Oversized incoming entry must not evict existing entries.
        assert!(cache.evict_to_fit(301, 0).is_empty());
        assert_eq!((cache.len(), cache.used_bytes()), (3, 300));

        // Incoming 100 + reserved 100 requires freeing down to 100 bytes (evicting "a" and "b").
        let evicted = cache.evict_to_fit(100, 100);
        let states: Vec<&str> = evicted.into_iter().map(|e| e.state).collect();
        assert_eq!(states, vec!["a", "b"]);
        assert_eq!((cache.len(), cache.used_bytes()), (1, 100));
        assert!(cache.find_longest_prefix(&[3, 9]).is_some());
    }

    #[test]
    fn media_keys_prevent_same_token_collisions_and_straddling_hits() {
        let cat = MediaKey { start: 2, end: 6, sha256: [1u8; 32] };
        let dog = MediaKey { start: 2, end: 6, sha256: [2u8; 32] };
        let second = MediaKey { start: 8, end: 12, sha256: [3u8; 32] };

        // Same tokens, different image digest -> must not match.
        assert!(!media_prefix_matches(7, &[cat], &[dog]));
        // Same image digest in prefix, plus a later image in the suffix -> matches.
        assert!(media_prefix_matches(7, &[cat], &[cat, second]));
        // Prefix boundary straddling an image span -> must not match.
        assert!(!media_prefix_matches(4, &[], &[cat]));

        let mut cache = PrefixCache::new(300);
        assert!(cache.insert_with_media(vec![1, 2, 3, 4, 5, 6, 7], vec![cat], "cat", 100));
        assert!(cache.insert_with_media(vec![1, 2, 3, 4, 5, 6, 7], vec![dog], "dog", 100));
        assert_eq!(cache.len(), 2, "identical tokens with distinct image hashes must coexist");
        let hit = cache.find_best(|e| media_prefix_matches(e.tokens.len(), &e.media, &[dog])).expect("dog entry");
        assert_eq!(cache.get(hit).unwrap().state, "dog");
    }
}
