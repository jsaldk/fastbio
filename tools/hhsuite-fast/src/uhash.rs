//! Port of upstream's `Hash<Typ>` (hash.h) with its exact iteration order: slots in
//! ascending index, insertion order within a slot. hhblits iterates `previous_hits` and
//! `premerged_hits` in this order, and the order decides ties in later sorts.

pub struct UHash<T> {
    slots: Vec<Vec<(String, T)>>,
    n: usize,
}

impl<T> UHash<T> {
    pub fn new(nslots: usize) -> UHash<T> {
        UHash { slots: (0..nslots).map(|_| Vec::new()).collect(), n: 0 }
    }

    /// `Hash::HashValue`: k = sum key[i]*128^(L-i) mod num_slots, computed iteratively on
    /// `unsigned int` with C `char` (signed) promotion.
    fn slot(&self, key: &str) -> usize {
        let ns = self.slots.len() as u32;
        let mut i: u32 = 0;
        for &b in key.as_bytes() {
            i = (i << 7).wrapping_add(b as i8 as i32 as u32) % ns;
        }
        i as usize
    }

    pub fn contains(&self, key: &str) -> bool {
        self.slots[self.slot(key)].iter().any(|(k, _)| k == key)
    }

    pub fn get(&self, key: &str) -> Option<&T> {
        self.slots[self.slot(key)].iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// `Hash::Add(key, data)`: replace in place if present, else append to the slot.
    pub fn add(&mut self, key: String, data: T) {
        let s = self.slot(&key);
        if let Some(e) = self.slots[s].iter_mut().find(|(k, _)| *k == key) {
            e.1 = data;
            return;
        }
        self.slots[s].push((key, data));
        self.n += 1;
    }

    pub fn remove(&mut self, key: &str) -> Option<T> {
        let s = self.slot(key);
        let pos = self.slots[s].iter().position(|(k, _)| k == key)?;
        self.n -= 1;
        Some(self.slots[s].remove(pos).1)
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Iterate in `Reset(); while(!End()) ReadNext()` order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &T)> {
        self.slots.iter().flat_map(|s| s.iter().map(|(k, v)| (k.as_str(), v)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_and_replace() {
        let mut h = UHash::new(1631);
        // 'a'=97, "ab" = (97*128 + 98) % 1631
        assert_eq!(h.slot("a"), 97);
        assert_eq!(h.slot("ab"), (97 * 128 + 98) % 1631);
        h.add("ab".into(), 1);
        h.add("a".into(), 2);
        h.add("ab".into(), 3);
        let v: Vec<_> = h.iter().map(|(k, v)| (k.to_string(), *v)).collect();
        assert_eq!(v, vec![("a".to_string(), 2), ("ab".to_string(), 3)]);
        assert_eq!(h.len(), 2);
        assert_eq!(h.remove("a"), Some(2));
        assert!(!h.contains("a"));
    }
}
