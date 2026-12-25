// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#![forbid(unsafe_code)]

//! Pure-`std` zero-dependency Rust fast kernels for Hybrid CLS-v2:
//!   1. `WholeSymbolBloom`: >= 64 B (default 128 B = 1,024-bit) whole-symbol Bloom filter
//!      with Kirsch-Mitzenmacher double hashing and a 1-bit `BLOOM_SATURATED` fuse (> 50%).
//!   2. `window_integral_excess`: strictly O(L) prefix-sum sliding window-integral excess
//!      surprisal scorer (fixing single-byte spike selection).
//!   3. `flanking_ambient_noise_mask`: strictly O(L) prefix-sum 3-regime flanking ambient
//!      noise gate.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpillStatus {
    WithinCapacity,
    NoiseShed,
    CapacityExceeded,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpillDecision {
    pub status: SpillStatus,
    pub should_escalate_to_ol: bool,
    pub evicted_symbol_hit: bool,
    pub bloom_saturated: bool,
    pub bloom_fill_ratio: f32,
    pub excess_dropped_bits: f32,
    pub noise_shed_ratio: f32,
    pub evicted_symbol_count: u32,
}

#[derive(Debug, Clone)]
pub struct WholeSymbolBloom {
    bits: Vec<u8>,
    num_bits: usize,
    num_hashes: usize,
    saturation_threshold: f32,
    excess_bits_threshold: f32,
    noise_dominant_threshold: f32,
    evicted_symbol_count: u32,
    excess_dropped_bits: f32,
    noise_shed_ratio: f32,
    saturated_fuse: bool,
}

fn fnv1a_64(bytes: &[u8], seed: u64) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325u64 ^ seed;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3u64);
    }
    // SplitMix64 finalizer for uniform avalanche
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9u64);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d049bb133111ebu64);
    h ^ (h >> 31)
}

fn normalize_symbol(sym: &str) -> String {
    sym.split_whitespace().collect::<Vec<_>>().join(" ")
}

impl WholeSymbolBloom {
    pub fn new(bloom_bytes: usize, saturation_threshold: f32, num_hashes: usize) -> Self {
        assert!(bloom_bytes >= 64, "bloom_bytes must be >= 64");
        assert!((2..=8).contains(&num_hashes), "num_hashes must be in 2..=8");
        Self {
            bits: vec![0u8; bloom_bytes],
            num_bits: bloom_bytes * 8,
            num_hashes,
            saturation_threshold,
            excess_bits_threshold: 48.0,
            noise_dominant_threshold: 0.80,
            evicted_symbol_count: 0,
            excess_dropped_bits: 0.0,
            noise_shed_ratio: 0.0,
            saturated_fuse: false,
        }
    }

    pub fn set_noise_shed_ratio(&mut self, ratio: f32) {
        self.noise_shed_ratio = ratio.clamp(0.0, 1.0);
    }

    fn hash_positions(&self, norm: &str) -> Vec<usize> {
        let raw = norm.as_bytes();
        let h1 = fnv1a_64(raw, 0x9e3779b97f4a7c15u64);
        let mut h2 = (fnv1a_64(raw, 0x517cc1b727220a95u64) | 1) % (self.num_bits as u64);
        if h2 == 0 {
            h2 = 1;
        }
        let m = self.num_bits as u64;
        (0..self.num_hashes)
            .map(|i| ((h1.wrapping_add((i as u64).wrapping_mul(h2))) % m) as usize)
            .collect()
    }

    #[inline]
    fn get_bit(&self, idx: usize) -> bool {
        ((self.bits[idx >> 3] >> (idx & 7)) & 1) != 0
    }

    #[inline]
    fn set_bit(&mut self, idx: usize) {
        self.bits[idx >> 3] |= 1u8 << (idx & 7);
    }

    pub fn popcount(&self) -> usize {
        self.bits.iter().map(|b| b.count_ones() as usize).sum()
    }

    pub fn fill_ratio(&self) -> f32 {
        (self.popcount() as f32) / (self.num_bits as f32)
    }

    pub fn is_saturated(&self) -> bool {
        self.saturated_fuse || self.fill_ratio() > self.saturation_threshold
    }

    pub fn contains_symbol(&self, symbol: &str) -> bool {
        let norm = normalize_symbol(symbol);
        if norm.is_empty() || self.evicted_symbol_count == 0 {
            return false;
        }
        self.hash_positions(&norm).into_iter().all(|p| self.get_bit(p))
    }

    pub fn add_evicted_symbol(&mut self, symbol: &str, excess_bits: f32) -> bool {
        let norm = normalize_symbol(symbol);
        if norm.is_empty() {
            return false;
        }
        let existed = self.contains_symbol(&norm);
        for pos in self.hash_positions(&norm) {
            self.set_bit(pos);
        }
        if !existed {
            self.evicted_symbol_count = self.evicted_symbol_count.saturating_add(1);
        }
        if excess_bits > 0.0 {
            self.excess_dropped_bits += excess_bits;
        }
        if self.fill_ratio() > self.saturation_threshold {
            self.saturated_fuse = true;
        }
        !existed
    }

    pub fn evaluate(&self, query_symbols: &[&str]) -> SpillDecision {
        let fill = self.fill_ratio();
        let sat = self.is_saturated();
        let hit = query_symbols.iter().any(|s| self.contains_symbol(s));

        if sat {
            return SpillDecision {
                status: SpillStatus::CapacityExceeded,
                should_escalate_to_ol: true,
                evicted_symbol_hit: hit,
                bloom_saturated: true,
                bloom_fill_ratio: fill,
                excess_dropped_bits: self.excess_dropped_bits,
                noise_shed_ratio: self.noise_shed_ratio,
                evicted_symbol_count: self.evicted_symbol_count,
            };
        }

        if hit || self.excess_dropped_bits >= self.excess_bits_threshold {
            return SpillDecision {
                status: SpillStatus::CapacityExceeded,
                should_escalate_to_ol: true,
                evicted_symbol_hit: hit,
                bloom_saturated: false,
                bloom_fill_ratio: fill,
                excess_dropped_bits: self.excess_dropped_bits,
                noise_shed_ratio: self.noise_shed_ratio,
                evicted_symbol_count: self.evicted_symbol_count,
            };
        }

        if self.noise_shed_ratio >= self.noise_dominant_threshold && self.evicted_symbol_count == 0 {
            return SpillDecision {
                status: SpillStatus::NoiseShed,
                should_escalate_to_ol: false,
                evicted_symbol_hit: false,
                bloom_saturated: false,
                bloom_fill_ratio: fill,
                excess_dropped_bits: self.excess_dropped_bits,
                noise_shed_ratio: self.noise_shed_ratio,
                evicted_symbol_count: self.evicted_symbol_count,
            };
        }

        SpillDecision {
            status: SpillStatus::WithinCapacity,
            should_escalate_to_ol: false,
            evicted_symbol_hit: false,
            bloom_saturated: false,
            bloom_fill_ratio: fill,
            excess_dropped_bits: self.excess_dropped_bits,
            noise_shed_ratio: self.noise_shed_ratio,
            evicted_symbol_count: self.evicted_symbol_count,
        }
    }
}

/// Strictly O(L) prefix-sum sliding window-integral excess surprisal scorer.
pub fn window_integral_excess(
    spike_bits: &[f32],
    is_noise: &[bool],
    window_span: usize,
) -> Vec<f32> {
    let n = spike_bits.len();
    assert_eq!(n, is_noise.len());
    if n == 0 {
        return Vec::new();
    }
    let w = window_span.max(1).min(n);
    let mut csum = vec![0.0f32; n + 1];
    for i in 0..n {
        let v = if is_noise[i] { 0.0 } else { spike_bits[i].max(0.0) };
        csum[i + 1] = csum[i] + v;
    }
    let mut out = vec![0.0f32; n];
    let half = w / 2;
    for i in 0..=(n - w) {
        out[i + half] = csum[i + w] - csum[i];
    }
    out
}

/// Strictly O(L) flanking ambient noise-gate classification (Regime 3: ambient > tau_noise_bpb).
pub fn flanking_ambient_noise_mask(
    eff_bpb: &[f32],
    tau_noise_bpb: f32,
    flank_inner: usize,
    flank_outer: usize,
) -> Vec<bool> {
    let n = eff_bpb.len();
    if n == 0 {
        return Vec::new();
    }
    let mut csum = vec![0.0f32; n + 1];
    for i in 0..n {
        csum[i + 1] = csum[i] + eff_bpb[i];
    }
    let mut mask = vec![false; n];
    for i in 0..n {
        let l_lo = i.saturating_sub(flank_outer);
        let l_hi = i.saturating_sub(flank_inner);
        let l_cnt = l_hi.saturating_sub(l_lo);
        let l_mean = if l_cnt >= 8 {
            (csum[l_hi] - csum[l_lo]) / (l_cnt as f32)
        } else {
            f32::INFINITY
        };

        let r_lo = (i + flank_inner + 1).min(n);
        let r_hi = (i + flank_outer + 1).min(n);
        let r_cnt = r_hi.saturating_sub(r_lo);
        let r_mean = if r_cnt >= 8 {
            (csum[r_hi] - csum[r_lo]) / (r_cnt as f32)
        } else {
            f32::INFINITY
        };

        let amb = l_mean.min(r_mean);
        mask[i] = amb.is_finite() && amb > tau_noise_bpb;
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloom_low_fpr_and_saturation_fuse() {
        let mut bloom = WholeSymbolBloom::new(128, 0.50, 4);
        for i in 0..40 {
            assert!(bloom.add_evicted_symbol(&format!("EVICTED_SYM_{i:03}"), 24.0));
        }
        // 100% recall on evicted symbols
        for i in 0..40 {
            assert!(bloom.contains_symbol(&format!("EVICTED_SYM_{i:03}")));
        }
        // < 1% decoy FPR across 200 unseen keys
        let fps = (0..200)
            .filter(|i| bloom.contains_symbol(&format!("UNSEEN_DECOY_{i:04}")))
            .count();
        assert!(fps <= 1, "Decoy FPR too high: {fps}/200");
        assert!(!bloom.is_saturated());

        // Overload past 50% popcount -> BLOOM_SATURATED -> GLOBAL_SPILL
        for i in 40..320 {
            bloom.add_evicted_symbol(&format!("OVERLOAD_{i:04}"), 10.0);
        }
        let dec = bloom.evaluate(&["RANDOM_KEY"]);
        assert!(dec.bloom_saturated);
        assert_eq!(dec.status, SpillStatus::CapacityExceeded);
        assert!(dec.should_escalate_to_ol);
    }

    #[test]
    fn window_integral_beats_single_byte_outlier() {
        let mut spikes = vec![0.2f32; 512];
        let noise = vec![false; 512];
        // Single-byte syntax outlier = 14.0 bits
        spikes[50] = 14.0;
        // Buried 16-byte UUID = 4.5 bits/byte over 16 consecutive bytes = 72.0 bits
        for i in 300..316 {
            spikes[i] = 4.5;
        }
        let win = window_integral_excess(&spikes, &noise, 24);
        let peak_pos = win
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert!((295..=320).contains(&peak_pos), "Peak missed buried UUID: {peak_pos}");
    }

    #[test]
    fn flanking_noise_gate_preserves_isolated_uuid_and_sheds_noise() {
        // 256 bytes clean code (2.0 bpb) with isolated 16B UUID (6.8 bpb) at 120..136,
        // followed by 256 bytes sustained random noise (7.8 bpb)
        let mut bpb = vec![2.0f32; 512];
        for i in 120..136 {
            bpb[i] = 6.8;
        }
        for i in 256..512 {
            bpb[i] = 7.8;
        }
        let mask = flanking_ambient_noise_mask(&bpb, 5.5, 16, 64);
        // Isolated UUID inside clean code MUST NOT be shed
        for i in 120..136 {
            assert!(!mask[i], "False shed on isolated UUID at {i}");
        }
        // Core of sustained random noise (past flank_outer=64 transition) MUST be shed
        for i in 320..480 {
            assert!(mask[i], "Missed sustained noise at {i}");
        }
    }
}
