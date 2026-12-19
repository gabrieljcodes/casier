use std::collections::{HashMap, HashSet};

use casier_protocol::domain::VectorSpace;
use half::f16 as HalfF16;
use simsimd::{SpatialSimilarity, f16 as SimdF16};
use uuid::Uuid;

use crate::ai::traits::SiglipCalibration;
use crate::db::Database;
use crate::db::repos::vectors;
use crate::error::{CoreError, CoreResult};

/// Metadata stored per contiguous slot in [`VectorArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaEntry {
    /// Owning item UUID.
    pub item_id: Uuid,
    /// Sub-vector index (e.g. `0..2` for video keyframes).
    pub sub_index: u32,
}

/// Aggregated search hit returned by [`VectorArena`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArenaHit {
    /// Matching item UUID.
    pub item_id: Uuid,
    /// Maximum similarity score across the item's sub-vectors (`MaxSim`).
    ///
    /// For [`VectorArena::search`] this is the raw dot product; for
    /// [`VectorArena::search_with_calibration`] this is the calibrated
    /// `SigLIP` 2 sigmoid score in `[0.0, 1.0]`.
    pub score: f32,
    /// Sub-vector index that achieved `score`.
    pub best_sub_index: u32,
}

/// Contiguous `f16` vector arena backed by hardware-accelerated `simsimd`
/// (`AVX2`/`F16C` runtime-dispatched on `x86_64`).
///
/// Supports O(1) incremental upsert, overwrite, and swap-remove while maintaining
/// `MaxSim` aggregation across multiple sub-vectors per item (e.g. video keyframes).
#[derive(Debug, Clone)]
pub struct VectorArena {
    dims: usize,
    data: Vec<SimdF16>,
    entries: Vec<ArenaEntry>,
    by_item: HashMap<Uuid, Vec<usize>>,
    slot_index: HashMap<(Uuid, u32), usize>,
}

impl VectorArena {
    /// Creates an empty arena for vectors of length `dims`.
    #[must_use]
    pub fn new(dims: usize) -> Self {
        assert!(dims > 0, "VectorArena dims must be greater than zero");
        Self {
            dims,
            data: Vec::new(),
            entries: Vec::new(),
            by_item: HashMap::new(),
            slot_index: HashMap::new(),
        }
    }

    /// Vector dimensionality (stride between rows).
    #[must_use]
    pub const fn dims(&self) -> usize {
        self.dims
    }

    /// Total number of stored sub-vectors across all items.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no vectors are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of distinct items currently indexed in the arena.
    #[must_use]
    pub fn item_count(&self) -> usize {
        self.by_item.len()
    }

    /// Removes all vectors from the arena without releasing allocated capacity.
    pub fn clear(&mut self) {
        self.data.clear();
        self.entries.clear();
        self.by_item.clear();
        self.slot_index.clear();
    }

    /// Inserts or overwrites a vector encoded as little-endian IEEE 754 `f16` bytes.
    pub fn upsert_f16_bytes(
        &mut self,
        item_id: Uuid,
        sub_index: u32,
        bytes: &[u8],
    ) -> CoreResult<()> {
        let expected_bytes = self
            .dims
            .checked_mul(2)
            .ok_or_else(|| CoreError::InvalidInput("arena dims byte size overflow".to_owned()))?;
        if bytes.len() != expected_bytes {
            return Err(CoreError::InvalidInput(format!(
                "vector byte length {} does not match arena dims {} * 2 ({expected_bytes})",
                bytes.len(),
                self.dims
            )));
        }

        if let Some(&slot) = self.slot_index.get(&(item_id, sub_index)) {
            let start = slot * self.dims;
            write_le_f16_bytes(&mut self.data[start..start + self.dims], bytes);
            return Ok(());
        }

        let slot = self.entries.len();
        let old_len = self.data.len();
        self.data.resize(old_len + self.dims, SimdF16::ZERO);
        write_le_f16_bytes(&mut self.data[old_len..old_len + self.dims], bytes);

        self.entries.push(ArenaEntry { item_id, sub_index });
        self.slot_index.insert((item_id, sub_index), slot);
        self.by_item.entry(item_id).or_default().push(slot);
        Ok(())
    }

    /// Inserts or overwrites an `f32` vector, converting elements to IEEE 754 `f16`.
    pub fn upsert_f32(&mut self, item_id: Uuid, sub_index: u32, values: &[f32]) -> CoreResult<()> {
        if values.len() != self.dims {
            return Err(CoreError::InvalidInput(format!(
                "vector length {} does not match arena dims {}",
                values.len(),
                self.dims
            )));
        }

        if let Some(&slot) = self.slot_index.get(&(item_id, sub_index)) {
            let start = slot * self.dims;
            write_f32_as_f16(&mut self.data[start..start + self.dims], values);
            return Ok(());
        }

        let slot = self.entries.len();
        let old_len = self.data.len();
        self.data.resize(old_len + self.dims, SimdF16::ZERO);
        write_f32_as_f16(&mut self.data[old_len..old_len + self.dims], values);

        self.entries.push(ArenaEntry { item_id, sub_index });
        self.slot_index.insert((item_id, sub_index), slot);
        self.by_item.entry(item_id).or_default().push(slot);
        Ok(())
    }

    /// Removes a single `(item_id, sub_index)` vector using O(1) swap-remove.
    ///
    /// Returns `true` if a vector was removed.
    pub fn remove_vector(&mut self, item_id: Uuid, sub_index: u32) -> bool {
        let Some(slot) = self.slot_index.remove(&(item_id, sub_index)) else {
            return false;
        };

        if let Some(slots) = self.by_item.get_mut(&item_id) {
            if let Some(pos) = slots.iter().position(|&s| s == slot) {
                slots.swap_remove(pos);
            }
            if slots.is_empty() {
                self.by_item.remove(&item_id);
            }
        }

        let last = self.entries.len() - 1;
        if slot != last {
            let src_start = last * self.dims;
            let dst_start = slot * self.dims;
            self.data
                .copy_within(src_start..src_start + self.dims, dst_start);

            let moved = self.entries[last];
            self.entries[slot] = moved;
            self.slot_index
                .insert((moved.item_id, moved.sub_index), slot);
            if let Some(moved_slots) = self.by_item.get_mut(&moved.item_id)
                && let Some(pos) = moved_slots.iter().position(|&s| s == last)
            {
                moved_slots[pos] = slot;
            }
        }

        self.entries.pop();
        self.data.truncate(last * self.dims);
        true
    }

    /// Removes all sub-vectors belonging to `item_id` and returns how many were removed.
    pub fn remove_item(&mut self, item_id: Uuid) -> usize {
        let mut removed = 0_usize;
        while let Some(&slot) = self.by_item.get(&item_id).and_then(|s| s.last()) {
            let sub_index = self.entries[slot].sub_index;
            if self.remove_vector(item_id, sub_index) {
                removed += 1;
            } else {
                break;
            }
        }
        removed
    }

    /// Clears the arena and loads all matching-dimension vectors for `space` from SQLite.
    ///
    /// Vectors whose dimensions differ from [`Self::dims`] (e.g. left over from an
    /// earlier model) are skipped with a warning rather than aborting startup.
    pub fn hydrate_from_db(&mut self, db: &Database, space: VectorSpace) -> CoreResult<usize> {
        let rows = vectors::load_all_for_space(db.conn(), space)?;
        self.clear();
        let mut loaded = 0_usize;
        for row in rows {
            if row.dims as usize != self.dims {
                tracing::warn!(
                    item_id = %row.item_id,
                    space = %space,
                    row_dims = row.dims,
                    arena_dims = self.dims,
                    "skipping vector with mismatched dimensions during arena hydration"
                );
                continue;
            }
            self.upsert_f16_bytes(row.item_id, row.sub_index, &row.norm_f16)?;
            loaded += 1;
        }
        Ok(loaded)
    }

    /// Returns all `(sub_index, vector_f32)` entries currently stored for `item_id`,
    /// sorted by `sub_index ASC`.
    #[must_use]
    pub fn get_item_vectors_f32(&self, item_id: Uuid) -> Vec<(u32, Vec<f32>)> {
        let Some(slots) = self.by_item.get(&item_id) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(slots.len());
        for &slot in slots {
            let entry = self.entries[slot];
            let start = slot * self.dims;
            let vec_f32 = self.data[start..start + self.dims]
                .iter()
                .map(|v| HalfF16::from_bits(v.0).to_f32())
                .collect();
            out.push((entry.sub_index, vec_f32));
        }
        out.sort_by_key(|(sub_idx, _)| *sub_idx);
        out
    }

    /// Returns whether `item_id` has at least one vector in the arena.
    #[must_use]
    pub fn contains_item(&self, item_id: Uuid) -> bool {
        self.by_item.contains_key(&item_id)
    }

    /// Searches the arena with `simsimd::SpatialSimilarity::dot` on `f16` slices,
    /// aggregating `MaxSim` per `item_id` (best score across `sub_index`es).
    ///
    /// Returns an empty vector when `limit == 0` or `query_f32.len() != self.dims`.
    #[must_use]
    pub fn search(
        &self,
        query_f32: &[f32],
        allowed: Option<&HashSet<Uuid>>,
        limit: usize,
    ) -> Vec<ArenaHit> {
        if limit == 0 || self.entries.is_empty() || query_f32.len() != self.dims {
            return Vec::new();
        }
        let query_f16 = encode_query_f16(query_f32);
        self.scan_maxsim_raw(&[query_f16], allowed, None, limit)
    }

    /// Searches the arena with `SigLIP` 2 sigmoid calibration and `MaxSim` aggregation,
    /// keeping only items whose calibrated score is `>= min_score`.
    #[must_use]
    pub fn search_with_calibration(
        &self,
        query_f32: &[f32],
        calibration: SiglipCalibration,
        min_score: f32,
        allowed: Option<&HashSet<Uuid>>,
        limit: usize,
    ) -> Vec<ArenaHit> {
        if limit == 0 || self.entries.is_empty() || query_f32.len() != self.dims {
            return Vec::new();
        }
        let query_f16 = encode_query_f16(query_f32);
        self.scan_maxsim_calibrated(&[query_f16], calibration, min_score, allowed, None, limit)
    }

    /// Multi-query `MaxSim` search across all `(query_sub_vector, candidate_sub_vector)` pairs.
    #[must_use]
    pub fn search_maxsim_multi(
        &self,
        queries_f32: &[Vec<f32>],
        allowed: Option<&HashSet<Uuid>>,
        exclude_item: Option<Uuid>,
        limit: usize,
    ) -> Vec<ArenaHit> {
        if limit == 0 || self.entries.is_empty() || queries_f32.is_empty() {
            return Vec::new();
        }
        let encoded: Vec<Vec<SimdF16>> = queries_f32
            .iter()
            .filter(|q| q.len() == self.dims)
            .map(|q| encode_query_f16(q))
            .collect();
        if encoded.is_empty() {
            return Vec::new();
        }
        self.scan_maxsim_raw(&encoded, allowed, exclude_item, limit)
    }

    /// Multi-query `MaxSim` search applying `SigLIP` 2 sigmoid calibration and `min_score` cutoff.
    #[must_use]
    pub fn search_maxsim_multi_calibrated(
        &self,
        queries_f32: &[Vec<f32>],
        calibration: SiglipCalibration,
        min_score: f32,
        allowed: Option<&HashSet<Uuid>>,
        exclude_item: Option<Uuid>,
        limit: usize,
    ) -> Vec<ArenaHit> {
        if limit == 0 || self.entries.is_empty() || queries_f32.is_empty() {
            return Vec::new();
        }
        let encoded: Vec<Vec<SimdF16>> = queries_f32
            .iter()
            .filter(|q| q.len() == self.dims)
            .map(|q| encode_query_f16(q))
            .collect();
        if encoded.is_empty() {
            return Vec::new();
        }
        self.scan_maxsim_calibrated(
            &encoded,
            calibration,
            min_score,
            allowed,
            exclude_item,
            limit,
        )
    }

    fn scan_maxsim_raw(
        &self,
        queries_f16: &[Vec<SimdF16>],
        allowed: Option<&HashSet<Uuid>>,
        exclude_item: Option<Uuid>,
        limit: usize,
    ) -> Vec<ArenaHit> {
        let best_by_item = self.collect_best_dots(queries_f16, allowed, exclude_item);
        rank_and_truncate(best_by_item, limit)
    }

    fn scan_maxsim_calibrated(
        &self,
        queries_f16: &[Vec<SimdF16>],
        calibration: SiglipCalibration,
        min_score: f32,
        allowed: Option<&HashSet<Uuid>>,
        exclude_item: Option<Uuid>,
        limit: usize,
    ) -> Vec<ArenaHit> {
        let best_by_item = self.collect_best_dots(queries_f16, allowed, exclude_item);
        let mut calibrated: HashMap<Uuid, (f32, u32)> = HashMap::new();
        for (item_id, (raw_dot, sub_index)) in best_by_item {
            let score = calibration.calibrated_score(raw_dot);
            if score >= min_score {
                calibrated.insert(item_id, (score, sub_index));
            }
        }
        rank_and_truncate(calibrated, limit)
    }

    fn collect_best_dots(
        &self,
        queries_f16: &[Vec<SimdF16>],
        allowed: Option<&HashSet<Uuid>>,
        exclude_item: Option<Uuid>,
    ) -> HashMap<Uuid, (f32, u32)> {
        let mut best_by_item: HashMap<Uuid, (f32, u32)> = HashMap::new();
        for (slot, entry) in self.entries.iter().enumerate() {
            if exclude_item == Some(entry.item_id) {
                continue;
            }
            if let Some(filter) = allowed
                && !filter.contains(&entry.item_id)
            {
                continue;
            }

            let start = slot * self.dims;
            let row = &self.data[start..start + self.dims];
            let mut max_dot = f32::NEG_INFINITY;
            for q in queries_f16 {
                let dot = simsimd_dot_f16_f32(q, row);
                if dot > max_dot {
                    max_dot = dot;
                }
            }
            if !max_dot.is_finite() {
                continue;
            }

            best_by_item
                .entry(entry.item_id)
                .and_modify(|cur| {
                    if max_dot > cur.0
                        || (max_dot.total_cmp(&cur.0).is_eq() && entry.sub_index < cur.1)
                    {
                        *cur = (max_dot, entry.sub_index);
                    }
                })
                .or_insert((max_dot, entry.sub_index));
        }
        best_by_item
    }
}

/// Computes the hardware-accelerated `f16` dot product using `simsimd`.
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn simsimd_dot_f16_f32(a: &[SimdF16], b: &[SimdF16]) -> f32 {
    SimdF16::dot(a, b).unwrap_or(f64::NAN) as f32
}

fn encode_query_f16(query_f32: &[f32]) -> Vec<SimdF16> {
    query_f32
        .iter()
        .map(|&v| SimdF16(HalfF16::from_f32(v).to_bits()))
        .collect()
}

fn write_le_f16_bytes(dst: &mut [SimdF16], bytes: &[u8]) {
    for (slot, &pair) in dst.iter_mut().zip(bytes.as_chunks::<2>().0) {
        *slot = SimdF16(u16::from_le_bytes(pair));
    }
}

fn write_f32_as_f16(dst: &mut [SimdF16], values: &[f32]) {
    for (slot, &v) in dst.iter_mut().zip(values.iter()) {
        *slot = SimdF16(HalfF16::from_f32(v).to_bits());
    }
}

fn rank_and_truncate(scores: HashMap<Uuid, (f32, u32)>, limit: usize) -> Vec<ArenaHit> {
    let mut hits: Vec<ArenaHit> = scores
        .into_iter()
        .map(|(item_id, (score, best_sub_index))| ArenaHit {
            item_id,
            score,
            best_sub_index,
        })
        .collect();

    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.item_id.cmp(&b.item_id))
    });
    hits.truncate(limit);
    hits
}
