//! Bounded LRU thumbnail cache (`LruThumbCache`) with strict VRAM budgeting,
//! `RGBA → BGRA` channel conversion for GPUI's `RenderImage`, in-flight deduplication,
//! viewport protection, and explicit `App::drop_image` eviction.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use gpui::{Context, RenderImage, Window};
use image::imageops::FilterType;
use image::{Frame, ImageFormat};
use uuid::Uuid;

use crate::bridge::{CancellableOp, DaemonBridge, ThumbFetchError};

/// Default maximum number of decoded BGRA thumbnails retained in GPU sprite atlas (~35–45 MiB).
pub const DEFAULT_THUMB_LRU_CAPACITY: usize = 72;

/// Dedicated LRU capacity for `96×96` BGRA face avatar crops (`160 × 36 KiB ≈ 5.6 MiB` max),
/// kept separate from grid thumbnails so `PeopleModal` never thrashes or evicts main grid cards.
pub const DEFAULT_FACE_CROP_LRU_CAPACITY: usize = 160;

/// Longest edge (pixels) decoded for grid card thumbnails to bound VRAM footprint.
pub const GRID_THUMB_MAX_EDGE: u32 = 384;

/// Cache key uniquely identifying a thumbnail revision for an item.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ThumbCacheKey {
    /// Item `UUIDv7`.
    pub item_id: Uuid,
    /// Content-addressed `file_entries.thumb_key` (changes automatically if file changes).
    pub thumb_key: String,
}

impl ThumbCacheKey {
    /// Constructs a new thumbnail cache key.
    #[must_use]
    pub fn new(item_id: Uuid, thumb_key: impl Into<String>) -> Self {
        Self {
            item_id,
            thumb_key: thumb_key.into(),
        }
    }
}

/// Decodes raw `.webp` bytes into a GPUI [`RenderImage`] in **BGRA8** pixel order,
/// applying an upper-focal crop for tall portraits (`h/w > 1.15`, e.g. 9:16 stories) so
/// card thumbnails preserve faces instead of center-cropping them off, and downscaling to
/// `max_edge` so GPU texture memory stays strictly bounded.
pub fn decode_webp_to_render_image(bytes: &[u8], max_edge: u32) -> Result<Arc<RenderImage>, String> {
    let img = image::load_from_memory_with_format(bytes, ImageFormat::WebP)
        .map_err(|err| format!("webp decode failed: {err}"))?;
    let framed = apply_portrait_upper_focal_crop(img);
    Ok(encode_dynamic_to_bgra_render_image(framed, max_edge))
}

/// Decodes high-resolution preview bytes (WebP or standard image formats) into a GPUI
/// [`RenderImage`] in **BGRA8** pixel order **without** cropping, preserving the full aspect
/// ratio for Quick Look / Lightbox (`ObjectFit::Contain`).
pub fn decode_webp_preview_uncropped(
    bytes: &[u8],
    max_edge: u32,
) -> Result<Arc<RenderImage>, String> {
    let img = image::load_from_memory_with_format(bytes, ImageFormat::WebP)
        .or_else(|_| image::load_from_memory(bytes))
        .map_err(|err| format!("preview decode failed: {err}"))?;
    Ok(encode_dynamic_to_bgra_render_image(img, max_edge))
}

fn apply_portrait_upper_focal_crop(img: image::DynamicImage) -> image::DynamicImage {
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 || u64::from(h) * 100 <= u64::from(w) * 115 {
        return img;
    }
    // Crop tall portraits to an ~1.18:1 landscape-friendly region anchored ~18% from the top
    // so faces/upper torsos stay framed when `ObjectFit::Cover` fills a card stage.
    let target_h = u32::try_from(((u64::from(w) * 85) / 100).clamp(1, u64::from(h))).unwrap_or(h);
    let slack = h.saturating_sub(target_h);
    let y_offset = u32::try_from((u64::from(slack) * 18) / 100).unwrap_or(0);
    img.crop_imm(0, y_offset, w, target_h)
}

fn encode_dynamic_to_bgra_render_image(img: image::DynamicImage, max_edge: u32) -> Arc<RenderImage> {
    let max_edge = max_edge.max(1);
    let resized = if img.width() > max_edge || img.height() > max_edge {
        img.resize(max_edge, max_edge, FilterType::Triangle)
    } else {
        img
    };

    let mut rgba = resized.to_rgba8();
    // GPUI's `RenderImage` expects BGRA8 pixel order (matching gpui::platform::decode_animated_frames).
    for pixel in rgba.as_chunks_mut::<4>().0 {
        pixel.swap(0, 2);
    }

    Arc::new(RenderImage::new(vec![Frame::new(rgba)]))
}

/// Lookup status returned by [`LruThumbStore`] / [`ThumbCacheEntity`].
#[derive(Debug, Clone)]
pub enum ThumbLookup<T = Arc<RenderImage>> {
    /// Decoded texture is ready in cache.
    Ready(T),
    /// Currently fetching/decoding in the background (deduplicated).
    Loading,
    /// Daemon confirmed thumbnail does not exist or failed permanently.
    Missing,
}

#[derive(Debug, Clone)]
enum StoredEntry<T> {
    Ready { value: T, last_used: u64 },
    Missing { last_used: u64 },
}

impl<T> StoredEntry<T> {
    const fn last_used(&self) -> u64 {
        match self {
            Self::Ready { last_used, .. } | Self::Missing { last_used } => *last_used,
        }
    }

    fn touch(&mut self, tick: u64) {
        match self {
            Self::Ready { last_used, .. } | Self::Missing { last_used } => *last_used = tick,
        }
    }
}

/// Pure, deterministic LRU thumbnail store with in-flight deduplication and viewport pinning.
///
/// Evicted `Ready` values are returned explicitly to callers so GPU textures are released via
/// `cx.drop_image(...)`.
#[derive(Debug)]
pub struct LruThumbStore<T> {
    capacity: usize,
    tick: u64,
    entries: HashMap<ThumbCacheKey, StoredEntry<T>>,
    in_flight: HashSet<ThumbCacheKey>,
    viewport_pinned: HashSet<ThumbCacheKey>,
}

impl<T: Clone> LruThumbStore<T> {
    /// Creates a new LRU store retaining at most `capacity` ready textures (outside viewport pins).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            tick: 0,
            entries: HashMap::new(),
            in_flight: HashSet::new(),
            viewport_pinned: HashSet::new(),
        }
    }

    /// Returns the number of `Ready` textures currently retained.
    #[must_use]
    pub fn ready_len(&self) -> usize {
        self.entries
            .values()
            .filter(|e| matches!(e, StoredEntry::Ready { .. }))
            .count()
    }

    /// Returns the number of deduplicated in-flight requests.
    #[must_use]
    pub fn in_flight_len(&self) -> usize {
        self.in_flight.len()
    }

    /// Updates the set of keys currently visible in the viewport (protected from LRU eviction).
    pub fn set_viewport_keys(&mut self, keys: HashSet<ThumbCacheKey>) {
        self.viewport_pinned = keys;
    }

    /// Looks up `key`, marking it recently used if present.
    ///
    /// Returns `(lookup_state, should_spawn_fetch)`.
    pub fn lookup_or_begin(&mut self, key: &ThumbCacheKey) -> (ThumbLookup<T>, bool) {
        self.tick = self.tick.saturating_add(1);
        let now = self.tick;
        if let Some(entry) = self.entries.get_mut(key) {
            entry.touch(now);
            return match entry {
                StoredEntry::Ready { value, .. } => (ThumbLookup::Ready(value.clone()), false),
                StoredEntry::Missing { .. } => (ThumbLookup::Missing, false),
            };
        }
        if self.in_flight.contains(key) {
            return (ThumbLookup::Loading, false);
        }
        self.in_flight.insert(key.clone());
        (ThumbLookup::Loading, true)
    }

    /// Completes an in-flight request with a decoded texture, returning any evicted textures.
    pub fn finish_ready(&mut self, key: ThumbCacheKey, value: T) -> Vec<T> {
        self.in_flight.remove(&key);
        self.tick = self.tick.saturating_add(1);
        let now = self.tick;
        let mut evicted = Vec::new();
        if let Some(StoredEntry::Ready { value: old, .. }) =
            self.entries
                .insert(key, StoredEntry::Ready { value, last_used: now })
        {
            evicted.push(old);
        }
        evicted.extend(self.evict_overflow());
        evicted
    }

    /// Marks an in-flight request as missing/unavailable (negative cache to prevent 404 storms).
    pub fn finish_missing(&mut self, key: ThumbCacheKey) {
        self.in_flight.remove(&key);
        self.tick = self.tick.saturating_add(1);
        self.entries.insert(
            key,
            StoredEntry::Missing {
                last_used: self.tick,
            },
        );
    }

    /// Clears a transient error so the key can be retried later (e.g. after reconnect).
    pub fn finish_transient_error(&mut self, key: &ThumbCacheKey) {
        self.in_flight.remove(key);
    }

    /// Invalidates any negative (`Missing` / 404) cache entries for `item_id` so newly
    /// generated thumbnails (e.g. once a `PROCESSANDO` item finishes Tier 1) are fetched
    /// automatically without clearing valid textures.
    pub fn invalidate_missing_for_item(&mut self, item_id: Uuid) -> usize {
        let before = self.entries.len();
        self.entries
            .retain(|k, v| !(k.item_id == item_id && matches!(v, StoredEntry::Missing { .. })));
        before.saturating_sub(self.entries.len())
    }

    /// Invalidates all negative (`Missing` / 404) entries across the store (e.g. on reconnect).
    pub fn invalidate_all_missing(&mut self) -> usize {
        let before = self.entries.len();
        self.entries
            .retain(|_, v| !matches!(v, StoredEntry::Missing { .. }));
        before.saturating_sub(self.entries.len())
    }

    /// Evicts all cached textures whose `thumb_key` starts with `prefix` (e.g. `"child:"` when
    /// exiting a bundle drill-down folder), returning every `Ready` handle for `cx.drop_image`.
    pub fn clear_prefix(&mut self, prefix: &str) -> Vec<T> {
        self.in_flight.retain(|k| !k.thumb_key.starts_with(prefix));
        self.viewport_pinned
            .retain(|k| !k.thumb_key.starts_with(prefix));
        let keys: Vec<ThumbCacheKey> = self
            .entries
            .keys()
            .filter(|k| k.thumb_key.starts_with(prefix))
            .cloned()
            .collect();
        let mut dropped = Vec::new();
        for key in keys {
            if let Some(StoredEntry::Ready { value, .. }) = self.entries.remove(&key) {
                dropped.push(value);
            }
        }
        dropped
    }

    /// Evicts all cached textures (e.g. on view/search switch or window hide), returning every
    /// `Ready` handle for explicit GPU `drop_image` release.
    pub fn clear_all(&mut self) -> Vec<T> {
        self.in_flight.clear();
        self.viewport_pinned.clear();
        let mut dropped = Vec::new();
        for (_, entry) in self.entries.drain() {
            if let StoredEntry::Ready { value, .. } = entry {
                dropped.push(value);
            }
        }
        dropped
    }

    fn evict_overflow(&mut self) -> Vec<T> {
        let mut evicted = Vec::new();
        while self.ready_len() > self.capacity {
            // Prefer evicting the least-recently-used Ready entry NOT currently in the viewport.
            let candidate = self
                .entries
                .iter()
                .filter(|(k, v)| {
                    matches!(v, StoredEntry::Ready { .. }) && !self.viewport_pinned.contains(*k)
                })
                .min_by_key(|(_, v)| v.last_used())
                .map(|(k, _)| k.clone());

            let Some(victim_key) = candidate else {
                // Every ready entry is currently visible in the viewport; do not thrash visible cards.
                break;
            };
            if let Some(StoredEntry::Ready { value, .. }) = self.entries.remove(&victim_key) {
                evicted.push(value);
            }
        }
        evicted
    }
}

/// Optional test/diagnostic hook invoked whenever a texture is explicitly dropped from GPU memory.
pub type DropHook = Arc<dyn Fn(&Arc<RenderImage>) + Send + Sync>;

/// GPUI entity managing asynchronous `.webp` thumbnail loading, LRU eviction, and `drop_image`.
pub struct ThumbCacheEntity {
    store: LruThumbStore<Arc<RenderImage>>,
    in_flight_ops: HashMap<ThumbCacheKey, CancellableOp>,
    generation: u64,
    face_store: LruThumbStore<Arc<RenderImage>>,
    face_in_flight: HashMap<ThumbCacheKey, CancellableOp>,
    face_generation: u64,
    drop_hook: Option<DropHook>,
}

impl ThumbCacheEntity {
    /// Creates a new bounded thumbnail cache entity.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            store: LruThumbStore::new(capacity),
            in_flight_ops: HashMap::new(),
            generation: 0,
            face_store: LruThumbStore::new(DEFAULT_FACE_CROP_LRU_CAPACITY),
            face_in_flight: HashMap::new(),
            face_generation: 0,
            drop_hook: None,
        }
    }

    /// Attaches a callback notified on every GPU `drop_image` eviction (used in tests).
    #[must_use]
    pub fn with_drop_hook(mut self, hook: DropHook) -> Self {
        self.drop_hook = Some(hook);
        self
    }

    /// Replaces the `drop_image` eviction callback in place (used in tests).
    pub fn set_drop_hook(&mut self, hook: DropHook) {
        self.drop_hook = Some(hook);
    }

    /// Inserts a ready thumbnail directly into the store for headless lifecycle tests.
    #[cfg(test)]
    pub fn insert_ready_for_test(
        &mut self,
        key: ThumbCacheKey,
        image: Arc<RenderImage>,
        cx: &mut Context<Self>,
    ) {
        if key.thumb_key.starts_with("face:") {
            let _ = self.face_store.finish_ready(key, image);
        } else {
            let _ = self.store.finish_ready(key, image);
        }
        cx.notify();
    }

    /// Number of decoded textures currently held in the LRU cache.
    #[must_use]
    pub fn ready_len(&self) -> usize {
        self.store.ready_len() + self.face_store.ready_len()
    }

    /// Updates protected viewport keys so visible thumbnails are never evicted mid-scroll.
    pub fn set_viewport_keys(&mut self, keys: HashSet<ThumbCacheKey>) {
        self.store.set_viewport_keys(keys);
    }

    /// Updates protected viewport keys for visible `PeopleModal` / `SidebarView` face crops.
    pub fn set_face_viewport_keys(&mut self, keys: HashSet<ThumbCacheKey>) {
        self.face_store.set_viewport_keys(keys);
    }

    /// Invalidates any cached 404 (`Missing`) entry for `item_id` and notifies observers so
    /// cards stuck on a placeholder re-fetch as soon as `casierd` finishes generating the `.webp`.
    pub fn invalidate_missing_for_item(&mut self, item_id: Uuid, cx: &mut Context<Self>) -> bool {
        if self.store.invalidate_missing_for_item(item_id) > 0 {
            cx.notify();
            true
        } else {
            false
        }
    }

    /// Invalidates all cached 404 (`Missing`) entries (e.g. after SSE reconnect or batch refresh).
    pub fn invalidate_all_missing(&mut self, cx: &mut Context<Self>) -> usize {
        let removed = self.store.invalidate_all_missing();
        if removed > 0 {
            cx.notify();
        }
        removed
    }

    /// Looks up a thumbnail or schedules a deduplicated background fetch+decode via `bridge`.
    pub fn lookup_or_request(
        &mut self,
        key: ThumbCacheKey,
        bridge: Option<&Arc<DaemonBridge>>,
        cx: &mut Context<Self>,
    ) -> ThumbLookup<Arc<RenderImage>> {
        let (lookup, should_fetch) = self.store.lookup_or_begin(&key);
        if !should_fetch {
            return lookup;
        }

        let Some(bridge) = bridge else {
            self.store.finish_transient_error(&key);
            return ThumbLookup::Missing;
        };

        let cache_gen = self.generation;
        let (op, rx) = bridge.fetch_thumb_decoded(key.item_id, GRID_THUMB_MAX_EDGE);
        self.in_flight_ops.insert(key.clone(), op);

        cx.spawn(async move |this, cx| {
            let outcome = rx.recv().await;
            let _ = this.update(cx, |cache, cx| {
                cache.in_flight_ops.remove(&key);
                if cache.generation != cache_gen {
                    // Cache was cleared while this thumbnail was decoding: drop texture immediately!
                    if let Ok(Ok(img)) = outcome {
                        cache.drop_single(img, None, cx);
                    }
                    return;
                }
                match outcome {
                    Ok(Ok(img)) => {
                        let evicted = cache.store.finish_ready(key, img);
                        cache.drop_all(evicted, None, cx);
                        cx.notify();
                    }
                    Ok(Err(ThumbFetchError::NotFound)) => {
                        cache.store.finish_missing(key);
                        cx.notify();
                    }
                    Ok(Err(ThumbFetchError::Transient(_))) | Err(_) => {
                        cache.store.finish_transient_error(&key);
                    }
                }
            });
        })
        .detach();

        ThumbLookup::Loading
    }

    /// Looks up a thumbnail for a bundle child file (`child:<rel_path>`) or schedules a
    /// deduplicated background fetch+decode via `GET /v1/items/{id}/child-preview`.
    pub fn lookup_or_request_bundle_child(
        &mut self,
        bundle_id: Uuid,
        rel_path: &str,
        max_edge: u32,
        bridge: Option<&Arc<DaemonBridge>>,
        cx: &mut Context<Self>,
    ) -> ThumbLookup<Arc<RenderImage>> {
        let key = ThumbCacheKey::new(bundle_id, format!("child:{rel_path}"));
        let (lookup, should_fetch) = self.store.lookup_or_begin(&key);
        if !should_fetch {
            return lookup;
        }

        let Some(bridge) = bridge else {
            self.store.finish_transient_error(&key);
            return ThumbLookup::Missing;
        };

        let cache_gen = self.generation;
        let (op, rx) = bridge.fetch_bundle_child_preview_decoded(
            bundle_id,
            rel_path.to_owned(),
            max_edge,
            true,
        );
        self.in_flight_ops.insert(key.clone(), op);

        cx.spawn(async move |this, cx| {
            let outcome = rx.recv().await;
            let _ = this.update(cx, |cache, cx| {
                cache.in_flight_ops.remove(&key);
                if cache.generation != cache_gen {
                    if let Ok(Ok(img)) = outcome {
                        cache.drop_single(img, None, cx);
                    }
                    return;
                }
                match outcome {
                    Ok(Ok(img)) => {
                        let evicted = cache.store.finish_ready(key, img);
                        cache.drop_all(evicted, None, cx);
                        cx.notify();
                    }
                    Ok(Err(ThumbFetchError::NotFound)) => {
                        cache.store.finish_missing(key);
                        cx.notify();
                    }
                    Ok(Err(ThumbFetchError::Transient(_))) | Err(_) => {
                        cache.store.finish_transient_error(&key);
                    }
                }
            });
        })
        .detach();

        ThumbLookup::Loading
    }

    /// Releases all cached bundle-child textures (`"child:"`) via `cx.drop_image(...)` and
    /// aborts in-flight child preview decodes when leaving a bundle folder or closing filmstrip.
    pub fn clear_bundle_children(
        &mut self,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        self.in_flight_ops
            .retain(|k, _| !k.thumb_key.starts_with("child:"));
        let evicted = self.store.clear_prefix("child:");
        if !evicted.is_empty() {
            self.drop_all(evicted, window, cx);
            cx.notify();
        }
    }

    /// Looks up a cached `96×96` face avatar crop (`GET /v1/faces/{id}/crop`) or starts a
    /// deduplicated background decode off the UI thread inside the dedicated `face_store` LRU.
    pub fn lookup_or_request_face_crop(
        &mut self,
        face_id: Uuid,
        bridge: Option<&Arc<DaemonBridge>>,
        cx: &mut Context<Self>,
    ) -> ThumbLookup<Arc<RenderImage>> {
        let key = ThumbCacheKey::new(face_id, "face:crop".to_owned());
        let (lookup, should_fetch) = self.face_store.lookup_or_begin(&key);
        if !should_fetch {
            return lookup;
        }

        let Some(bridge) = bridge else {
            self.face_store.finish_transient_error(&key);
            return ThumbLookup::Missing;
        };

        let face_gen = self.face_generation;
        let (op, rx) = bridge.fetch_face_crop_decoded(face_id);
        self.face_in_flight.insert(key.clone(), op);

        cx.spawn(async move |this, cx| {
            let outcome = rx.recv().await;
            let _ = this.update(cx, |cache, cx| {
                cache.face_in_flight.remove(&key);
                if cache.face_generation != face_gen {
                    if let Ok(Ok(img)) = outcome {
                        cache.drop_single(img, None, cx);
                    }
                    return;
                }
                match outcome {
                    Ok(Ok(img)) => {
                        let evicted = cache.face_store.finish_ready(key, img);
                        cache.drop_all(evicted, None, cx);
                        cx.notify();
                    }
                    Ok(Err(ThumbFetchError::NotFound)) => {
                        cache.face_store.finish_missing(key);
                        cx.notify();
                    }
                    Ok(Err(ThumbFetchError::Transient(_))) | Err(_) => {
                        cache.face_store.finish_transient_error(&key);
                    }
                }
            });
        })
        .detach();

        ThumbLookup::Loading
    }

    /// Explicitly drops all cached `"face:"` avatar crop textures via `cx.drop_image(...)`
    /// (invoked when closing `PeopleModal` to keep VRAM bounded).
    pub fn clear_face_crops(
        &mut self,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        self.face_generation = self.face_generation.saturating_add(1);
        self.face_in_flight.clear();
        let evicted = self.face_store.clear_all();
        if !evicted.is_empty() {
            self.drop_all(evicted, window, cx);
            cx.notify();
        }
    }

    /// Releases all cached GPU textures via `cx.drop_image(...)` and aborts in-flight decodes.
    ///
    /// Invoked when switching views/searches or hiding the window.
    pub fn clear_all(&mut self, window: Option<&mut Window>, cx: &mut Context<Self>) {
        self.generation = self.generation.saturating_add(1);
        self.face_generation = self.face_generation.saturating_add(1);
        // Dropping CancellableOp values aborts all in-flight Tokio fetch/decode tasks.
        self.in_flight_ops.clear();
        self.face_in_flight.clear();
        let mut evicted = self.store.clear_all();
        evicted.extend(self.face_store.clear_all());
        self.drop_all(evicted, window, cx);
        cx.notify();
    }

    fn drop_single(
        &self,
        img: Arc<RenderImage>,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        if let Some(ref hook) = self.drop_hook {
            hook(&img);
        }
        cx.drop_image(img, window);
    }

    fn drop_all(
        &self,
        images: Vec<Arc<RenderImage>>,
        mut window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        for img in images {
            if let Some(ref hook) = self.drop_hook {
                hook(&img);
            }
            cx.drop_image(img, window.as_deref_mut());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use gpui::{AppContext, TestAppContext};
    use image::{DynamicImage, Rgba, RgbaImage};

    use super::*;

    fn encode_solid_webp(r: u8, g: u8, b: u8, a: u8, width: u32, height: u32) -> Vec<u8> {
        let mut rgba = RgbaImage::new(width, height);
        for pixel in rgba.pixels_mut() {
            *pixel = Rgba([r, g, b, a]);
        }
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::ImageRgba8(rgba)
            .write_to(&mut buf, ImageFormat::WebP)
            .expect("encode lossless webp");
        buf.into_inner()
    }

    #[test]
    fn decode_webp_converts_rgba_red_to_bgra_without_channel_swap_bug() {
        // Pure red #FF0000 (R=255, G=0, B=0, A=255) encoded as WebP.
        let webp = encode_solid_webp(255, 0, 0, 255, 16, 16);
        let render_img = decode_webp_to_render_image(&webp, 384).expect("decode webp");
        let bytes = render_img.as_bytes(0).expect("frame 0 BGRA bytes");
        assert_eq!(bytes.len(), 16 * 16 * 4);
        // In GPUI BGRA8 format: byte[0]=B (0), byte[1]=G (0), byte[2]=R (255), byte[3]=A (255).
        assert_eq!(
            &bytes[0..4],
            &[0, 0, 255, 255],
            "red #FF0000 must decode to BGRA [0, 0, 255, 255] so it never renders blue"
        );
    }

    #[test]
    fn decode_webp_downscales_oversized_image_to_max_edge() {
        let webp = encode_solid_webp(16, 185, 129, 255, 512, 256);
        let render_img = decode_webp_to_render_image(&webp, 128).expect("decode webp");
        let sz = render_img.size(0);
        assert_eq!(sz.width.0, 128);
        assert_eq!(sz.height.0, 64);
    }

    #[test]
    fn lru_store_deduplicates_inflight_protects_viewport_and_evicts_oldest() {
        let mut store: LruThumbStore<u32> = LruThumbStore::new(2);
        let k1 = ThumbCacheKey::new(Uuid::now_v7(), "a1");
        let k2 = ThumbCacheKey::new(Uuid::now_v7(), "a2");
        let k3 = ThumbCacheKey::new(Uuid::now_v7(), "a3");

        // Deduplication of in-flight requests.
        let (st1, spawn1) = store.lookup_or_begin(&k1);
        assert!(matches!(st1, ThumbLookup::Loading));
        assert!(spawn1);
        let (st1_dup, spawn1_dup) = store.lookup_or_begin(&k1);
        assert!(matches!(st1_dup, ThumbLookup::Loading));
        assert!(!spawn1_dup);
        assert_eq!(store.in_flight_len(), 1);

        assert_eq!(store.finish_ready(k1.clone(), 101), Vec::<u32>::new());
        let (_, spawn2) = store.lookup_or_begin(&k2);
        assert!(spawn2);
        assert_eq!(store.finish_ready(k2.clone(), 102), Vec::<u32>::new());

        // Pin k1 in viewport so k2 (not k1!) gets evicted when k3 arrives even though k1 is older.
        store.set_viewport_keys(HashSet::from([k1.clone()]));
        let (_, spawn3) = store.lookup_or_begin(&k3);
        assert!(spawn3);
        let evicted = store.finish_ready(k3.clone(), 103);
        assert_eq!(evicted, vec![102]);
        assert_eq!(store.ready_len(), 2);

        // Clear all releases remaining textures (k1 + k3).
        let mut dropped = store.clear_all();
        dropped.sort_unstable();
        assert_eq!(dropped, vec![101, 103]);
        assert_eq!(store.ready_len(), 0);
    }

    #[gpui::test]
    fn thumb_cache_entity_invokes_drop_image_on_lru_eviction_and_clear(cx: &mut TestAppContext) {
        let dropped_count = Arc::new(AtomicUsize::new(0));
        let hook_counter = dropped_count.clone();
        let hook: DropHook = Arc::new(move |_img| {
            hook_counter.fetch_add(1, Ordering::SeqCst);
        });

        let cache = cx.new(|_| ThumbCacheEntity::new(2).with_drop_hook(hook));
        let webp = encode_solid_webp(245, 158, 11, 255, 8, 8);
        let img1 = decode_webp_to_render_image(&webp, 32).unwrap();
        let img2 = decode_webp_to_render_image(&webp, 32).unwrap();
        let img3 = decode_webp_to_render_image(&webp, 32).unwrap();

        let k1 = ThumbCacheKey::new(Uuid::now_v7(), "t1");
        let k2 = ThumbCacheKey::new(Uuid::now_v7(), "t2");
        let k3 = ThumbCacheKey::new(Uuid::now_v7(), "t3");

        cache.update(cx, |c, cx| {
            let e1 = c.store.finish_ready(k1, img1);
            c.drop_all(e1, None, cx);
            let e2 = c.store.finish_ready(k2, img2);
            c.drop_all(e2, None, cx);
            assert_eq!(dropped_count.load(Ordering::SeqCst), 0);

            // 3rd insert exceeds capacity=2 -> must drop_image oldest (1 eviction).
            let e3 = c.store.finish_ready(k3, img3);
            c.drop_all(e3, None, cx);
            assert_eq!(dropped_count.load(Ordering::SeqCst), 1);

            // Clearing on view/search switch must drop_image remaining 2 textures.
            c.clear_all(None, cx);
            assert_eq!(dropped_count.load(Ordering::SeqCst), 3);
            assert_eq!(c.ready_len(), 0);
        });
    }

    #[test]
    fn decode_webp_portrait_uses_upper_focal_crop_while_preview_stays_uncropped() {
        // 9:16 portrait (100x200): upper half is red (#FF0000), bottom 40% is blue (#0000FF).
        let mut rgba = RgbaImage::new(100, 200);
        for (x, y, pixel) in rgba.enumerate_pixels_mut() {
            let _ = x;
            *pixel = if y < 120 {
                Rgba([255, 0, 0, 255])
            } else {
                Rgba([0, 0, 255, 255])
            };
        }
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::ImageRgba8(rgba)
            .write_to(&mut buf, ImageFormat::WebP)
            .expect("encode portrait webp");
        let bytes = buf.into_inner();

        // Card thumbnail decode applies upper-focal crop (100x85 anchored ~18% from top -> y=20..105, all red).
        let card_img = decode_webp_to_render_image(&bytes, 384).expect("decode card thumb");
        let card_sz = card_img.size(0);
        assert_eq!(card_sz.width.0, 100);
        assert_eq!(card_sz.height.0, 85);
        let card_bytes = card_img.as_bytes(0).expect("card frame");
        // Bottom row of cropped card should still be red (BGRA [0, 0, 255, 255]), NOT blue!
        let last_px = &card_bytes[card_bytes.len() - 4..];
        assert_eq!(last_px, &[0, 0, 255, 255]);

        // Quick Look preview decode keeps full uncropped portrait aspect (100x200) including bottom blue.
        let preview_img = decode_webp_preview_uncropped(&bytes, 1600).expect("decode preview");
        let prev_sz = preview_img.size(0);
        assert_eq!(prev_sz.width.0, 100);
        assert_eq!(prev_sz.height.0, 200);
        let prev_bytes = preview_img.as_bytes(0).expect("preview frame");
        // Bottom pixel of uncropped preview is blue -> BGRA [255, 0, 0, 255].
        let prev_last_px = &prev_bytes[prev_bytes.len() - 4..];
        assert_eq!(prev_last_px, &[255, 0, 0, 255]);
    }

    #[test]
    fn invalidate_missing_for_item_clears_negative_404_cache_without_dropping_ready() {
        let mut store: LruThumbStore<u32> = LruThumbStore::new(4);
        let item_pending = Uuid::now_v7();
        let item_ready = Uuid::now_v7();
        let k_pending = ThumbCacheKey::new(item_pending, "pending.webp");
        let k_ready = ThumbCacheKey::new(item_ready, "ready.webp");

        let (_, spawn1) = store.lookup_or_begin(&k_pending);
        assert!(spawn1);
        store.finish_missing(k_pending.clone());
        let (st, spawn2) = store.lookup_or_begin(&k_pending);
        assert!(matches!(st, ThumbLookup::Missing));
        assert!(!spawn2);

        let (_, _) = store.lookup_or_begin(&k_ready);
        let _ = store.finish_ready(k_ready.clone(), 42);

        // SSE ItemUpdated invalidates the 404 negative cache for item_pending only.
        assert_eq!(store.invalidate_missing_for_item(item_pending), 1);
        assert_eq!(store.ready_len(), 1);

        // Next lookup re-triggers fetch!
        let (st_after, spawn_after) = store.lookup_or_begin(&k_pending);
        assert!(matches!(st_after, ThumbLookup::Loading));
        assert!(spawn_after);
    }
}
