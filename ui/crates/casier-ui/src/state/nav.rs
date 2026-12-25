//! Navigation, active view, search mode, and sidebar metadata entity.

use std::path::PathBuf;

use casier_protocol::{
    CategoryMeta, ItemSort, ListPeopleResponse, ListView, MetaResponse, PersonSummary, SearchMode,
    TagMeta, UiLocale, ViewCounts,
};
use uuid::Uuid;

use crate::i18n;

/// Layout presentation mode for the central catalog pane.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ViewLayoutMode {
    /// Responsive multi-column card mosaic (`uniform_list`).
    #[default]
    Mosaic,
    /// Detailed single-column list rows with 2-line AI descriptions, clickable tags, and metadata.
    List,
}

/// Explorer thumbnail density / zoom level for Mosaic mode (`S | M | L`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MosaicDensity {
    /// Compact dense thumbnails (`S`).
    Small,
    /// Balanced default explorer cards (`M`).
    #[default]
    Medium,
    /// Large media-first cards (`L`).
    Large,
}

impl MosaicDensity {
    /// Minimum card width used to compute responsive column count.
    #[must_use]
    pub const fn min_card_width(self) -> f32 {
        match self {
            Self::Small => 156.0,
            Self::Medium => 208.0,
            Self::Large => 272.0,
        }
    }

    /// Fixed uniform outer height of every Mosaic card at this zoom level.
    #[must_use]
    pub const fn card_height(self) -> f32 {
        match self {
            Self::Small => 186.0,
            Self::Medium => 236.0,
            Self::Large => 292.0,
        }
    }

    /// Fixed top visual thumbnail stage height (~75–80% of total card height).
    #[must_use]
    pub const fn stage_height(self) -> f32 {
        match self {
            Self::Small => 140.0,
            Self::Medium => 184.0,
            Self::Large => 236.0,
        }
    }

    /// Compact toolbar button label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Small => "S",
            Self::Medium => "M",
            Self::Large => "L",
        }
    }
}

/// Active drill-down navigation state when browsing inside a folder bundle in `GridView`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleBrowseState {
    /// Parent bundle item UUID.
    pub item_id: Uuid,
    /// Display title of the bundle folder.
    pub bundle_title: String,
    /// Readable parent category folder name shown as the root breadcrumb segment.
    pub category_label: String,
    /// Normalized forward-slash relative path inside the bundle (`""` for bundle root).
    pub subpath: String,
}

/// Active navigation destination in the left rail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NavDestination {
    /// One of the four primary workflow views (`Recentes`, `Carência / Revisão`, `Chat-Inbox`, `Duplicatas`).
    Flow(ListView),
    /// A configured library category folder selected by slug.
    Category(String),
}

impl Default for NavDestination {
    fn default() -> Self {
        Self::Flow(ListView::Recent)
    }
}

/// Quick sub-filter shown inside the `Carência / Revisão` view.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReviewSubfilter {
    /// Both cooling and needs-review items.
    #[default]
    All,
    /// Only items currently in cooling period (`status=cooling`).
    Cooling,
    /// Only items awaiting manual review (`status=needs_review`).
    NeedsReview,
}

impl ReviewSubfilter {
    /// Localized display label for quick filter chips.
    #[must_use]
    pub const fn label(self, locale: UiLocale) -> &'static str {
        let s = i18n::strings(locale);
        match self {
            Self::All => s.subfilter_all,
            Self::Cooling => s.subfilter_cooling,
            Self::NeedsReview => s.subfilter_needs_review,
        }
    }
}

/// Seed source for an active `Similares` view (existing item or dropped local image file).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SimilarSeed {
    /// Existing tracked item (`POST /v1/search/similar/{id}`).
    Item(Uuid),
    /// External local image dropped onto Omni-Search (`POST /v1/search/similar-file`).
    File(PathBuf),
}

/// Anchor describing an active `Similares` view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimilarAnchor {
    /// Seed item `UUIDv7` or external local file path.
    pub seed: SimilarSeed,
    /// Display title shown in the contextual grid banner.
    pub title: String,
}

/// Compact transient feedback toast rendered in the shell chrome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToastMessage {
    /// `true` for success (`#10B981`), `false` for error (`#EF4444`).
    pub ok: bool,
    /// Concise status message.
    pub text: String,
}

/// GPUI entity owning sidebar selection, search parameters, overlays, and `GET /v1/meta` counters.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct NavEntity {
    pub locale: UiLocale,
    pub destination: NavDestination,
    pub review_subfilter: ReviewSubfilter,
    pub layout_mode: ViewLayoutMode,
    pub mosaic_density: MosaicDensity,
    pub sort_order: ItemSort,
    pub browse_bundle: Option<BundleBrowseState>,
    pub active_tag: Option<String>,
    pub active_person: Option<PersonSummary>,
    pub people: Vec<PersonSummary>,
    pub named_people_count: usize,
    pub unnamed_people_count: usize,
    pub faces_enabled: bool,
    pub people_modal_open: bool,
    pub search_query: String,
    pub search_mode: SearchMode,
    pub similar_source: Option<SimilarAnchor>,
    pub categories: Vec<CategoryMeta>,
    pub top_tags: Vec<TagMeta>,
    pub reserved_tags: Vec<TagMeta>,
    pub counts: ViewCounts,
    pub search_result_count: Option<usize>,
    pub inspector_open: bool,
    pub quick_look_item_id: Option<Uuid>,
    pub settings_open: bool,
    pub capture_drawer_open: bool,
    pub move_picker_item_id: Option<Uuid>,
    pub toast: Option<ToastMessage>,
}

impl Default for NavEntity {
    fn default() -> Self {
        Self {
            locale: UiLocale::default(),
            destination: NavDestination::default(),
            review_subfilter: ReviewSubfilter::default(),
            layout_mode: ViewLayoutMode::default(),
            mosaic_density: MosaicDensity::default(),
            sort_order: ItemSort::Recent,
            browse_bundle: None,
            active_tag: None,
            active_person: None,
            people: Vec::new(),
            named_people_count: 0,
            unnamed_people_count: 0,
            faces_enabled: false,
            people_modal_open: false,
            search_query: String::new(),
            search_mode: SearchMode::All,
            similar_source: None,
            categories: Vec::new(),
            top_tags: Vec::new(),
            reserved_tags: Vec::new(),
            counts: ViewCounts::default(),
            search_result_count: None,
            inspector_open: false,
            quick_look_item_id: None,
            settings_open: false,
            capture_drawer_open: false,
            move_picker_item_id: None,
            toast: None,
        }
    }
}

impl NavEntity {
    /// Applies a `GET /v1/meta` snapshot updating categories, top tags, reserved tags, and sidebar counters.
    pub fn apply_meta(&mut self, meta: MetaResponse) {
        self.categories = meta.categories;
        self.top_tags = meta.top_tags;
        self.reserved_tags = meta.reserved_tags;
        self.counts = meta.counts;
    }

    /// Applies a `GET /v1/people` snapshot updating sidebar people list and unnamed review count.
    pub fn apply_people(&mut self, resp: ListPeopleResponse) {
        self.named_people_count = resp.named_count;
        self.unnamed_people_count = resp.unnamed_count;
        self.people = resp
            .people
            .into_iter()
            .filter(|p| !p.ignored && p.name.is_some())
            .collect();
        if let Some(ref active) = self.active_person
            && let Some(updated) = self.people.iter().find(|p| p.id == active.id)
        {
            self.active_person = Some(updated.clone());
        }
    }

    /// Sets or clears the active person filter, exiting any active Similar or bundle mode.
    pub fn set_person_filter(&mut self, person: Option<PersonSummary>) {
        self.active_person = person;
        self.similar_source = None;
        self.browse_bundle = None;
    }

    /// Toggles `person` as the active person filter.
    pub fn toggle_person_filter(&mut self, person: PersonSummary) {
        if self.active_person.as_ref().map(|p| p.id) == Some(person.id) {
            self.active_person = None;
        } else {
            self.active_person = Some(person);
        }
        self.similar_source = None;
        self.browse_bundle = None;
    }

    /// Returns non-zero configured `reserved_tags` that are not already in the top 18 sidebar tags.
    #[must_use]
    pub fn pinned_reserved_tags(&self) -> Vec<TagMeta> {
        self.reserved_tags
            .iter()
            .filter(|rt| rt.count > 0)
            .filter(|rt| !self.top_tags.iter().take(18).any(|tt| tt.slug == rt.slug))
            .cloned()
            .collect()
    }

    /// Selects a workflow view or category destination, exiting any active Similar or bundle drill-down mode.
    pub fn select(&mut self, destination: NavDestination) {
        self.destination = destination;
        self.similar_source = None;
        self.browse_bundle = None;
    }

    /// Enters drill-down explorer mode for a bundle folder.
    pub fn enter_bundle(&mut self, item_id: Uuid, bundle_title: String, category_label: String) {
        self.browse_bundle = Some(BundleBrowseState {
            item_id,
            bundle_title,
            category_label,
            subpath: String::new(),
        });
    }

    /// Navigates to a relative subpath inside the currently browsed bundle (`""` for bundle root).
    pub fn navigate_bundle_subpath(&mut self, subpath: String) {
        if let Some(ref mut b) = self.browse_bundle {
            b.subpath = subpath;
        }
    }

    /// Steps up one directory level inside the browsed bundle, or exits the bundle if already at root.
    /// Returns `true` when state changed, and `true` in the second tuple element if the bundle was exited.
    pub fn step_up_bundle(&mut self) -> (bool, bool) {
        let Some(ref mut b) = self.browse_bundle else {
            return (false, false);
        };
        if b.subpath.is_empty() {
            self.browse_bundle = None;
            (true, true)
        } else {
            match b.subpath.rsplit_once('/') {
                Some((parent, _)) => b.subpath = parent.to_owned(),
                None => b.subpath.clear(),
            }
            (true, false)
        }
    }

    /// Exits bundle drill-down mode completely. Returns `true` if a bundle was open.
    pub fn exit_bundle(&mut self) -> bool {
        self.browse_bundle.take().is_some()
    }

    /// Sets or clears the active `#tag` filter, exiting any active Similar or bundle mode.
    pub fn set_tag_filter(&mut self, tag: Option<String>) {
        self.active_tag = tag
            .map(|t| t.trim().trim_start_matches('#').to_owned())
            .filter(|t| !t.is_empty());
        self.similar_source = None;
        self.browse_bundle = None;
    }

    /// Toggles `tag` as the active tag filter.
    pub fn toggle_tag_filter(&mut self, tag: &str) {
        let normalized = tag.trim().trim_start_matches('#');
        if self.active_tag.as_deref() == Some(normalized) {
            self.active_tag = None;
        } else if !normalized.is_empty() {
            self.active_tag = Some(normalized.to_owned());
        }
        self.similar_source = None;
        self.browse_bundle = None;
    }

    /// Resolves a category slug to its human-readable folder name from `/v1/meta`.
    #[must_use]
    pub fn category_folder_label(&self, slug: &str) -> String {
        self.categories
            .iter()
            .find(|c| c.slug == slug)
            .map_or_else(|| slug.to_owned(), |c| c.folder.clone())
    }

    /// Returns whether an Omni-Search query or Similares view is currently active.
    #[must_use]
    pub fn is_search_or_similar_active(&self) -> bool {
        self.similar_source.is_some() || !self.search_query.trim().is_empty()
    }

    /// Opens Quick Look / Lightbox on `item_id`.
    pub fn open_quick_look(&mut self, item_id: Uuid) {
        self.quick_look_item_id = Some(item_id);
    }

    /// Closes Quick Look / Lightbox if open. Returns `true` if it was open.
    pub fn close_quick_look(&mut self) -> bool {
        self.quick_look_item_id.take().is_some()
    }

    /// Enters `Similares` mode anchored on `item_id`.
    pub fn enter_similar(&mut self, item_id: Uuid, title: String) {
        self.browse_bundle = None;
        self.similar_source = Some(SimilarAnchor {
            seed: SimilarSeed::Item(item_id),
            title,
        });
    }

    /// Enters `Similares` mode anchored on an externally dropped local image file.
    pub fn enter_similar_file(&mut self, path: PathBuf, title: String) {
        self.browse_bundle = None;
        self.similar_source = Some(SimilarAnchor {
            seed: SimilarSeed::File(path),
            title,
        });
    }

    /// Exits `Similares` mode if active. Returns `true` if state changed.
    pub fn exit_similar(&mut self) -> bool {
        self.similar_source.take().is_some()
    }

    /// Records a concise feedback toast.
    pub fn set_toast(&mut self, ok: bool, text: impl Into<String>) {
        self.toast = Some(ToastMessage {
            ok,
            text: text.into(),
        });
    }

    /// Returns the localized heading for the currently active view/category.
    #[must_use]
    pub fn active_heading(&self) -> String {
        let s = i18n::strings(self.locale);
        if let Some(ref sim) = self.similar_source {
            return format!("{} · {}", s.heading_similar_prefix, sim.title);
        }
        if !self.search_query.trim().is_empty() {
            return format!(
                "{} · \"{}\"",
                self.search_mode.as_str().to_ascii_uppercase(),
                self.search_query.trim()
            );
        }
        match &self.destination {
            NavDestination::Flow(ListView::Recent) => {
                format!("{} / {}", s.sidebar_section_flow, s.heading_recent)
            }
            NavDestination::Flow(ListView::Review) => {
                format!("{} / {}", s.sidebar_section_flow, s.heading_review)
            }
            NavDestination::Flow(ListView::Inbox) => {
                format!("{} / {}", s.sidebar_section_flow, s.heading_inbox)
            }
            NavDestination::Flow(ListView::Duplicates) => {
                format!("{} / {}", s.sidebar_section_flow, s.heading_duplicates)
            }
            NavDestination::Category(slug) => self
                .categories
                .iter()
                .find(|c| c.slug == *slug)
                .map_or_else(
                    || format!("LIBRARY / {slug}"),
                    |c| format!("{} / {}", s.sidebar_section_library, c.folder.to_ascii_uppercase()),
                ),
        }
    }

    /// Returns the live count for the currently selected view/category.
    #[must_use]
    pub fn active_count(&self) -> u64 {
        match &self.destination {
            NavDestination::Flow(ListView::Recent) => self.counts.recent,
            NavDestination::Flow(ListView::Review) => {
                self.counts.cooling.saturating_add(self.counts.needs_review)
            }
            NavDestination::Flow(ListView::Inbox) => self.counts.inbox,
            NavDestination::Flow(ListView::Duplicates) => self.counts.duplicates,
            NavDestination::Category(slug) => self
                .categories
                .iter()
                .find(|c| c.slug == *slug)
                .map_or(0, |c| c.count),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_reserved_tags_include_only_nonzero_tags_outside_top_18() {
        let mut nav = NavEntity::default();
        assert_eq!(nav.locale, UiLocale::En);
        assert_eq!(nav.active_heading(), "FLOW / RECENT");

        nav.locale = UiLocale::PtBr;
        assert_eq!(nav.active_heading(), "FLUXO / RECENTES");

        nav.top_tags = (0..18)
            .map(|i| TagMeta {
                slug: format!("tag-{i}"),
                count: 100 - i,
            })
            .collect();
        nav.reserved_tags = vec![
            TagMeta {
                slug: "tag-2".to_owned(),
                count: 98,
            },
            TagMeta {
                slug: "nsfw".to_owned(),
                count: 18,
            },
            TagMeta {
                slug: "ecchi".to_owned(),
                count: 0,
            },
        ];

        let pinned = nav.pinned_reserved_tags();
        assert_eq!(pinned.len(), 1);
        assert_eq!(pinned[0].slug, "nsfw");
        assert_eq!(pinned[0].count, 18);
    }
}
