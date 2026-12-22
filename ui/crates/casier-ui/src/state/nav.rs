//! Navigation, active view, search mode, and sidebar metadata entity.

use casier_protocol::{CategoryMeta, ListView, MetaResponse, SearchMode, ViewCounts};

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
    /// Display label for quick filter chips.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "Todos",
            Self::Cooling => "Em Carência",
            Self::NeedsReview => "Revisão Manual",
        }
    }
}

/// GPUI entity owning sidebar selection, search parameters, and `GET /v1/meta` counters.
#[derive(Debug, Clone)]
pub struct NavEntity {
    pub destination: NavDestination,
    pub review_subfilter: ReviewSubfilter,
    pub search_query: String,
    pub search_mode: SearchMode,
    pub categories: Vec<CategoryMeta>,
    pub counts: ViewCounts,
    pub inspector_open: bool,
    pub capture_drawer_open: bool,
}

impl Default for NavEntity {
    fn default() -> Self {
        Self {
            destination: NavDestination::default(),
            review_subfilter: ReviewSubfilter::default(),
            search_query: String::new(),
            search_mode: SearchMode::All,
            categories: Vec::new(),
            counts: ViewCounts::default(),
            inspector_open: false,
            capture_drawer_open: false,
        }
    }
}

impl NavEntity {
    /// Applies a `GET /v1/meta` snapshot updating categories and sidebar counters.
    pub fn apply_meta(&mut self, meta: MetaResponse) {
        self.categories = meta.categories;
        self.counts = meta.counts;
    }

    /// Selects a workflow view or category destination.
    pub fn select(&mut self, destination: NavDestination) {
        self.destination = destination;
    }

    /// Returns the human-readable heading for the currently active view/category.
    #[must_use]
    pub fn active_heading(&self) -> String {
        if !self.search_query.trim().is_empty() {
            return format!(
                "BUSCA {} · \"{}\"",
                self.search_mode.as_str().to_ascii_uppercase(),
                self.search_query.trim()
            );
        }
        match &self.destination {
            NavDestination::Flow(ListView::Recent) => "FLUXO / RECENTES".to_owned(),
            NavDestination::Flow(ListView::Review) => "FLUXO / CARÊNCIA & REVISÃO".to_owned(),
            NavDestination::Flow(ListView::Inbox) => "FLUXO / CHAT-INBOX".to_owned(),
            NavDestination::Flow(ListView::Duplicates) => "FLUXO / DUPLICATAS (BLAKE3)".to_owned(),
            NavDestination::Category(slug) => self
                .categories
                .iter()
                .find(|c| c.slug == *slug)
                .map_or_else(
                    || format!("BIBLIOTECA / {slug}"),
                    |c| format!("BIBLIOTECA / {}", c.folder.to_ascii_uppercase()),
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
