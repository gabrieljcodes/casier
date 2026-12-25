//! Anti-race [`InspectorEntity`] for `GET /v1/items/{id}` detail loading and direct actions.
//!
//! Guarantees:
//! - Never dispatches HTTP requests while `inspector_open == false`.
//! - Uses monotonic `request_gen: u64` + [`CancellableOp`] (`AbortHandle`) so fast arrow-key
//!   navigation never flashes stale item details.
//! - Locks direct mutations (`Undo`, `Pin`, `Move`, `Reveal`) while in-flight.

use std::sync::Arc;

use casier_protocol::ItemDetail;
use gpui::Context;
use uuid::Uuid;

use crate::bridge::{CancellableOp, DaemonBridge};

/// In-flight direct action executing from the Inspector or shortcut bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorAction {
    /// `POST /v1/undo`
    Undo,
    /// `POST /v1/items/{id}/pin`
    Pin,
    /// `POST /v1/items/{id}/move`
    Move,
    /// `org.freedesktop.FileManager1.ShowItems`
    Reveal,
    /// Detached `xdg-open` in default desktop app
    OpenExternal,
    /// `POST /v1/items/{id}/transcribe`
    Transcribe,
}

/// GPUI entity storing the selected item's [`ItemDetail`] and action lock state.
pub struct InspectorEntity {
    pub detail: Option<ItemDetail>,
    pub requested_id: Option<Uuid>,
    pub loading: bool,
    pub error: Option<String>,
    pub action_in_flight: Option<InspectorAction>,
    request_gen: u64,
    active_op: Option<CancellableOp>,
}

impl Default for InspectorEntity {
    fn default() -> Self {
        Self::new()
    }
}

impl InspectorEntity {
    /// Creates an empty [`InspectorEntity`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            detail: None,
            requested_id: None,
            loading: false,
            error: None,
            action_in_flight: None,
            request_gen: 0,
            active_op: None,
        }
    }

    /// Returns the current monotonic request generation counter.
    #[must_use]
    pub const fn request_gen(&self) -> u64 {
        self.request_gen
    }

    /// Bumps generation and aborts any in-flight `GET /v1/items/{id}` request.
    pub fn bump_generation(&mut self) -> u64 {
        self.request_gen = self.request_gen.saturating_add(1);
        self.active_op = None;
        self.request_gen
    }

    /// Loads `GET /v1/items/{id}` ONLY when `inspector_open` is `true`.
    ///
    /// When collapsed (`inspector_open == false`), aborts any pending fetch and performs zero I/O.
    pub fn load_if_open(
        &mut self,
        item_id: Option<Uuid>,
        inspector_open: bool,
        force_reload: bool,
        bridge: Option<Arc<DaemonBridge>>,
        cx: &mut Context<Self>,
    ) -> bool {
        if !inspector_open {
            self.bump_generation();
            self.loading = false;
            return false;
        }

        let Some(id) = item_id else {
            self.bump_generation();
            self.requested_id = None;
            self.detail = None;
            self.loading = false;
            self.error = None;
            cx.notify();
            return false;
        };

        if !force_reload
            && self.requested_id == Some(id)
            && (self.loading || self.detail.as_ref().is_some_and(|d| d.item.id == id))
        {
            return false;
        }

        let req_gen = self.bump_generation();
        self.requested_id = Some(id);
        self.error = None;

        let Some(bridge) = bridge else {
            self.loading = false;
            cx.notify();
            return false;
        };

        self.loading = true;
        cx.notify();

        let (op, rx) = bridge.fetch_item_detail(id);
        self.active_op = op;
        cx.spawn(async move |this, cx| {
            let Ok(outcome) = rx.recv().await else {
                return; // Aborted by newer selection.
            };
            let _ = this.update(cx, |insp, cx| {
                if insp.apply_detail_result(req_gen, outcome) {
                    cx.notify();
                }
            });
        })
        .detach();
        true
    }

    /// Applies a `GET /v1/items/{id}` response only if `req_gen == self.request_gen`.
    pub fn apply_detail_result(
        &mut self,
        req_gen: u64,
        res: Result<ItemDetail, String>,
    ) -> bool {
        if req_gen != self.request_gen {
            return false;
        }
        self.loading = false;
        self.active_op = None;
        match res {
            Ok(detail) => {
                self.error = None;
                self.requested_id = Some(detail.item.id);
                self.detail = Some(detail);
            }
            Err(err) => {
                self.error = Some(err);
            }
        }
        true
    }

    /// Directly replaces the cached detail (e.g. from `MoveResponse.item`).
    pub fn set_detail_direct(&mut self, detail: ItemDetail) {
        self.bump_generation();
        self.loading = false;
        self.error = None;
        self.requested_id = Some(detail.item.id);
        self.detail = Some(detail);
    }

    /// Updates pinned flag locally if the currently loaded detail matches `item_id`.
    pub fn set_pinned_local(&mut self, item_id: Uuid, pinned: bool) {
        if let Some(ref mut detail) = self.detail
            && detail.item.id == item_id
        {
            detail.item.pinned = pinned;
        }
    }
}

#[cfg(test)]
mod tests {
    use casier_protocol::{Item, ItemKind, ItemStatus};
    use gpui::{AppContext, TestAppContext};

    use super::*;

    fn sample_detail(id: Uuid, title: &str) -> ItemDetail {
        ItemDetail {
            item: Item {
                id,
                kind: ItemKind::Note,
                status: ItemStatus::Archived,
                title: title.to_owned(),
                summary: String::new(),
                body_text: "body".to_owned(),
                origin_url: None,
                referrer_url: None,
                origin_domain: None,
                category_slug: None,
                ai_confidence: None,
                pinned: false,
                mirror_md_path: None,
                transcript_source: None,
                transcript_lang: None,
                metadata_json: serde_json::json!({}),
                created_at: 1_700_000_000,
                updated_at: 1_700_000_000,
            },
            file: None,
            event: None,
            tags: Vec::new(),
            vectors: Vec::new(),
            relations: Vec::new(),
            ledger_ops: Vec::new(),
            sidecars: Vec::new(),
            transcript_source: None,
            transcript_lang: None,
            bundle_file_count: None,
            bundle_total_bytes: None,
            bundle_archetype: None,
            vlm_job_status: None,
            faces: Vec::new(),
        }
    }

    #[gpui::test]
    fn collapsed_inspector_never_dispatches_and_stale_gen_is_discarded(cx: &mut TestAppContext) {
        let insp = cx.new(|_| InspectorEntity::new());
        let id1 = Uuid::now_v7();
        let id2 = Uuid::now_v7();

        insp.update(cx, |state, cx| {
            // Collapsed -> zero fetch.
            let started = state.load_if_open(Some(id1), false, false, None, cx);
            assert!(!started);
            assert!(!state.loading);

            // Simulate gen1 vs gen2 race.
            let gen1 = state.bump_generation();
            let gen2 = state.bump_generation();
            assert!(!state.apply_detail_result(gen1, Ok(sample_detail(id1, "stale"))));
            assert!(state.detail.is_none());

            assert!(state.apply_detail_result(gen2, Ok(sample_detail(id2, "fresh"))));
            assert_eq!(
                state.detail.as_ref().map(|d| d.item.title.as_str()),
                Some("fresh")
            );
        });
    }
}
