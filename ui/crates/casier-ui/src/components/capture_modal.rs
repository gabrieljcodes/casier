//! Global `CaptureModal` (`Ctrl+N` — Link / Nota / Compromisso `.ics`) and compact
//! `InboxInlineComposer` docked exclusively in the `Chat-Inbox` view.

use std::sync::Arc;

use casier_protocol::{EventInput, InboxRequest, ItemDetail, ItemKind};
use gpui::{Context, Entity, EventEmitter, Subscription, Window, div, prelude::*, px};
use jiff::civil::{Date, DateTime};
use jiff::tz::TimeZone;

use crate::bridge::DaemonBridge;
use crate::components::{TextInput, TextInputEvent};
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size};

/// Active tab inside [`CaptureModal`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CaptureTab {
    /// Capture an HTTP(S) URL (`ItemKind::Link`).
    #[default]
    Link,
    /// Capture a plain-text note (`ItemKind::Note`).
    Note,
    /// Capture a calendar event exported as `.ics` (`ItemKind::Event`).
    Event,
}

impl CaptureTab {
    /// All tabs in UI display order.
    pub const ALL: &'static [Self] = &[Self::Link, Self::Note, Self::Event];

    /// Display label for the tab strip.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Link => "Link",
            Self::Note => "Nota",
            Self::Event => "Compromisso .ics",
        }
    }
}

/// Events emitted by [`CaptureModal`].
#[derive(Debug, Clone)]
pub enum CaptureModalEvent {
    /// Successfully persisted via `POST /v1/inbox`.
    Captured {
        item: Box<ItemDetail>,
        event_exported: bool,
    },
    /// User pressed `Escape` inside one of the form's `TextInput`s.
    EscapePressed,
    /// User dismissed the modal via button or backdrop click.
    Cancelled,
}

/// Events emitted by [`InboxInlineComposer`].
#[derive(Debug, Clone)]
pub enum InboxComposerEvent {
    /// Successfully persisted a quick link or note from the `Chat-Inbox` inline bar.
    Captured(Box<ItemDetail>),
    /// User pressed `Escape` inside the inline composer input.
    EscapePressed,
}

/// Parses comma-separated tags into normalized lowercase slugs (deduplicated).
#[must_use]
pub fn parse_tags_csv(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for piece in raw.split(',') {
        let slug: String = piece
            .trim()
            .trim_start_matches('#')
            .to_ascii_lowercase()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' {
                    c
                } else {
                    '-'
                }
            })
            .collect();
        let slug = slug.trim_matches('-').to_owned();
        if !slug.is_empty() && !out.contains(&slug) {
            out.push(slug);
        }
    }
    out
}

/// Parses an event date/time string (`YYYY-MM-DD HH:MM`, `YYYY-MM-DDTHH:MM`, or `YYYY-MM-DD`)
/// in `tz` into a protocol [`EventInput`].
pub fn parse_event_schedule(
    raw_when: &str,
    location: Option<String>,
    tz: &TimeZone,
) -> Result<EventInput, String> {
    let trimmed = raw_when.trim();
    if trimmed.is_empty() {
        return Err("Informe data/hora no formato AAAA-MM-DD HH:MM ou AAAA-MM-DD.".to_owned());
    }
    let tz_name = tz.iana_name().unwrap_or("UTC").to_owned();

    if trimmed.len() == 10 && !trimmed.contains(' ') && !trimmed.contains('T') {
        let date: Date = trimmed
            .parse()
            .map_err(|_| "Data inválida. Use AAAA-MM-DD (ex.: 2026-05-12).".to_owned())?;
        let dt = date.at(0, 0, 0, 0);
        let zoned = dt
            .to_zoned(tz.clone())
            .map_err(|err| format!("Falha ao resolver fuso horário: {err}"))?;
        let start = zoned.timestamp().as_second();
        return Ok(EventInput {
            dtstart_utc: start,
            dtend_utc: Some(start + 86_400),
            timezone: tz_name,
            all_day: true,
            location,
            rrule: None,
        });
    }

    let iso_like = trimmed.replace(' ', "T");
    let dt: DateTime = iso_like.parse().map_err(|_| {
        "Data/hora inválida. Use AAAA-MM-DD HH:MM (ex.: 2026-05-12 14:30).".to_owned()
    })?;
    let zoned = dt
        .to_zoned(tz.clone())
        .map_err(|err| format!("Falha ao resolver fuso horário: {err}"))?;
    let start = zoned.timestamp().as_second();
    Ok(EventInput {
        dtstart_utc: start,
        dtend_utc: Some(start + 3_600),
        timezone: tz_name,
        all_day: false,
        location,
        rrule: None,
    })
}

/// Validates and builds an [`InboxRequest`] from the [`CaptureModal`] form inputs.
pub fn build_inbox_request(
    tab: CaptureTab,
    primary: &str,
    secondary: &str,
    tags_csv: &str,
    event_when: &str,
    tz: &TimeZone,
) -> Result<InboxRequest, String> {
    let primary = primary.trim();
    let secondary = secondary.trim();
    let tags = parse_tags_csv(tags_csv);

    match tab {
        CaptureTab::Link => {
            if primary.is_empty() {
                return Err("Informe uma URL começando com http:// ou https://.".to_owned());
            }
            if !primary.starts_with("http://") && !primary.starts_with("https://") {
                return Err("URL inválida: inclua http:// ou https://.".to_owned());
            }
            Ok(InboxRequest {
                kind: ItemKind::Link,
                title: (!secondary.is_empty()).then(|| secondary.to_owned()),
                body_text: String::new(),
                origin_url: Some(primary.to_owned()),
                tags,
                category_slug: None,
                event: None,
            })
        }
        CaptureTab::Note => {
            if primary.is_empty() {
                return Err("Digite o conteúdo da nota antes de salvar.".to_owned());
            }
            Ok(InboxRequest {
                kind: ItemKind::Note,
                title: (!secondary.is_empty()).then(|| secondary.to_owned()),
                body_text: primary.to_owned(),
                origin_url: None,
                tags,
                category_slug: None,
                event: None,
            })
        }
        CaptureTab::Event => {
            if primary.is_empty() {
                return Err("Informe o título do compromisso.".to_owned());
            }
            let location = (!secondary.is_empty()).then(|| secondary.to_owned());
            let event = parse_event_schedule(event_when, location, tz)?;
            Ok(InboxRequest {
                kind: ItemKind::Event,
                title: Some(primary.to_owned()),
                body_text: String::new(),
                origin_url: None,
                tags,
                category_slug: None,
                event: Some(event),
            })
        }
    }
}

/// Builds a quick [`InboxRequest`] from the single-line `Chat-Inbox` inline composer.
///
/// Treats `http://` or `https://` single-token entries as `ItemKind::Link` and everything else
/// as `ItemKind::Note`.
pub fn build_quick_inbox_request(raw: &str) -> Result<InboxRequest, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Cole uma URL ou digite uma nota rápida.".to_owned());
    }
    if (trimmed.starts_with("http://") || trimmed.starts_with("https://"))
        && !trimmed.chars().any(char::is_whitespace)
    {
        Ok(InboxRequest {
            kind: ItemKind::Link,
            title: None,
            body_text: String::new(),
            origin_url: Some(trimmed.to_owned()),
            tags: Vec::new(),
            category_slug: None,
            event: None,
        })
    } else {
        Ok(InboxRequest {
            kind: ItemKind::Note,
            title: None,
            body_text: trimmed.to_owned(),
            origin_url: None,
            tags: Vec::new(),
            category_slug: None,
            event: None,
        })
    }
}

/// Global Capture Modal (`Ctrl+N`) supporting Link, Note, and `.ics` Event capture.
pub struct CaptureModal {
    bridge: Option<Arc<DaemonBridge>>,
    tab: CaptureTab,
    primary_input: Entity<TextInput>,
    secondary_input: Entity<TextInput>,
    tags_input: Entity<TextInput>,
    event_when_input: Entity<TextInput>,
    in_flight: bool,
    error: Option<String>,
    theme: Theme,
    _subs: Vec<Subscription>,
}

impl EventEmitter<CaptureModalEvent> for CaptureModal {}

impl CaptureModal {
    /// Creates a new [`CaptureModal`].
    pub fn new(bridge: Option<Arc<DaemonBridge>>, cx: &mut Context<Self>) -> Self {
        let primary_input = cx.new(|cx| TextInput::new("https://... ou texto da captura", cx));
        let secondary_input =
            cx.new(|cx| TextInput::new("Título opcional (ou Local para evento)", cx));
        let tags_input = cx.new(|cx| TextInput::new("Tags separadas por vírgula (opcional)", cx));
        let event_when_input =
            cx.new(|cx| TextInput::new("AAAA-MM-DD HH:MM (ex.: 2026-05-12 14:30)", cx));

        let mut subs = Vec::new();
        for input in [
            &primary_input,
            &secondary_input,
            &tags_input,
            &event_when_input,
        ] {
            subs.push(cx.subscribe(
                input,
                |this, _inp, event: &TextInputEvent, cx| match event {
                    TextInputEvent::Changed(_) => {
                        if this.error.is_some() {
                            this.error = None;
                            cx.notify();
                        }
                    }
                    TextInputEvent::Submitted(_) => {
                        this.submit(cx);
                    }
                    TextInputEvent::Escaped => {
                        cx.emit(CaptureModalEvent::EscapePressed);
                    }
                },
            ));
        }

        Self {
            bridge,
            tab: CaptureTab::Link,
            primary_input,
            secondary_input,
            tags_input,
            event_when_input,
            in_flight: false,
            error: None,
            theme: Theme::archival_dark(),
            _subs: subs,
        }
    }

    /// Exposes the primary [`TextInput`] handle (useful for focus & headless tests).
    #[must_use]
    pub fn primary_input(&self) -> Entity<TextInput> {
        self.primary_input.clone()
    }

    /// Returns whether a capture request is currently in-flight.
    #[must_use]
    pub const fn is_in_flight(&self) -> bool {
        self.in_flight
    }

    /// Focuses the primary input when the modal opens.
    pub fn focus_primary(&self, window: &mut Window, cx: &mut Context<Self>) {
        self.primary_input.update(cx, |inp, cx| inp.focus(window, cx));
    }

    /// Clears all input fields after a successful submission.
    pub fn clear_fields(&mut self, window: &Window, cx: &mut Context<Self>) {
        self.primary_input.update(cx, |inp, cx| inp.clear(window, cx));
        self.secondary_input
            .update(cx, |inp, cx| inp.clear(window, cx));
        self.tags_input.update(cx, |inp, cx| inp.clear(window, cx));
        self.event_when_input
            .update(cx, |inp, cx| inp.clear(window, cx));
        self.error = None;
        cx.notify();
    }

    /// Submits `POST /v1/inbox` while locking concurrent submissions during URL fetch / ingest.
    pub fn submit(&mut self, cx: &mut Context<Self>) {
        if self.in_flight {
            return;
        }
        let primary = self.primary_input.read(cx).text().to_owned();
        let secondary = self.secondary_input.read(cx).text().to_owned();
        let tags_csv = self.tags_input.read(cx).text().to_owned();
        let event_when = self.event_when_input.read(cx).text().to_owned();

        let tz = TimeZone::system();
        let req = match build_inbox_request(
            self.tab,
            &primary,
            &secondary,
            &tags_csv,
            &event_when,
            &tz,
        ) {
            Ok(req) => req,
            Err(err) => {
                self.error = Some(err);
                cx.notify();
                return;
            }
        };

        let Some(bridge) = self.bridge.clone() else {
            self.error = Some("casierd offline — não é possível capturar agora.".to_owned());
            cx.notify();
            return;
        };

        self.in_flight = true;
        self.error = None;
        cx.notify();

        let rx = bridge.inbox_add(req);
        cx.spawn(async move |this, cx| {
            let outcome = rx
                .recv()
                .await
                .unwrap_or_else(|_| Err("canal do casierd encerrado".to_owned()));
            let _ = this.update(cx, |modal, cx| {
                modal.in_flight = false;
                match outcome {
                    Ok(resp) => {
                        modal.error = None;
                        cx.emit(CaptureModalEvent::Captured {
                            item: Box::new(resp.item),
                            event_exported: resp.event_exported.is_some(),
                        });
                    }
                    Err(err) => {
                        modal.error = Some(err);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }
}

impl Render for CaptureModal {
    #[allow(clippy::too_many_lines)]
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.theme;
        let tab = self.tab;
        let in_flight = self.in_flight;

        let (primary_label, secondary_label, submit_label) = match tab {
            CaptureTab::Link => (
                "URL (HTTP/HTTPS)",
                "TÍTULO (OPCIONAL)",
                if in_flight {
                    "Buscando link..."
                } else {
                    "Salvar Link"
                },
            ),
            CaptureTab::Note => (
                "TEXTO DA NOTA",
                "TÍTULO (OPCIONAL)",
                if in_flight {
                    "Salvando nota..."
                } else {
                    "Salvar Nota"
                },
            ),
            CaptureTab::Event => (
                "TÍTULO DO COMPROMISSO",
                "LOCAL (OPCIONAL)",
                if in_flight {
                    "Exportando .ics..."
                } else {
                    "Salvar Compromisso .ics"
                },
            ),
        };

        let mut tabs = div().flex().flex_row().gap(px(4.0));
        for kind in CaptureTab::ALL {
            let active = tab == *kind;
            let k = *kind;
            tabs = tabs.child(
                div()
                    .id(gpui::SharedString::from(format!("capture-tab-{k:?}")))
                    .px(px(10.0))
                    .py(px(4.0))
                    .bg(if active { t.brass_subtle } else { t.card })
                    .border_1()
                    .border_color(if active { t.brass } else { t.border_hairline })
                    .rounded(Theme::radius_control())
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(if active { t.brass } else { t.text_secondary })
                    .hover(|s| s.bg(t.hover))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if !this.in_flight {
                            this.tab = k;
                            this.error = None;
                            cx.notify();
                        }
                    }))
                    .child(k.label()),
            );
        }

        div()
            .id("capture-modal-backdrop")
            .absolute()
            .inset_0()
            .occlude()
            .bg(gpui::rgba(0x0909_0bcc))
            .flex()
            .items_center()
            .justify_center()
            .on_scroll(|_, _, cx| cx.stop_propagation())
            .on_click(cx.listener(|this, _, _, cx| {
                if !this.in_flight {
                    cx.emit(CaptureModalEvent::Cancelled);
                }
            }))
            .child(
                div()
                    .id("capture-modal-dialog")
                    .w(px(520.0))
                    .p(px(16.0))
                    .bg(t.elevated)
                    .border_1()
                    .border_color(t.border_strong)
                    .rounded(Theme::radius_panel())
                    .flex()
                    .flex_col()
                    .gap(px(12.0))
                    .on_click(|_, _, cx| cx.stop_propagation())
                    // Header
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .pb(px(8.0))
                            .border_b_1()
                            .border_color(t.border_hairline)
                            .child(
                                div()
                                    .font_family(FONT_MONO)
                                    .text_size(px(font_size::XS))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(t.brass)
                                    .child("CAPTURE TO CHAT-INBOX · CTRL+N"),
                            )
                            .child(
                                div()
                                    .id("capture-modal-close")
                                    .px(px(6.0))
                                    .py(px(2.0))
                                    .bg(t.card)
                                    .border_1()
                                    .border_color(t.border_hairline)
                                    .rounded(Theme::radius_control())
                                    .font_family(FONT_MONO)
                                    .text_size(px(font_size::XS))
                                    .text_color(t.text_secondary)
                                    .hover(|s| s.bg(t.hover))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        if !this.in_flight {
                                            cx.emit(CaptureModalEvent::Cancelled);
                                        }
                                    }))
                                    .child("Esc"),
                            ),
                    )
                    // Tabs
                    .child(tabs)
                    // Primary field
                    .child(field_box(primary_label, self.primary_input.clone(), &t))
                    // Event date/time field (only on Event tab)
                    .when(tab == CaptureTab::Event, |el| {
                        el.child(field_box(
                            "DATA / HORA (AAAA-MM-DD HH:MM OU AAAA-MM-DD)",
                            self.event_when_input.clone(),
                            &t,
                        ))
                    })
                    // Secondary field
                    .child(field_box(secondary_label, self.secondary_input.clone(), &t))
                    // Tags field
                    .child(field_box(
                        "TAGS (SEPARADAS POR VÍRGULA)",
                        self.tags_input.clone(),
                        &t,
                    ))
                    // Inline error
                    .when_some(self.error.as_ref(), |el, err| {
                        el.child(
                            div()
                                .px(px(10.0))
                                .py(px(6.0))
                                .bg(t.card)
                                .border_1()
                                .border_color(t.status_error)
                                .rounded(Theme::radius_control())
                                .text_size(px(font_size::XS))
                                .text_color(t.status_error)
                                .child(err.clone()),
                        )
                    })
                    // Footer buttons
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_end()
                            .gap(px(8.0))
                            .pt(px(4.0))
                            .child(
                                div()
                                    .id("capture-modal-cancel")
                                    .px(px(12.0))
                                    .py(px(6.0))
                                    .bg(t.card)
                                    .border_1()
                                    .border_color(t.border_hairline)
                                    .rounded(Theme::radius_control())
                                    .text_size(px(font_size::SM))
                                    .text_color(t.text_secondary)
                                    .hover(|s| s.bg(t.hover))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        if !this.in_flight {
                                            cx.emit(CaptureModalEvent::Cancelled);
                                        }
                                    }))
                                    .child("Cancel"),
                            )
                            .child(
                                div()
                                    .id("capture-modal-submit")
                                    .px(px(14.0))
                                    .py(px(6.0))
                                    .bg(if in_flight { t.card } else { t.brass })
                                    .border_1()
                                    .border_color(if in_flight {
                                        t.border_strong
                                    } else {
                                        t.brass
                                    })
                                    .rounded(Theme::radius_control())
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_size(px(font_size::SM))
                                    .text_color(if in_flight {
                                        t.text_muted
                                    } else {
                                        t.text_inverse
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.submit(cx);
                                    }))
                                    .child(submit_label),
                            ),
                    ),
            )
    }
}

fn field_box(label: &'static str, input: Entity<TextInput>, t: &Theme) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap(px(4.0))
        .child(
            div()
                .font_family(FONT_MONO)
                .text_size(px(font_size::XS))
                .text_color(t.text_muted)
                .child(label),
        )
        .child(
            div()
                .px(px(10.0))
                .py(px(6.0))
                .bg(t.card)
                .border_1()
                .border_color(t.border_hairline)
                .rounded(Theme::radius_control())
                .child(input),
        )
}

/// Compact inline quick-composer docked exclusively at the bottom of the `Chat-Inbox` view.
pub struct InboxInlineComposer {
    bridge: Option<Arc<DaemonBridge>>,
    input: Entity<TextInput>,
    in_flight: bool,
    error: Option<String>,
    pending_clear: bool,
    theme: Theme,
    _sub: Subscription,
}

impl EventEmitter<InboxComposerEvent> for InboxInlineComposer {}

impl InboxInlineComposer {
    /// Creates a new [`InboxInlineComposer`].
    pub fn new(bridge: Option<Arc<DaemonBridge>>, cx: &mut Context<Self>) -> Self {
        let input = cx.new(|cx| {
            TextInput::new(
                "Colar https://... ou digitar nota rápida no Chat-Inbox (Enter)",
                cx,
            )
        });
        let sub = cx.subscribe(&input, |this, _inp, event: &TextInputEvent, cx| match event {
            TextInputEvent::Changed(_) => {
                if this.error.is_some() {
                    this.error = None;
                    cx.notify();
                }
            }
            TextInputEvent::Submitted(_) => {
                this.submit(cx);
            }
            TextInputEvent::Escaped => {
                cx.emit(InboxComposerEvent::EscapePressed);
            }
        });

        Self {
            bridge,
            input,
            in_flight: false,
            error: None,
            pending_clear: false,
            theme: Theme::archival_dark(),
            _sub: sub,
        }
    }

    /// Exposes the inline [`TextInput`] handle.
    #[must_use]
    pub fn input(&self) -> Entity<TextInput> {
        self.input.clone()
    }

    /// Submits a quick link or note via `POST /v1/inbox` with in-flight deduplication.
    pub fn submit(&mut self, cx: &mut Context<Self>) {
        if self.in_flight {
            return;
        }
        let raw = self.input.read(cx).text().to_owned();
        let req = match build_quick_inbox_request(&raw) {
            Ok(r) => r,
            Err(err) => {
                self.error = Some(err);
                cx.notify();
                return;
            }
        };
        let Some(bridge) = self.bridge.clone() else {
            self.error = Some("casierd offline — envio indisponível.".to_owned());
            cx.notify();
            return;
        };

        self.in_flight = true;
        self.error = None;
        cx.notify();

        let rx = bridge.inbox_add(req);
        cx.spawn(async move |this, cx| {
            let outcome = rx
                .recv()
                .await
                .unwrap_or_else(|_| Err("canal do casierd encerrado".to_owned()));
            let _ = this.update(cx, |composer, cx| {
                composer.in_flight = false;
                match outcome {
                    Ok(resp) => {
                        composer.error = None;
                        composer.pending_clear = true;
                        cx.emit(InboxComposerEvent::Captured(Box::new(resp.item)));
                    }
                    Err(err) => {
                        composer.error = Some(err);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }
}

impl Render for InboxInlineComposer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.pending_clear {
            self.pending_clear = false;
            self.input.update(cx, |inp, cx| inp.clear(window, cx));
        }

        let t = self.theme;
        let in_flight = self.in_flight;

        div()
            .flex()
            .flex_col()
            .gap(px(4.0))
            .when_some(self.error.as_ref(), |el, err| {
                el.child(
                    div()
                        .font_family(FONT_MONO)
                        .text_size(px(font_size::XS))
                        .text_color(t.status_error)
                        .child(err.clone()),
                )
            })
            .child(
                div()
                    .w_full()
                    .px(px(10.0))
                    .py(px(6.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_panel())
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child(div().flex_1().min_w_0().child(self.input.clone()))
                    .child(
                        div()
                            .id("inbox-inline-submit")
                            .px(px(10.0))
                            .py(px(4.0))
                            .bg(if in_flight { t.rail } else { t.brass })
                            .border_1()
                            .border_color(if in_flight {
                                t.border_strong
                            } else {
                                t.brass
                            })
                            .rounded(Theme::radius_control())
                            .font_family(FONT_SANS)
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_size(px(font_size::XS))
                            .text_color(if in_flight {
                                t.text_muted
                            } else {
                                t.text_inverse
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.submit(cx);
                            }))
                            .child(if in_flight { "Sending..." } else { "Send" }),
                    ),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_inbox_request_validates_link_note_and_ics_event() {
        let utc = TimeZone::UTC;

        let link = build_inbox_request(
            CaptureTab::Link,
            "https://github.com/zed-industries/zed",
            "Zed Editor",
            "rust, #GPUI, rust",
            "",
            &utc,
        )
        .expect("valid link");
        assert_eq!(link.kind, ItemKind::Link);
        assert_eq!(
            link.origin_url.as_deref(),
            Some("https://github.com/zed-industries/zed")
        );
        assert_eq!(link.tags, vec!["rust", "gpui"]);

        assert!(build_inbox_request(CaptureTab::Link, "not-a-url", "", "", "", &utc).is_err());

        let note = build_inbox_request(
            CaptureTab::Note,
            "Anotação rápida em PT-BR",
            "",
            "ideia",
            "",
            &utc,
        )
        .expect("valid note");
        assert_eq!(note.kind, ItemKind::Note);
        assert_eq!(note.body_text, "Anotação rápida em PT-BR");

        let ev = build_inbox_request(
            CaptureTab::Event,
            "Entrega Marco 9",
            "Escritório",
            "casier",
            "2026-05-12 14:30",
            &utc,
        )
        .expect("valid timed event");
        assert_eq!(ev.kind, ItemKind::Event);
        let sched = ev.event.expect("event input");
        assert!(!sched.all_day);
        assert_eq!(sched.location.as_deref(), Some("Escritório"));
        assert_eq!(sched.dtend_utc, Some(sched.dtstart_utc + 3_600));

        let all_day = build_inbox_request(
            CaptureTab::Event,
            "Feriado",
            "",
            "",
            "2026-05-12",
            &utc,
        )
        .expect("valid all-day event");
        assert!(all_day.event.expect("event").all_day);

        assert!(
            build_inbox_request(CaptureTab::Event, "Sem data", "", "", "12/05/2026", &utc).is_err()
        );
    }

    #[test]
    fn quick_inbox_composer_detects_urls_vs_notes() {
        let link = build_quick_inbox_request("https://example.com/ref").expect("link");
        assert_eq!(link.kind, ItemKind::Link);
        assert_eq!(link.origin_url.as_deref(), Some("https://example.com/ref"));

        let note = build_quick_inbox_request("ver https://example.com depois").expect("note");
        assert_eq!(note.kind, ItemKind::Note);
        assert_eq!(note.body_text, "ver https://example.com depois");

        assert!(build_quick_inbox_request("   ").is_err());
    }
}
