//! Swiss Brutalism `SettingsModal` (`Ctrl+,` or topbar `Config` button) with 4 tabs:
//! 1. **Perfis de IA (VLM):** list local/remote profiles, 1-click hot-swap, add/edit/delete,
//!    masked API key saved to `0600` key file, and live `/v1/models` connection test.
//! 2. **Triagem & Tags (IA):** `tagging_instructions`, `reserved_tags`, and `idle_shutdown_secs`.
//! 3. **Geral & Organização:** `dry_run` toggle, `cooling_period_secs`, paths & semantic categories.
//! 4. **GPU & VRAM Gate (Local):** VRAM floors, utilization cap, and quick `Drain` / `Evict`.
//!
//! Strictly Thin Client: all reads/writes go exclusively through [`DaemonBridge`] over UDS.

use std::sync::Arc;

use casier_protocol::{
    ConfigResponse, PatchConfigRequest, ProfileSummaryDto, TestProfileRequest, UiLocale,
    UpsertProfileRequest, VlmProfileKind,
};
use gpui::{
    AnyElement, Context, Entity, EventEmitter, SharedString, Subscription, Window, div, prelude::*,
    px,
};

use crate::bridge::DaemonBridge;
use crate::components::{TextInput, TextInputEvent};
use crate::i18n;
use crate::state::GpuControlAction;
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, tabular_nums};

/// Active section tab inside [`SettingsModal`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SettingsTab {
    /// Named local & remote VLM profiles with 1-click hot-swap and live connection test.
    #[default]
    Profiles,
    /// `tagging_instructions`, `reserved_tags`, and local VLM idle unload timeout.
    Triage,
    /// `dry_run`, cooling delay, watched paths, and active semantic categories.
    General,
    /// Local NVML `VramGate` thresholds + quick `Drain` / `Evict`.
    GpuGate,
    /// Opt-in local CPU ONNX face detection & people clustering (`[ai_faces]`).
    Faces,
}

impl SettingsTab {
    const ALL: &'static [Self] = &[
        Self::Profiles,
        Self::Triage,
        Self::General,
        Self::GpuGate,
        Self::Faces,
    ];

    const fn label(self, locale: UiLocale) -> &'static str {
        let s = i18n::strings(locale);
        match self {
            Self::Profiles => s.set_tab_profiles,
            Self::Triage => s.set_tab_triage,
            Self::General => s.set_tab_general,
            Self::GpuGate => s.set_tab_gpu,
            Self::Faces => s.set_tab_faces,
        }
    }
}

/// Events emitted by [`SettingsModal`] up to [`crate::views::CasierShell`].
#[derive(Debug, Clone)]
pub enum SettingsModalEvent {
    /// Request to close the modal (backdrop click, close button, or `Escape`).
    Close,
    /// User pressed `Escape` inside one of the modal's `TextInput` fields.
    EscapePressed,
    /// Runtime configuration updated cleanly via `PATCH/POST/PUT/DELETE /v1/config*`.
    ConfigSaved(Box<ConfigResponse>),
    /// User triggered `Drain` or `Evict` from the GPU Gate tab.
    GpuAction(GpuControlAction),
    /// Transient toast notification (e.g. after triggering `POST /v1/faces/scan`).
    Toast { ok: bool, text: String },
}

/// Broad Swiss Brutalism modal for runtime `casierd` settings and VLM profile management.
#[allow(clippy::struct_excessive_bools)]
pub struct SettingsModal {
    bridge: Option<Arc<DaemonBridge>>,
    theme: Theme,
    active_tab: SettingsTab,
    config: Option<ConfigResponse>,
    loading: bool,
    busy: bool,
    testing_connection: bool,
    feedback: Option<Result<String, String>>,
    test_feedback: Option<Result<String, String>>,
    // Profile editor form state
    editing_existing_id: Option<String>,
    form_kind: VlmProfileKind,
    form_flash_attn: bool,
    prof_id_input: Entity<TextInput>,
    prof_label_input: Entity<TextInput>,
    prof_model_input: Entity<TextInput>,
    prof_url_input: Entity<TextInput>,
    prof_api_key_input: Entity<TextInput>,
    prof_model_path_input: Entity<TextInput>,
    prof_mmproj_path_input: Entity<TextInput>,
    prof_timeout_input: Entity<TextInput>,
    prof_vram_input: Entity<TextInput>,
    // Triage tab inputs
    tagging_instructions_input: Entity<TextInput>,
    reserved_tags_input: Entity<TextInput>,
    idle_secs_input: Entity<TextInput>,
    // General tab inputs
    locale_draft: UiLocale,
    dry_run_draft: bool,
    cooling_secs_input: Entity<TextInput>,
    // GPU Gate tab inputs
    req_vram_override_input: Entity<TextInput>,
    max_util_input: Entity<TextInput>,
    emergency_floor_input: Entity<TextInput>,
    // Audio transcription ([ai_audio]) controls
    audio_enabled_draft: bool,
    audio_use_gpu_draft: bool,
    audio_profile_draft: String,
    audio_max_secs_input: Entity<TextInput>,
    // People & Faces ([ai_faces]) controls
    faces_enabled_draft: bool,
    faces_skip_illustrated_draft: bool,
    faces_video_kf_draft: bool,
    faces_threshold_draft: f32,
    faces_tag_prefix_input: Entity<TextInput>,
    faces_scanning: bool,
    _subs: Vec<Subscription>,
}

impl EventEmitter<SettingsModalEvent> for SettingsModal {}

impl SettingsModal {
    /// Creates a new [`SettingsModal`] with isolated `TextInput` fields (`CasierTextInput`).
    #[allow(clippy::too_many_lines)]
    pub fn new(bridge: Option<Arc<DaemonBridge>>, cx: &mut Context<Self>) -> Self {
        let prof_id_input = cx.new(|cx| TextInput::new("slug-do-perfil (ex: nemochonk-95b)", cx));
        let prof_label_input = cx.new(|cx| TextInput::new("Nome legível (ex: Nemochonk 95B)", cx));
        let prof_model_input =
            cx.new(|cx| TextInput::new("Modelo (ex: nemochonk-nano-95b ou Qwen3-VL-4B)", cx));
        let prof_url_input =
            cx.new(|cx| TextInput::new("https://llama.gabrieljcodes.online", cx));
        let prof_api_key_input = cx.new(|cx| {
            TextInput::new(
                "API Key opcional (salva em ~/.config/casier/keys/<id> 0600)",
                cx,
            )
            .with_masked(true)
        });
        let prof_model_path_input = cx.new(|cx| {
            TextInput::new("Caminho GGUF local (opcional; vazio usa padrão)", cx)
        });
        let prof_mmproj_path_input = cx.new(|cx| {
            TextInput::new("Caminho mmproj GGUF local (opcional)", cx)
        });
        let prof_timeout_input = cx.new(|cx| TextInput::new("Timeout em segundos (ex: 60)", cx));
        let prof_vram_input = cx.new(|cx| TextInput::new("VRAM livre mín. MiB (ex: 4200)", cx));

        let tagging_instructions_input = cx.new(|cx| {
            TextInput::new(
                "Instruções extras de triagem/tags injetadas no prompt do VLM...",
                cx,
            )
        });
        let reserved_tags_input = cx.new(|cx| {
            TextInput::new("nsfw, nude, topless, lingerie, bikini, suggestive, ecchi, hentai", cx)
        });
        let idle_secs_input = cx.new(|cx| TextInput::new("Segundos até descarregar (ex: 60)", cx));
        let cooling_secs_input = cx.new(|cx| TextInput::new("Carência em segundos (ex: 600)", cx));
        let req_vram_override_input =
            cx.new(|cx| TextInput::new("Override VRAM MiB (0 = usar do perfil)", cx));
        let max_util_input = cx.new(|cx| TextInput::new("Utilização GPU máx. % (ex: 48)", cx));
        let emergency_floor_input =
            cx.new(|cx| TextInput::new("Piso emergencial VRAM MiB (ex: 550)", cx));
        let audio_max_secs_input =
            cx.new(|cx| TextInput::new("Max auto transcription seconds (e.g. 900)", cx));
        let faces_tag_prefix_input =
            cx.new(|cx| TextInput::new("Optional prefix (e.g. person-)", cx));

        let mut subs = Vec::new();
        for inp in [
            &prof_id_input,
            &prof_label_input,
            &prof_model_input,
            &prof_url_input,
            &prof_api_key_input,
            &prof_model_path_input,
            &prof_mmproj_path_input,
            &prof_timeout_input,
            &prof_vram_input,
            &tagging_instructions_input,
            &reserved_tags_input,
            &idle_secs_input,
            &cooling_secs_input,
            &req_vram_override_input,
            &max_util_input,
            &emergency_floor_input,
            &audio_max_secs_input,
            &faces_tag_prefix_input,
        ] {
            subs.push(cx.subscribe(inp, |_this, _inp, ev: &TextInputEvent, cx| {
                if matches!(ev, TextInputEvent::Escaped) {
                    cx.emit(SettingsModalEvent::EscapePressed);
                }
            }));
        }

        Self {
            bridge,
            theme: Theme::archival_dark(),
            active_tab: SettingsTab::Profiles,
            config: None,
            loading: false,
            busy: false,
            testing_connection: false,
            feedback: None,
            test_feedback: None,
            editing_existing_id: None,
            form_kind: VlmProfileKind::Remote,
            form_flash_attn: true,
            prof_id_input,
            prof_label_input,
            prof_model_input,
            prof_url_input,
            prof_api_key_input,
            prof_model_path_input,
            prof_mmproj_path_input,
            prof_timeout_input,
            prof_vram_input,
            tagging_instructions_input,
            reserved_tags_input,
            idle_secs_input,
            locale_draft: UiLocale::default(),
            dry_run_draft: false,
            cooling_secs_input,
            req_vram_override_input,
            max_util_input,
            emergency_floor_input,
            audio_enabled_draft: true,
            audio_use_gpu_draft: true,
            audio_profile_draft: "whisper-turbo".to_owned(),
            audio_max_secs_input,
            faces_enabled_draft: false,
            faces_skip_illustrated_draft: true,
            faces_video_kf_draft: true,
            faces_threshold_draft: 0.50,
            faces_tag_prefix_input,
            faces_scanning: false,
            _subs: subs,
        }
    }

    /// Exposes the primary profile ID input (used in headless key-context tests).
    #[must_use]
    pub fn primary_input(&self) -> Entity<TextInput> {
        self.prof_id_input.clone()
    }

    /// Returns the currently cached redacted [`ConfigResponse`], if loaded.
    #[must_use]
    pub const fn cached_config(&self) -> Option<&ConfigResponse> {
        self.config.as_ref()
    }

    /// Fetches `GET /v1/config` from `casierd` and populates all tabs.
    pub fn refresh_from_daemon(&mut self, cx: &mut Context<Self>) {
        let Some(ref bridge) = self.bridge else {
            self.loading = false;
            self.feedback = Some(Err("casierd offline — configurações indisponíveis.".to_owned()));
            cx.notify();
            return;
        };
        self.loading = true;
        self.feedback = None;
        cx.notify();
        let rx = bridge.fetch_config();
        cx.spawn(async move |this, cx| {
            let outcome = rx.recv().await;
            let _ = this.update(cx, |modal, cx| {
                modal.loading = false;
                match outcome {
                    Ok(Ok(cfg)) => modal.apply_config(cfg, cx),
                    Ok(Err(err)) => {
                        modal.feedback = Some(Err(format!("Erro ao carregar config: {err}")));
                    }
                    Err(_) => {
                        modal.feedback = Some(Err("Canal do casierd encerrado.".to_owned()));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Applies a [`ConfigResponse`] snapshot into the modal fields (also used in headless tests).
    pub fn apply_config(&mut self, cfg: ConfigResponse, cx: &mut Context<Self>) {
        self.locale_draft = cfg.locale;
        self.dry_run_draft = cfg.dry_run;
        self.tagging_instructions_input.update(cx, |i, cx| {
            i.set_text_value(cfg.tagging_instructions.as_deref().unwrap_or(""), cx);
        });
        self.reserved_tags_input.update(cx, |i, cx| {
            i.set_text_value(&cfg.reserved_tags.join(", "), cx);
        });
        self.idle_secs_input.update(cx, |i, cx| {
            i.set_text_value(&cfg.idle_shutdown_secs.to_string(), cx);
        });
        self.cooling_secs_input.update(cx, |i, cx| {
            i.set_text_value(&cfg.cooling_period_secs.to_string(), cx);
        });
        self.req_vram_override_input.update(cx, |i, cx| {
            let val = cfg.required_free_vram_mib.unwrap_or(0);
            i.set_text_value(&val.to_string(), cx);
        });
        self.max_util_input.update(cx, |i, cx| {
            i.set_text_value(&cfg.max_gpu_util_avg_pct.to_string(), cx);
        });
        self.emergency_floor_input.update(cx, |i, cx| {
            i.set_text_value(&cfg.emergency_floor_vram_mib.to_string(), cx);
        });
        self.audio_enabled_draft = cfg.audio_enabled;
        self.audio_use_gpu_draft = cfg.audio_use_gpu;
        self.audio_profile_draft.clone_from(&cfg.audio_model_profile);
        self.audio_max_secs_input.update(cx, |i, cx| {
            i.set_text_value(&cfg.audio_max_transcribe_secs.to_string(), cx);
        });
        self.faces_enabled_draft = cfg.faces_enabled;
        self.faces_skip_illustrated_draft = cfg.faces_skip_illustrated;
        self.faces_video_kf_draft = cfg.faces_include_video_keyframes;
        self.faces_threshold_draft = cfg.faces_similarity_threshold;
        self.faces_tag_prefix_input.update(cx, |i, cx| {
            i.set_text_value(&cfg.faces_tag_prefix, cx);
        });
        self.config = Some(cfg);
        cx.notify();
    }

    /// Loads an existing profile into the add/edit form (never populating any secret key).
    pub fn start_edit_profile(&mut self, prof: &ProfileSummaryDto, cx: &mut Context<Self>) {
        self.editing_existing_id = Some(prof.id.clone());
        self.form_kind = prof.kind;
        self.form_flash_attn = prof.flash_attn;
        self.test_feedback = None;
        self.prof_id_input
            .update(cx, |i, cx| i.set_text_value(&prof.id, cx));
        self.prof_label_input
            .update(cx, |i, cx| i.set_text_value(&prof.label, cx));
        self.prof_model_input
            .update(cx, |i, cx| i.set_text_value(&prof.model, cx));
        self.prof_url_input.update(cx, |i, cx| {
            i.set_text_value(prof.base_url.as_deref().unwrap_or(""), cx);
        });
        // Always leave write-only API key blank so saved keys are preserved unless replaced.
        self.prof_api_key_input
            .update(cx, |i, cx| i.set_text_value("", cx));
        self.prof_model_path_input.update(cx, |i, cx| {
            i.set_text_value(prof.model_path.as_deref().unwrap_or(""), cx);
        });
        self.prof_mmproj_path_input.update(cx, |i, cx| {
            i.set_text_value(prof.mmproj_path.as_deref().unwrap_or(""), cx);
        });
        self.prof_timeout_input.update(cx, |i, cx| {
            i.set_text_value(&prof.timeout_secs.to_string(), cx);
        });
        self.prof_vram_input.update(cx, |i, cx| {
            i.set_text_value(&prof.required_free_vram_mib.to_string(), cx);
        });
        cx.notify();
    }

    /// Resets the profile form to create a new profile.
    pub fn reset_profile_form(&mut self, kind: VlmProfileKind, cx: &mut Context<Self>) {
        self.editing_existing_id = None;
        self.form_kind = kind;
        self.form_flash_attn = true;
        self.test_feedback = None;
        for inp in [
            &self.prof_id_input,
            &self.prof_label_input,
            &self.prof_model_input,
            &self.prof_url_input,
            &self.prof_api_key_input,
            &self.prof_model_path_input,
            &self.prof_mmproj_path_input,
        ] {
            inp.update(cx, |i, cx| i.set_text_value("", cx));
        }
        self.prof_timeout_input
            .update(cx, |i, cx| i.set_text_value("60", cx));
        self.prof_vram_input
            .update(cx, |i, cx| i.set_text_value("4200", cx));
        cx.notify();
    }

    /// Builds an [`UpsertProfileRequest`] from the current profile form inputs.
    pub fn build_profile_upsert_request(&self, cx: &AppContextRead<'_, Self>) -> Result<UpsertProfileRequest, String> {
        let id = self.prof_id_input.read(cx.app).text().trim().to_owned();
        if id.is_empty() {
            return Err("Informe um ID/slug para o perfil (ex: nemochonk-95b).".to_owned());
        }
        let label = self.prof_label_input.read(cx.app).text().trim().to_owned();
        let model = self.prof_model_input.read(cx.app).text().trim().to_owned();
        let url = self.prof_url_input.read(cx.app).text().trim().to_owned();
        let api_key = self.prof_api_key_input.read(cx.app).text().trim().to_owned();
        let model_path = self
            .prof_model_path_input
            .read(cx.app)
            .text()
            .trim()
            .to_owned();
        let mmproj_path = self
            .prof_mmproj_path_input
            .read(cx.app)
            .text()
            .trim()
            .to_owned();
        let timeout_secs = self
            .prof_timeout_input
            .read(cx.app)
            .text()
            .trim()
            .parse::<u64>()
            .ok();
        let vram = self
            .prof_vram_input
            .read(cx.app)
            .text()
            .trim()
            .parse::<u32>()
            .ok();

        if self.form_kind == VlmProfileKind::Remote && url.is_empty() {
            return Err("Perfis remotos exigem `base_url` (ex: https://llama.example.com).".to_owned());
        }

        Ok(UpsertProfileRequest {
            id,
            label,
            kind: self.form_kind,
            model,
            base_url: (!url.is_empty()).then_some(url),
            api_key: (!api_key.is_empty()).then_some(api_key),
            api_key_env: None,
            api_key_file: None,
            model_path: (!model_path.is_empty()).then_some(model_path),
            mmproj_path: (!mmproj_path.is_empty()).then_some(mmproj_path),
            context_size: None,
            gpu_layers: None,
            required_free_vram_mib: vram,
            kv_cache_type: None,
            flash_attn: Some(self.form_flash_attn),
            timeout_secs,
            activate: false,
        })
    }

    fn activate_profile(&mut self, profile_id: String, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        let Some(ref bridge) = self.bridge else {
            self.feedback = Some(Err("casierd offline.".to_owned()));
            cx.notify();
            return;
        };
        self.busy = true;
        self.feedback = None;
        cx.notify();
        let id_label = profile_id.clone();
        let rx = bridge.patch_config(PatchConfigRequest {
            active_profile: Some(profile_id),
            ..PatchConfigRequest::default()
        });
        cx.spawn(async move |this, cx| {
            let outcome = rx.recv().await;
            let _ = this.update(cx, |modal, cx| {
                modal.busy = false;
                match outcome {
                    Ok(Ok(cfg)) => {
                        modal.apply_config(cfg.clone(), cx);
                        modal.feedback =
                            Some(Ok(format!("Perfil `{id_label}` ativado em runtime.")));
                        cx.emit(SettingsModalEvent::ConfigSaved(Box::new(cfg)));
                    }
                    Ok(Err(err)) => modal.feedback = Some(Err(err)),
                    Err(_) => modal.feedback = Some(Err("Conexão interrompida.".to_owned())),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn save_profile_form(&mut self, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        let req = match self.build_profile_upsert_request(&AppContextRead { app: cx }) {
            Ok(r) => r,
            Err(msg) => {
                self.feedback = Some(Err(msg));
                cx.notify();
                return;
            }
        };
        let Some(ref bridge) = self.bridge else {
            self.feedback = Some(Err("casierd offline.".to_owned()));
            cx.notify();
            return;
        };
        self.busy = true;
        self.feedback = None;
        cx.notify();
        let editing_id = self.editing_existing_id.clone();
        let saved_id = req.id.clone();
        let rx = if let Some(ref existing) = editing_id {
            bridge.update_profile(existing.clone(), req)
        } else {
            bridge.create_profile(req)
        };
        cx.spawn(async move |this, cx| {
            let outcome = rx.recv().await;
            let _ = this.update(cx, |modal, cx| {
                modal.busy = false;
                match outcome {
                    Ok(Ok(cfg)) => {
                        modal.apply_config(cfg.clone(), cx);
                        // Clear write-only API key immediately after save.
                        modal
                            .prof_api_key_input
                            .update(cx, |i, cx| i.set_text_value("", cx));
                        modal.editing_existing_id = Some(saved_id.clone());
                        modal.feedback = Some(Ok(format!("Perfil `{saved_id}` salvo.")));
                        cx.emit(SettingsModalEvent::ConfigSaved(Box::new(cfg)));
                    }
                    Ok(Err(err)) => modal.feedback = Some(Err(err)),
                    Err(_) => modal.feedback = Some(Err("Conexão interrompida.".to_owned())),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn delete_profile(&mut self, profile_id: String, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        let Some(ref bridge) = self.bridge else {
            self.feedback = Some(Err("casierd offline.".to_owned()));
            cx.notify();
            return;
        };
        self.busy = true;
        self.feedback = None;
        cx.notify();
        let id_label = profile_id.clone();
        let rx = bridge.delete_profile(profile_id);
        cx.spawn(async move |this, cx| {
            let outcome = rx.recv().await;
            let _ = this.update(cx, |modal, cx| {
                modal.busy = false;
                match outcome {
                    Ok(Ok(cfg)) => {
                        if modal.editing_existing_id.as_deref() == Some(id_label.as_str()) {
                            modal.editing_existing_id = None;
                        }
                        modal.apply_config(cfg.clone(), cx);
                        modal.feedback = Some(Ok(format!("Perfil `{id_label}` removido.")));
                        cx.emit(SettingsModalEvent::ConfigSaved(Box::new(cfg)));
                    }
                    Ok(Err(err)) => modal.feedback = Some(Err(err)),
                    Err(_) => modal.feedback = Some(Err("Conexão interrompida.".to_owned())),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn test_profile_connection(&mut self, cx: &mut Context<Self>) {
        if self.testing_connection {
            return;
        }
        let Some(ref bridge) = self.bridge else {
            self.test_feedback = Some(Err("casierd offline.".to_owned()));
            cx.notify();
            return;
        };
        let url = self.prof_url_input.read(cx).text().trim().to_owned();
        let api_key = self.prof_api_key_input.read(cx).text().trim().to_owned();
        if url.is_empty() && self.editing_existing_id.is_none() {
            self.test_feedback = Some(Err("Informe a URL remota antes de testar.".to_owned()));
            cx.notify();
            return;
        }
        self.testing_connection = true;
        self.test_feedback = None;
        cx.notify();

        let rx = bridge.test_profile(TestProfileRequest {
            profile_id: self.editing_existing_id.clone(),
            base_url: (!url.is_empty()).then_some(url),
            api_key: (!api_key.is_empty()).then_some(api_key),
            api_key_env: None,
            api_key_file: None,
        });
        cx.spawn(async move |this, cx| {
            let outcome = rx.recv().await;
            let _ = this.update(cx, |modal, cx| {
                modal.testing_connection = false;
                match outcome {
                    Ok(Ok(resp)) => {
                        if resp.ok {
                            modal.test_feedback = Some(Ok(resp.message));
                        } else {
                            modal.test_feedback = Some(Err(resp.message));
                        }
                    }
                    Ok(Err(err)) => modal.test_feedback = Some(Err(err)),
                    Err(_) => modal.test_feedback = Some(Err("Conexão interrompida.".to_owned())),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn submit_patch(&mut self, req: PatchConfigRequest, ok_msg: &'static str, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        let Some(ref bridge) = self.bridge else {
            self.feedback = Some(Err("casierd offline.".to_owned()));
            cx.notify();
            return;
        };
        self.busy = true;
        self.feedback = None;
        cx.notify();
        let rx = bridge.patch_config(req);
        cx.spawn(async move |this, cx| {
            let outcome = rx.recv().await;
            let _ = this.update(cx, |modal, cx| {
                modal.busy = false;
                match outcome {
                    Ok(Ok(cfg)) => {
                        modal.apply_config(cfg.clone(), cx);
                        modal.feedback = Some(Ok(ok_msg.to_owned()));
                        cx.emit(SettingsModalEvent::ConfigSaved(Box::new(cfg)));
                    }
                    Ok(Err(err)) => modal.feedback = Some(Err(err)),
                    Err(_) => modal.feedback = Some(Err("Conexão interrompida.".to_owned())),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn save_triage_tab(&mut self, cx: &mut Context<Self>) {
        let instructions = self
            .tagging_instructions_input
            .read(cx)
            .text()
            .trim()
            .to_owned();
        let reserved: Vec<String> = self
            .reserved_tags_input
            .read(cx)
            .text()
            .split([',', ' ', ';'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        let Ok(idle_secs) = self.idle_secs_input.read(cx).text().trim().parse::<u64>() else {
            self.feedback = Some(Err("`idle_shutdown_secs` deve ser um número inteiro.".to_owned()));
            cx.notify();
            return;
        };
        self.submit_patch(
            PatchConfigRequest {
                tagging_instructions: Some(instructions),
                reserved_tags: Some(reserved),
                idle_shutdown_secs: Some(idle_secs),
                ..PatchConfigRequest::default()
            },
            "Configurações de triagem e tags salvas.",
            cx,
        );
    }

    fn save_general_tab(&mut self, cx: &mut Context<Self>) {
        let Ok(cooling) = self
            .cooling_secs_input
            .read(cx)
            .text()
            .trim()
            .parse::<u64>()
        else {
            self.feedback = Some(Err("`cooling_period_secs` deve ser um número inteiro.".to_owned()));
            cx.notify();
            return;
        };
        self.submit_patch(
            PatchConfigRequest {
                locale: Some(self.locale_draft),
                dry_run: Some(self.dry_run_draft),
                cooling_period_secs: Some(cooling),
                ..PatchConfigRequest::default()
            },
            "General settings saved.",
            cx,
        );
    }

    /// Immediately saves a locale change via `PATCH /v1/config` so the entire UI updates live.
    pub fn switch_locale(&mut self, locale: UiLocale, cx: &mut Context<Self>) {
        self.locale_draft = locale;
        cx.notify();
        self.submit_patch(
            PatchConfigRequest {
                locale: Some(locale),
                ..PatchConfigRequest::default()
            },
            match locale {
                UiLocale::En => "Language switched to English (en).",
                UiLocale::PtBr => "Idioma alterado para Português (pt-BR).",
            },
            cx,
        );
    }

    fn save_gpu_gate_tab(&mut self, cx: &mut Context<Self>) {
        let Ok(req_vram) = self
            .req_vram_override_input
            .read(cx)
            .text()
            .trim()
            .parse::<u32>()
        else {
            self.feedback = Some(Err("`required_free_vram_mib` deve ser um inteiro (0 = perfil).".to_owned()));
            cx.notify();
            return;
        };
        let Ok(max_util) = self.max_util_input.read(cx).text().trim().parse::<u8>() else {
            self.feedback = Some(Err("`max_gpu_util_avg_pct` deve estar entre 1 e 100.".to_owned()));
            cx.notify();
            return;
        };
        let Ok(floor) = self
            .emergency_floor_input
            .read(cx)
            .text()
            .trim()
            .parse::<u32>()
        else {
            self.feedback = Some(Err("`emergency_floor_vram_mib` deve ser um inteiro > 0.".to_owned()));
            cx.notify();
            return;
        };
        self.submit_patch(
            PatchConfigRequest {
                required_free_vram_mib: Some(req_vram),
                max_gpu_util_avg_pct: Some(max_util),
                emergency_floor_vram_mib: Some(floor),
                ..PatchConfigRequest::default()
            },
            "Limiares do GPU & VRAM Gate atualizados.",
            cx,
        );
    }

    fn save_audio_settings(&mut self, cx: &mut Context<Self>) {
        let Ok(max_secs) = self
            .audio_max_secs_input
            .read(cx)
            .text()
            .trim()
            .parse::<u64>()
        else {
            self.feedback = Some(Err(
                "`max_transcribe_secs` must be a positive integer.".to_owned(),
            ));
            cx.notify();
            return;
        };
        let saved_msg = i18n::strings(self.locale_draft).set_audio_saved;
        self.submit_patch(
            PatchConfigRequest {
                audio_enabled: Some(self.audio_enabled_draft),
                audio_use_gpu: Some(self.audio_use_gpu_draft),
                audio_model_profile: Some(self.audio_profile_draft.clone()),
                audio_max_transcribe_secs: Some(max_secs),
                ..PatchConfigRequest::default()
            },
            saved_msg,
            cx,
        );
    }

    /// Selects a tab directly (used by headless tests).
    pub fn set_active_tab(&mut self, tab: SettingsTab, cx: &mut Context<Self>) {
        self.active_tab = tab;
        cx.notify();
    }

    fn save_faces_settings(&mut self, cx: &mut Context<Self>) {
        let tag_prefix = self.faces_tag_prefix_input.read(cx).text().trim().to_owned();
        let saved_msg = i18n::strings(self.locale_draft).set_faces_saved;
        self.submit_patch(
            PatchConfigRequest {
                faces_enabled: Some(self.faces_enabled_draft),
                faces_skip_illustrated: Some(self.faces_skip_illustrated_draft),
                faces_include_video_keyframes: Some(self.faces_video_kf_draft),
                faces_similarity_threshold: Some(self.faces_threshold_draft),
                faces_tag_prefix: Some(tag_prefix),
                ..PatchConfigRequest::default()
            },
            saved_msg,
            cx,
        );
    }

    fn trigger_faces_scan(&mut self, cx: &mut Context<Self>) {
        if self.faces_scanning || self.busy {
            return;
        }
        let Some(ref bridge) = self.bridge else {
            self.feedback = Some(Err("casierd offline".to_owned()));
            cx.notify();
            return;
        };
        self.faces_scanning = true;
        self.feedback = None;
        cx.notify();
        let rx = bridge.scan_faces(casier_protocol::FacesScanRequest { limit: Some(500) });
        cx.spawn(async move |this, cx| {
            let Ok(outcome) = rx.recv().await else {
                return;
            };
            let _ = this.update(cx, |modal, cx| {
                modal.faces_scanning = false;
                match outcome {
                    Ok(resp) => {
                        let ok = resp.models_ready;
                        modal.feedback = if ok {
                            Some(Ok(resp.message.clone()))
                        } else {
                            Some(Err(resp.message.clone()))
                        };
                        cx.emit(SettingsModalEvent::Toast {
                            ok,
                            text: resp.message,
                        });
                    }
                    Err(err) => {
                        modal.feedback = Some(Err(err.clone()));
                        cx.emit(SettingsModalEvent::Toast {
                            ok: false,
                            text: err,
                        });
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    #[allow(clippy::too_many_lines)]
    fn render_faces_tab(&self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.theme;
        let s = i18n::strings(self.locale_draft);
        let models_ready = self.config.as_ref().is_some_and(|c| c.faces_models_ready);

        let is_strict = (self.faces_threshold_draft - 0.58).abs() < 0.03;
        let is_balanced = (self.faces_threshold_draft - 0.50).abs() < 0.03;
        let is_loose = (self.faces_threshold_draft - 0.42).abs() < 0.03;

        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .child(section_heading(s.set_faces_heading, &t))
            // Models status card
            .child(
                div()
                    .p(px(10.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(if models_ready {
                        t.status_ok
                    } else {
                        t.brass
                    })
                    .rounded(Theme::radius_panel())
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(10.0))
                            .text_color(t.text_muted)
                            .child(s.set_faces_models_label),
                    )
                    .child(
                        div()
                            .px(px(7.0))
                            .py(px(2.0))
                            .bg(t.canvas)
                            .border_1()
                            .border_color(if models_ready {
                                t.status_ok
                            } else {
                                t.brass
                            })
                            .rounded(Theme::radius_control())
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(if models_ready {
                                t.status_ok
                            } else {
                                t.brass
                            })
                            .child(if models_ready {
                                s.set_faces_models_ready
                            } else {
                                s.set_faces_models_missing
                            }),
                    ),
            )
            // Opt-in enable toggle + skip illustrated + video keyframes
            .child(
                div()
                    .p(px(12.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_panel())
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .font_family(FONT_MONO)
                                    .text_size(px(10.0))
                                    .text_color(t.text_muted)
                                    .child(s.set_faces_enabled),
                            )
                            .child(settings_btn(
                                SharedString::from("set-faces-enabled-toggle"),
                                if self.faces_enabled_draft {
                                    s.set_faces_enabled_on
                                } else {
                                    s.set_faces_enabled_off
                                },
                                self.faces_enabled_draft,
                                self.busy,
                                &t,
                                cx.listener(|this, _, _, cx| {
                                    this.faces_enabled_draft = !this.faces_enabled_draft;
                                    cx.notify();
                                }),
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .font_family(FONT_MONO)
                                    .text_size(px(10.0))
                                    .text_color(t.text_muted)
                                    .child(s.set_faces_skip_illustrated),
                            )
                            .child(settings_btn(
                                SharedString::from("set-faces-skip-illust-toggle"),
                                if self.faces_skip_illustrated_draft {
                                    s.set_faces_skip_illustrated_on
                                } else {
                                    s.set_faces_skip_illustrated_off
                                },
                                self.faces_skip_illustrated_draft,
                                self.busy,
                                &t,
                                cx.listener(|this, _, _, cx| {
                                    this.faces_skip_illustrated_draft =
                                        !this.faces_skip_illustrated_draft;
                                    cx.notify();
                                }),
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .font_family(FONT_MONO)
                                    .text_size(px(10.0))
                                    .text_color(t.text_muted)
                                    .child(s.set_faces_video_kf),
                            )
                            .child(settings_btn(
                                SharedString::from("set-faces-video-kf-toggle"),
                                if self.faces_video_kf_draft {
                                    s.set_faces_video_kf_on
                                } else {
                                    s.set_faces_video_kf_off
                                },
                                self.faces_video_kf_draft,
                                self.busy,
                                &t,
                                cx.listener(|this, _, _, cx| {
                                    this.faces_video_kf_draft = !this.faces_video_kf_draft;
                                    cx.notify();
                                }),
                            )),
                    )
                    // Threshold presets: Strict | Balanced | Loose
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .font_family(FONT_MONO)
                                    .text_size(px(10.0))
                                    .text_color(t.text_muted)
                                    .child(s.set_faces_threshold),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .gap(px(6.0))
                                    .child(settings_btn(
                                        SharedString::from("set-faces-th-strict"),
                                        s.set_faces_strict,
                                        is_strict,
                                        self.busy,
                                        &t,
                                        cx.listener(|this, _, _, cx| {
                                            this.faces_threshold_draft = 0.58;
                                            cx.notify();
                                        }),
                                    ))
                                    .child(settings_btn(
                                        SharedString::from("set-faces-th-balanced"),
                                        s.set_faces_balanced,
                                        is_balanced,
                                        self.busy,
                                        &t,
                                        cx.listener(|this, _, _, cx| {
                                            this.faces_threshold_draft = 0.50;
                                            cx.notify();
                                        }),
                                    ))
                                    .child(settings_btn(
                                        SharedString::from("set-faces-th-loose"),
                                        s.set_faces_loose,
                                        is_loose,
                                        self.busy,
                                        &t,
                                        cx.listener(|this, _, _, cx| {
                                            this.faces_threshold_draft = 0.42;
                                            cx.notify();
                                        }),
                                    )),
                            ),
                    )
                    // Tag prefix input
                    .child(field_box(
                        s.set_faces_tag_prefix,
                        self.faces_tag_prefix_input.clone(),
                        &t,
                    ))
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(10.0))
                            .text_color(t.text_muted)
                            .child(s.set_faces_tag_prefix_hint),
                    )
                    // Action row: Save + Scan existing library
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(8.0))
                            .child(settings_btn(
                                SharedString::from("set-faces-save"),
                                if self.busy {
                                    s.set_saving
                                } else {
                                    s.set_faces_save
                                },
                                true,
                                self.busy,
                                &t,
                                cx.listener(|this, _, _, cx| this.save_faces_settings(cx)),
                            ))
                            .child(settings_btn(
                                SharedString::from("set-faces-scan"),
                                if self.faces_scanning {
                                    s.set_faces_scanning
                                } else {
                                    s.set_faces_scan_btn
                                },
                                false,
                                self.faces_scanning || self.busy,
                                &t,
                                cx.listener(|this, _, _, cx| this.trigger_faces_scan(cx)),
                            )),
                    ),
            )
            .into_any_element()
    }

    #[allow(clippy::too_many_lines)]
    fn render_profiles_tab(&self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.theme;
        let active_id = self
            .config
            .as_ref()
            .map_or("", |c| c.active_profile.as_str());
        let profiles = self
            .config
            .as_ref()
            .map_or(&[][..], |c| c.profiles.as_slice());

        let mut list = div().flex().flex_col().gap(px(6.0));
        for prof in profiles {
            let is_active = prof.id == active_id;
            let kind_badge = match prof.kind {
                VlmProfileKind::Local => "LOCAL",
                VlmProfileKind::Remote => "REMOTO",
            };
            let endpoint_info = match prof.kind {
                VlmProfileKind::Remote => format!(
                    "{} · modelo: {}{}",
                    prof.base_url.as_deref().unwrap_or("—"),
                    if prof.model.is_empty() {
                        "(padrão)"
                    } else {
                        prof.model.as_str()
                    },
                    if prof.has_api_key { " · key ✓" } else { "" }
                ),
                VlmProfileKind::Local => format!(
                    "{} · ctx {} · VRAM ≥ {} MiB",
                    prof.model, prof.context_size, prof.required_free_vram_mib
                ),
            };
            let use_id = prof.id.clone();
            let edit_prof = prof.clone();
            let del_id = prof.id.clone();
            let busy = self.busy;

            list = list.child(
                div()
                    .p(px(10.0))
                    .bg(if is_active { t.brass_subtle } else { t.card })
                    .border_1()
                    .border_color(if is_active {
                        t.brass
                    } else {
                        t.border_hairline
                    })
                    .rounded(Theme::radius_panel())
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap(px(3.0))
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(6.0))
                                    .child(
                                        div()
                                            .px(px(5.0))
                                            .py(px(1.0))
                                            .bg(t.rail)
                                            .border_1()
                                            .border_color(t.border_strong)
                                            .rounded(Theme::radius_control())
                                            .font_family(FONT_MONO)
                                            .text_size(px(9.5))
                                            .text_color(t.text_secondary)
                                            .child(kind_badge),
                                    )
                                    .child(
                                        div()
                                            .font_family(FONT_SANS)
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_size(px(font_size::BASE))
                                            .text_color(t.text_primary)
                                            .child(prof.label.clone()),
                                    )
                                    .child(
                                        div()
                                            .font_family(FONT_MONO)
                                            .text_size(px(10.0))
                                            .text_color(t.text_muted)
                                            .child(format!("({})", prof.id)),
                                    )
                                    .when(is_active, |el| {
                                        el.child(
                                            div()
                                                .px(px(5.0))
                                                .py(px(1.0))
                                                .bg(t.brass)
                                                .rounded(Theme::radius_control())
                                                .font_family(FONT_MONO)
                                                .text_size(px(9.5))
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(t.text_inverse)
                                                .child("ATIVO"),
                                        )
                                    }),
                            )
                            .child(
                                div()
                                    .font_family(FONT_MONO)
                                    .text_size(px(font_size::XS))
                                    .text_color(t.text_secondary)
                                    .font_features(tabular_nums())
                                    .child(endpoint_info),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(6.0))
                            .when(!is_active, |el| {
                                el.child(settings_btn(
                                    SharedString::from(format!("set-use-{}", prof.id)),
                                    "Usar",
                                    true,
                                    busy,
                                    &t,
                                    cx.listener(move |this, _, _, cx| {
                                        this.activate_profile(use_id.clone(), cx);
                                    }),
                                ))
                            })
                            .child(settings_btn(
                                SharedString::from(format!("set-edit-{}", prof.id)),
                                "Editar",
                                false,
                                busy,
                                &t,
                                cx.listener(move |this, _, _, cx| {
                                    this.start_edit_profile(&edit_prof, cx);
                                }),
                            ))
                            .when(!is_active && profiles.len() > 1, |el| {
                                el.child(settings_btn(
                                    SharedString::from(format!("set-del-{}", prof.id)),
                                    "Remover",
                                    false,
                                    busy,
                                    &t,
                                    cx.listener(move |this, _, _, cx| {
                                        this.delete_profile(del_id.clone(), cx);
                                    }),
                                ))
                            }),
                    ),
            );
        }

        let is_remote = self.form_kind == VlmProfileKind::Remote;
        let form_title = match &self.editing_existing_id {
            Some(id) => format!("EDITAR PERFIL · {id}"),
            None => "NOVO PERFIL DE IA".to_owned(),
        };

        div()
            .flex()
            .flex_col()
            .gap(px(14.0))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(section_heading("PERFIS CADASTRADOS", &t))
                    .child(settings_btn(
                        SharedString::from("set-new-profile-btn"),
                        "+ Novo perfil",
                        false,
                        self.busy,
                        &t,
                        cx.listener(|this, _, _, cx| {
                            this.reset_profile_form(VlmProfileKind::Remote, cx);
                        }),
                    )),
            )
            .child(list)
            // Add / Edit form card
            .child(
                div()
                    .p(px(12.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_panel())
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .child(section_heading(&form_title, &t))
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .gap(px(4.0))
                                    .child(settings_btn(
                                        SharedString::from("set-kind-remote"),
                                        "Remoto",
                                        is_remote,
                                        false,
                                        &t,
                                        cx.listener(|this, _, _, cx| {
                                            this.form_kind = VlmProfileKind::Remote;
                                            cx.notify();
                                        }),
                                    ))
                                    .child(settings_btn(
                                        SharedString::from("set-kind-local"),
                                        "Local",
                                        !is_remote,
                                        false,
                                        &t,
                                        cx.listener(|this, _, _, cx| {
                                            this.form_kind = VlmProfileKind::Local;
                                            cx.notify();
                                        }),
                                    )),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap(px(8.0))
                            .child(field_box("ID (slug)", self.prof_id_input.clone(), &t))
                            .child(field_box("Nome legível", self.prof_label_input.clone(), &t)),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap(px(8.0))
                            .child(field_box("Modelo", self.prof_model_input.clone(), &t))
                            .child(field_box("Timeout (s)", self.prof_timeout_input.clone(), &t)),
                    )
                    .when(is_remote, |el| {
                        el.child(field_box("Base URL (https://...)", self.prof_url_input.clone(), &t))
                            .child(field_box(
                                "API Key (mascarada · grava em 0600)",
                                self.prof_api_key_input.clone(),
                                &t,
                            ))
                    })
                    .when(!is_remote, |el| {
                        el.child(
                            div()
                                .flex()
                                .flex_row()
                                .gap(px(8.0))
                                .child(field_box(
                                    "GGUF model_path (opcional)",
                                    self.prof_model_path_input.clone(),
                                    &t,
                                ))
                                .child(field_box(
                                    "mmproj_path (opcional)",
                                    self.prof_mmproj_path_input.clone(),
                                    &t,
                                )),
                        )
                        .child(field_box(
                            "VRAM livre mínima (MiB)",
                            self.prof_vram_input.clone(),
                            &t,
                        ))
                    })
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .gap(px(6.0))
                                    .child(settings_btn(
                                        SharedString::from("set-save-profile"),
                                        if self.busy {
                                            "Salvando..."
                                        } else {
                                            "Salvar perfil"
                                        },
                                        true,
                                        self.busy,
                                        &t,
                                        cx.listener(|this, _, _, cx| {
                                            this.save_profile_form(cx);
                                        }),
                                    ))
                                    .when(is_remote, |el| {
                                        el.child(settings_btn(
                                            SharedString::from("set-test-profile"),
                                            if self.testing_connection {
                                                "Testando..."
                                            } else {
                                                "Testar conexão"
                                            },
                                            false,
                                            self.testing_connection,
                                            &t,
                                            cx.listener(|this, _, _, cx| {
                                                this.test_profile_connection(cx);
                                            }),
                                        ))
                                    }),
                            ),
                    )
                    .when_some(self.test_feedback.as_ref(), |el, res| {
                        let (col, msg) = match res {
                            Ok(s) => (t.status_ok, s.clone()),
                            Err(e) => (t.status_error, e.clone()),
                        };
                        el.child(
                            div()
                                .px(px(8.0))
                                .py(px(5.0))
                                .bg(t.canvas)
                                .border_1()
                                .border_color(col)
                                .rounded(Theme::radius_control())
                                .font_family(FONT_MONO)
                                .text_size(px(font_size::XS))
                                .text_color(col)
                                .child(msg),
                        )
                    }),
            )
            .into_any_element()
    }

    fn render_triage_tab(&self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.theme;
        let s = i18n::strings(self.locale_draft);
        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .child(section_heading(s.set_tab_triage, &t))
            .child(field_box(
                s.set_triage_instructions,
                self.tagging_instructions_input.clone(),
                &t,
            ))
            .child(field_box(
                s.set_triage_reserved_tags,
                self.reserved_tags_input.clone(),
                &t,
            ))
            .child(field_box(
                s.set_triage_idle_shutdown,
                self.idle_secs_input.clone(),
                &t,
            ))
            .child(
                div()
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(t.text_muted)
                    .child(s.set_triage_hint),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .child(settings_btn(
                        SharedString::from("set-save-triage"),
                        if self.busy {
                            s.set_saving
                        } else {
                            s.set_save_btn
                        },
                        true,
                        self.busy,
                        &t,
                        cx.listener(|this, _, _, cx| this.save_triage_tab(cx)),
                    )),
            )
            .into_any_element()
    }

    #[allow(clippy::too_many_lines)]
    fn render_general_tab(&self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.theme;
        let s = i18n::strings(self.locale_draft);
        let downloads_dir = self
            .config
            .as_ref()
            .map_or("—", |c| c.downloads_dir.as_str());
        let library_dir = self
            .config
            .as_ref()
            .map_or("—", |c| c.library_dir.as_str());
        let categories = self
            .config
            .as_ref()
            .map_or(&[][..], |c| c.categories.as_slice());

        let mut cat_list = div().flex().flex_col().gap(px(4.0));
        for cat in categories {
            cat_list = cat_list.child(
                div()
                    .px(px(8.0))
                    .py(px(5.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_control())
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .child(
                        div()
                            .font_family(FONT_SANS)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_primary)
                            .child(format!("{} ({})", cat.folder, cat.slug)),
                    )
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_muted)
                            .font_features(tabular_nums())
                            .child(format!("{} {}", cat.count, s.status_items_unit)),
                    ),
            );
        }

        let mut locale_row = div().flex().flex_row().gap(px(6.0));
        for &loc in UiLocale::ALL {
            let active = self.locale_draft == loc;
            locale_row = locale_row.child(settings_btn(
                SharedString::from(format!("set-locale-{}", loc.as_str())),
                loc.display_name(),
                active,
                false,
                &t,
                cx.listener(move |this, _, _, cx| {
                    this.switch_locale(loc, cx);
                }),
            ));
        }

        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .child(section_heading(s.set_tab_general, &t))
            // Interface Language (live switch)
            .child(
                div()
                    .p(px(10.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_panel())
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .child(
                                div()
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_size(px(font_size::SM))
                                    .text_color(t.text_primary)
                                    .child(s.set_gen_locale),
                            )
                            .child(
                                div()
                                    .font_family(FONT_MONO)
                                    .text_size(px(font_size::XS))
                                    .text_color(t.text_muted)
                                    .child(s.set_gen_locale_hint),
                            ),
                    )
                    .child(locale_row),
            )
            .child(
                div()
                    .p(px(10.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_panel())
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .child(
                                div()
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_size(px(font_size::SM))
                                    .text_color(t.text_primary)
                                    .child(s.set_gen_dry_run),
                            )
                            .child(
                                div()
                                    .font_family(FONT_MONO)
                                    .text_size(px(font_size::XS))
                                    .text_color(t.text_muted)
                                    .child(if self.dry_run_draft {
                                        s.set_gen_dry_run_on
                                    } else {
                                        s.set_gen_dry_run_off
                                    }),
                            ),
                    )
                    .child(settings_btn(
                        SharedString::from("set-toggle-dry-run"),
                        if self.dry_run_draft {
                            "dry_run = true"
                        } else {
                            "dry_run = false"
                        },
                        self.dry_run_draft,
                        false,
                        &t,
                        cx.listener(|this, _, _, cx| {
                            this.dry_run_draft = !this.dry_run_draft;
                            cx.notify();
                        }),
                    )),
            )
            .child(field_box(
                s.set_gen_cooling,
                self.cooling_secs_input.clone(),
                &t,
            ))
            .child(
                div().flex().flex_row().child(settings_btn(
                    SharedString::from("set-save-general"),
                    if self.busy {
                        s.set_saving
                    } else {
                        s.set_save_btn
                    },
                    true,
                    self.busy,
                    &t,
                    cx.listener(|this, _, _, cx| this.save_general_tab(cx)),
                )),
            )
            .child(
                div()
                    .p(px(10.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_panel())
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .child(div().text_color(t.text_muted).child(format!("{}: {downloads_dir}", s.set_gen_downloads)))
                    .child(div().text_color(t.text_muted).child(format!("{}: {library_dir}", s.set_gen_library))),
            )
            .child(section_heading(s.set_gen_categories, &t))
            .child(cat_list)
            .into_any_element()
    }

    #[allow(clippy::too_many_lines)]
    fn render_gpu_gate_tab(&self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.theme;
        let s = i18n::strings(self.locale_draft);
        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .child(section_heading(s.set_tab_gpu, &t))
            .child(field_box(
                s.set_gpu_required_vram,
                self.req_vram_override_input.clone(),
                &t,
            ))
            .child(field_box(
                s.set_gpu_max_util,
                self.max_util_input.clone(),
                &t,
            ))
            .child(field_box(
                s.set_gpu_emergency_floor,
                self.emergency_floor_input.clone(),
                &t,
            ))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child(settings_btn(
                        SharedString::from("set-save-gpu-gate"),
                        if self.busy {
                            s.set_saving
                        } else {
                            s.set_save_btn
                        },
                        true,
                        self.busy,
                        &t,
                        cx.listener(|this, _, _, cx| this.save_gpu_gate_tab(cx)),
                    ))
                    .child(settings_btn(
                        SharedString::from("set-gpu-drain"),
                        s.set_gpu_drain,
                        false,
                        false,
                        &t,
                        cx.listener(|_, _, _, cx| {
                            cx.emit(SettingsModalEvent::GpuAction(GpuControlAction::Drain));
                        }),
                    ))
                    .child(settings_btn(
                        SharedString::from("set-gpu-evict"),
                        s.set_gpu_evict,
                        false,
                        false,
                        &t,
                        cx.listener(|_, _, _, cx| {
                            cx.emit(SettingsModalEvent::GpuAction(GpuControlAction::Evict));
                        }),
                    )),
            )
            .child(
                div()
                    .pt(px(8.0))
                    .border_t_1()
                    .border_color(t.border_hairline)
                    .child(section_heading(s.set_audio_heading, &t)),
            )
            .child(
                div()
                    .p(px(10.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_panel())
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .child(
                                div()
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_size(px(font_size::SM))
                                    .text_color(t.text_primary)
                                    .child(s.set_audio_enabled),
                            )
                            .child(
                                div()
                                    .font_family(FONT_MONO)
                                    .text_size(px(font_size::XS))
                                    .text_color(t.text_muted)
                                    .child(if self.audio_enabled_draft {
                                        s.set_audio_enabled_on
                                    } else {
                                        s.set_audio_enabled_off
                                    }),
                            ),
                    )
                    .child(settings_btn(
                        SharedString::from("set-audio-toggle-enabled"),
                        if self.audio_enabled_draft {
                            "ON"
                        } else {
                            "OFF"
                        },
                        self.audio_enabled_draft,
                        false,
                        &t,
                        cx.listener(|this, _, _, cx| {
                            this.audio_enabled_draft = !this.audio_enabled_draft;
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .p(px(10.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_panel())
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .child(
                                div()
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_size(px(font_size::SM))
                                    .text_color(t.text_primary)
                                    .child(s.set_audio_use_gpu),
                            )
                            .child(
                                div()
                                    .font_family(FONT_MONO)
                                    .text_size(px(font_size::XS))
                                    .text_color(t.text_muted)
                                    .child(if self.audio_use_gpu_draft {
                                        s.set_audio_gpu_on
                                    } else {
                                        s.set_audio_gpu_off
                                    }),
                            ),
                    )
                    .child(settings_btn(
                        SharedString::from("set-audio-toggle-gpu"),
                        if self.audio_use_gpu_draft {
                            "GPU"
                        } else {
                            "CPU"
                        },
                        self.audio_use_gpu_draft,
                        false,
                        &t,
                        cx.listener(|this, _, _, cx| {
                            this.audio_use_gpu_draft = !this.audio_use_gpu_draft;
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_muted)
                            .child(s.set_audio_profile),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap(px(6.0))
                            .child(settings_btn(
                                SharedString::from("set-audio-prof-turbo"),
                                "whisper-turbo",
                                self.audio_profile_draft != "whisper-large",
                                false,
                                &t,
                                cx.listener(|this, _, _, cx| {
                                    "whisper-turbo".clone_into(&mut this.audio_profile_draft);
                                    cx.notify();
                                }),
                            ))
                            .child(settings_btn(
                                SharedString::from("set-audio-prof-large"),
                                "whisper-large",
                                self.audio_profile_draft == "whisper-large",
                                false,
                                &t,
                                cx.listener(|this, _, _, cx| {
                                    "whisper-large".clone_into(&mut this.audio_profile_draft);
                                    cx.notify();
                                }),
                            )),
                    ),
            )
            .child(field_box(
                s.set_audio_max_secs,
                self.audio_max_secs_input.clone(),
                &t,
            ))
            .child(
                div().flex().flex_row().child(settings_btn(
                    SharedString::from("set-save-audio"),
                    if self.busy {
                        s.set_saving
                    } else {
                        s.set_audio_save
                    },
                    true,
                    self.busy,
                    &t,
                    cx.listener(|this, _, _, cx| this.save_audio_settings(cx)),
                )),
            )
            .into_any_element()
    }
}

/// Lightweight helper passing read access into [`SettingsModal::build_profile_upsert_request`].
pub struct AppContextRead<'a, T> {
    app: &'a Context<'a, T>,
}

impl Render for SettingsModal {
    #[allow(clippy::too_many_lines)]
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.theme;
        let s = i18n::strings(self.locale_draft);
        let body = match self.active_tab {
            SettingsTab::Profiles => self.render_profiles_tab(cx),
            SettingsTab::Triage => self.render_triage_tab(cx),
            SettingsTab::General => self.render_general_tab(cx),
            SettingsTab::GpuGate => self.render_gpu_gate_tab(cx),
            SettingsTab::Faces => self.render_faces_tab(cx),
        };

        let mut tab_nav = div()
            .w(px(210.0))
            .flex_shrink_0()
            .h_full()
            .p(px(12.0))
            .bg(t.rail)
            .border_r_1()
            .border_color(t.border_hairline)
            .flex()
            .flex_col()
            .gap(px(4.0));

        for &tab in SettingsTab::ALL {
            let active = self.active_tab == tab;
            let label = tab.label(self.locale_draft);
            tab_nav = tab_nav.child(
                div()
                    .id(SharedString::from(format!("settings-tab-{tab:?}")))
                    .px(px(10.0))
                    .py(px(7.0))
                    .bg(if active { t.brass_subtle } else { t.rail })
                    .border_1()
                    .border_color(if active { t.brass } else { t.rail })
                    .rounded(Theme::radius_control())
                    .font_family(FONT_SANS)
                    .text_size(px(font_size::SM))
                    .font_weight(if active {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::NORMAL
                    })
                    .text_color(if active { t.brass } else { t.text_secondary })
                    .hover(|s| s.bg(t.hover).text_color(t.text_primary))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.active_tab = tab;
                        cx.notify();
                    }))
                    .child(label),
            );
        }

        div()
            .id("casier-settings-backdrop")
            .absolute()
            .inset_0()
            .occlude()
            .p(px(28.0))
            .bg(gpui::rgba(0x0909_0BE0))
            .flex()
            .items_center()
            .justify_center()
            .on_scroll(|_, _, cx| cx.stop_propagation())
            .on_click(cx.listener(|_, _, _, cx| {
                cx.emit(SettingsModalEvent::Close);
            }))
            .child(
                div()
                    .id("casier-settings-dialog")
                    .w_full()
                    .h_full()
                    .max_w(px(980.0))
                    .max_h(px(720.0))
                    .bg(t.canvas)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_panel())
                    .overflow_hidden()
                    .flex()
                    .flex_col()
                    .on_click(|_, _, cx| cx.stop_propagation())
                    // Header
                    .child(
                        div()
                            .h(px(42.0))
                            .flex_shrink_0()
                            .px(px(14.0))
                            .bg(t.chrome)
                            .border_b_1()
                            .border_color(t.border_hairline)
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .font_family(FONT_MONO)
                                            .text_size(px(10.0))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(t.brass)
                                            .child(s.set_title),
                                    )
                                    .child(
                                        div()
                                            .font_family(FONT_MONO)
                                            .text_size(px(font_size::XS))
                                            .text_color(t.text_muted)
                                            .child(if self.loading {
                                                s.set_loading
                                            } else {
                                                "casierd · hot-swap via UDS"
                                            }),
                                    ),
                            )
                            .child(settings_btn(
                                SharedString::from("settings-close-btn"),
                                s.set_close,
                                false,
                                false,
                                &t,
                                cx.listener(|_, _, _, cx| {
                                    cx.emit(SettingsModalEvent::Close);
                                }),
                            )),
                    )
                    // Body split
                    .child(
                        div()
                            .flex_1()
                            .min_h_0()
                            .w_full()
                            .flex()
                            .flex_row()
                            .overflow_hidden()
                            .child(tab_nav)
                            .child(
                                div()
                                    .id("casier-settings-scroll")
                                    .flex_1()
                                    .min_w_0()
                                    .h_full()
                                    .overflow_y_scroll()
                                    .p(px(16.0))
                                    .flex()
                                    .flex_col()
                                    .gap(px(12.0))
                                    .when_some(self.feedback.as_ref(), |el, fb| {
                                        let (col, msg) = match fb {
                                            Ok(s) => (t.status_ok, s.clone()),
                                            Err(e) => (t.status_error, e.clone()),
                                        };
                                        el.child(
                                            div()
                                                .px(px(10.0))
                                                .py(px(6.0))
                                                .bg(t.card)
                                                .border_1()
                                                .border_color(col)
                                                .rounded(Theme::radius_control())
                                                .font_family(FONT_MONO)
                                                .text_size(px(font_size::XS))
                                                .text_color(col)
                                                .child(msg),
                                        )
                                    })
                                    .child(body),
                            ),
                    ),
            )
    }
}

fn section_heading(title: &str, t: &Theme) -> impl IntoElement {
    div()
        .font_family(FONT_MONO)
        .text_size(px(10.0))
        .font_weight(gpui::FontWeight::SEMIBOLD)
        .text_color(t.text_muted)
        .child(title.to_owned())
}

fn field_box(label: &'static str, input: Entity<TextInput>, t: &Theme) -> impl IntoElement {
    div()
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .gap(px(4.0))
        .child(
            div()
                .font_family(FONT_MONO)
                .text_size(px(10.0))
                .text_color(t.text_secondary)
                .child(label),
        )
        .child(input)
}

fn settings_btn(
    id: SharedString,
    label: &'static str,
    accent: bool,
    disabled: bool,
    t: &Theme,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let theme = *t;
    div()
        .id(id)
        .px(px(9.0))
        .py(px(5.0))
        .bg(if accent { theme.brass_subtle } else { theme.card })
        .border_1()
        .border_color(if accent {
            theme.brass
        } else {
            theme.border_strong
        })
        .rounded(Theme::radius_control())
        .font_family(FONT_MONO)
        .text_size(px(10.0))
        .text_color(if disabled {
            theme.text_muted
        } else if accent {
            theme.brass
        } else {
            theme.text_primary
        })
        .hover(move |s| if disabled { s } else { s.bg(theme.hover) })
        .when(!disabled, |el| el.on_click(on_click))
        .child(label)
}
