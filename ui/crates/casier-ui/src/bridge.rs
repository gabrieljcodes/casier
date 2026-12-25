//! Dedicated Tokio <-> GPUI bridge over `casier-client` (UDS keep-alive + SSE).
//!
//! GPUI runs on its own foreground/background executor (not Tokio), so all `tokio`/`hyper`
//! Unix Domain Socket I/O executes on a compact 2-thread Tokio runtime owned by [`DaemonBridge`].
//!
//! Key guarantees:
//! - Dropping [`DaemonBridge`] immediately cancels the SSE reconnect loop and shuts down the
//!   Tokio runtime within a bounded timeout (zero hanging exits or leaked threads in tests).
//! - Reconnecting (`SseEvent::Connected`) triggers a single coalesced `status + meta` hydration.
//! - `SseEvent::GpuStateChanged` uses a latest-wins slot + capacity-1 wakeup signal so bursts
//!   never accumulate stale telemetry backlog.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use casier_client::{CasierClient, ClientError};
use casier_protocol::{
    BundleChildrenResponse, ConfigResponse, GpuActionResponse, GpuTelemetry, InboxRequest,
    InboxResponse, IngestRequest, IngestResponse, ItemDetail, ListItemsQuery, ListItemsResponse,
    MetaResponse, MoveRequest, MoveResponse, PatchConfigRequest, PinResponse, SearchQuery,
    SearchResponse, SimilarFileRequest, SimilarQuery, SseEvent, StatusResponse, TestProfileRequest,
    TestProfileResponse, TranscribeResponse, UndoRequest, UndoResponse, UpsertProfileRequest,
};
use gpui::RenderImage;
use tokio::sync::{Notify, Semaphore, watch};
use uuid::Uuid;

use crate::desktop::{
    FileOpener, FileRevealer, OpenOutcome, RevealOutcome, UriClipboard, UriCopyOutcome,
    WlCopyUriClipboard, XdgFileOpener, ZbusFileRevealer,
};
use crate::state::ConnectionState;
use crate::thumbs::{decode_webp_preview_uncropped, decode_webp_to_render_image};

const BACKOFF_SCHEDULE_MS: &[u64] = &[250, 500, 1_000, 2_000, 5_000];
const EVENT_CHANNEL_CAPACITY: usize = 64;
const SHUTDOWN_TIMEOUT_MS: u64 = 300;
const MAX_CONCURRENT_THUMB_DECODES: usize = 3;

/// Handle that aborts its backing Tokio request/decode task immediately when dropped.
#[derive(Debug)]
pub struct CancellableOp {
    abort: tokio::task::AbortHandle,
}

impl Drop for CancellableOp {
    fn drop(&mut self) {
        self.abort.abort();
    }
}

/// Outcome error for thumbnail fetch + decode requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThumbFetchError {
    /// Daemon returned `404 Not Found` (cached negatively).
    NotFound,
    /// Temporary transport or decode error (eligible for later retry).
    Transient(String),
}

/// Non-telemetry events pushed from the Tokio I/O runtime into GPUI's foreground executor.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum BridgeEvent {
    /// UDS / SSE connection state changed.
    ConnectionChanged(ConnectionState),
    /// Coalesced initial or post-reconnect hydration finished.
    Hydrated {
        status: Box<StatusResponse>,
        meta: Box<MetaResponse>,
        config: Option<Box<ConfigResponse>>,
    },
    /// Item/ledger/job mutation observed on SSE (consumable by M8 catalog/meta refresh).
    CatalogSignal(SseEvent),
}

/// Latest-wins receiver for live `GpuStateChanged` telemetry ticks (zero backlog).
#[derive(Clone)]
pub struct LatestGpuReceiver {
    wakeup_rx: async_channel::Receiver<()>,
    slot: Arc<Mutex<Option<GpuTelemetry>>>,
}

impl LatestGpuReceiver {
    /// Waits for the next GPU telemetry update and takes the newest snapshot.
    ///
    /// Returns `None` once the bridge shuts down.
    pub async fn recv_latest(&self) -> Option<GpuTelemetry> {
        loop {
            self.wakeup_rx.recv().await.ok()?;
            let maybe = self
                .slot
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            if let Some(telemetry) = maybe {
                return Some(telemetry);
            }
        }
    }
}

/// Receivers handed to GPUI foreground tasks upon starting [`DaemonBridge`].
pub struct BridgeReceivers {
    /// Stream of connection, hydration, and catalog SSE events.
    pub events: async_channel::Receiver<BridgeEvent>,
    /// Latest-wins stream of `GpuStateChanged` snapshots.
    pub gpu_latest: LatestGpuReceiver,
}

/// Thin-client Tokio bridge managing UDS keep-alive requests and resilient SSE streaming.
pub struct DaemonBridge {
    client: CasierClient,
    revealer: Arc<dyn FileRevealer>,
    opener: Arc<dyn FileOpener>,
    uri_clipboard: Arc<dyn UriClipboard>,
    runtime: Option<tokio::runtime::Runtime>,
    shutdown_tx: watch::Sender<bool>,
    reconnect_notify: Arc<Notify>,
    rehydrate_in_flight: Arc<AtomicBool>,
    event_tx: async_channel::Sender<BridgeEvent>,
    thumb_decode_sem: Arc<Semaphore>,
}

impl DaemonBridge {
    /// Starts the dedicated 2-thread Tokio runtime and spawns the resilient SSE loop.
    ///
    /// # Panics
    /// Panics only if the OS refuses to spawn a 2-thread Tokio runtime.
    #[must_use]
    pub fn start(socket_path: impl Into<PathBuf>) -> (Self, BridgeReceivers) {
        Self::start_with_revealer(socket_path, Arc::new(ZbusFileRevealer))
    }

    /// Starts [`DaemonBridge`] with a custom [`FileRevealer`] (e.g. `MockFileRevealer` in tests).
    #[must_use]
    pub fn start_with_revealer(
        socket_path: impl Into<PathBuf>,
        revealer: Arc<dyn FileRevealer>,
    ) -> (Self, BridgeReceivers) {
        Self::start_with_desktop(socket_path, revealer, Arc::new(XdgFileOpener))
    }

    /// Starts [`DaemonBridge`] with custom [`FileRevealer`] and [`FileOpener`] implementations.
    #[must_use]
    pub fn start_with_desktop(
        socket_path: impl Into<PathBuf>,
        revealer: Arc<dyn FileRevealer>,
        opener: Arc<dyn FileOpener>,
    ) -> (Self, BridgeReceivers) {
        Self::start_with_desktop_full(
            socket_path,
            revealer,
            opener,
            Arc::new(WlCopyUriClipboard),
        )
    }

    /// Starts [`DaemonBridge`] with custom [`FileRevealer`], [`FileOpener`], and [`UriClipboard`].
    #[must_use]
    pub fn start_with_desktop_full(
        socket_path: impl Into<PathBuf>,
        revealer: Arc<dyn FileRevealer>,
        opener: Arc<dyn FileOpener>,
        uri_clipboard: Arc<dyn UriClipboard>,
    ) -> (Self, BridgeReceivers) {
        let socket_path = socket_path.into();
        let client = CasierClient::new(&socket_path);

        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("casier-ui-io")
            .enable_all()
            .build()
            .expect("build casier-ui Tokio I/O runtime");

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let reconnect_notify = Arc::new(Notify::new());
        let rehydrate_in_flight = Arc::new(AtomicBool::new(false));

        let (event_tx, event_rx) = async_channel::bounded(EVENT_CHANNEL_CAPACITY);
        let (gpu_wake_tx, gpu_wake_rx) = async_channel::bounded(1);
        let gpu_slot = Arc::new(Mutex::new(None));

        let ctx = SseLoopContext {
            socket_path,
            client: client.clone(),
            shutdown_rx,
            reconnect_notify: reconnect_notify.clone(),
            rehydrate_in_flight: rehydrate_in_flight.clone(),
            event_tx: event_tx.clone(),
            gpu_wake_tx,
            gpu_slot: gpu_slot.clone(),
        };
        runtime.spawn(run_sse_loop(ctx));

        let bridge = Self {
            client,
            revealer,
            opener,
            uri_clipboard,
            runtime: Some(runtime),
            shutdown_tx,
            reconnect_notify,
            rehydrate_in_flight,
            event_tx,
            thumb_decode_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_THUMB_DECODES)),
        };
        let receivers = BridgeReceivers {
            events: event_rx,
            gpu_latest: LatestGpuReceiver {
                wakeup_rx: gpu_wake_rx,
                slot: gpu_slot,
            },
        };
        (bridge, receivers)
    }

    /// Returns the shared keep-alive [`CasierClient`].
    #[must_use]
    pub const fn client(&self) -> &CasierClient {
        &self.client
    }

    /// Returns the configured daemon UDS socket path.
    #[must_use]
    pub fn socket_path(&self) -> &Path {
        self.client.socket_path()
    }

    /// Wakes the SSE backoff timer immediately to attempt reconnection now.
    pub fn trigger_reconnect(&self) {
        self.reconnect_notify.notify_one();
    }

    /// Triggers a single coalesced `GET /v1/status` + `GET /v1/meta` hydration if none is running.
    pub fn trigger_rehydrate(&self) {
        let Some(ref rt) = self.runtime else {
            return;
        };
        spawn_coalesced_rehydrate(
            rt.handle(),
            self.client.clone(),
            self.rehydrate_in_flight.clone(),
            self.event_tx.clone(),
            self.shutdown_tx.subscribe(),
        );
    }

    /// Executes an abortable `GET /v1/items` request on the Tokio runtime.
    #[must_use]
    pub fn fetch_list(
        &self,
        query: ListItemsQuery,
    ) -> (
        Option<CancellableOp>,
        async_channel::Receiver<Result<ListItemsResponse, String>>,
    ) {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return (None, rx);
        };
        let client = self.client.clone();
        let handle = rt.spawn(async move {
            let res = client.list_items(&query).await.map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        (
            Some(CancellableOp {
                abort: handle.abort_handle(),
            }),
            rx,
        )
    }

    /// Executes an abortable `GET /v1/search` request on the Tokio runtime.
    #[must_use]
    pub fn fetch_search(
        &self,
        query: SearchQuery,
    ) -> (
        Option<CancellableOp>,
        async_channel::Receiver<Result<SearchResponse, String>>,
    ) {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return (None, rx);
        };
        let client = self.client.clone();
        let handle = rt.spawn(async move {
            let res = client.search(&query).await.map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        (
            Some(CancellableOp {
                abort: handle.abort_handle(),
            }),
            rx,
        )
    }

    /// Fetches `GET /v1/thumbs/{id}` over the keep-alive UDS pool and decodes WebP → BGRA
    /// `RenderImage` off the UI thread, bounded by `MAX_CONCURRENT_THUMB_DECODES`.
    #[must_use]
    pub fn fetch_thumb_decoded(
        &self,
        item_id: Uuid,
        max_edge: u32,
    ) -> (
        CancellableOp,
        async_channel::Receiver<Result<Arc<RenderImage>, ThumbFetchError>>,
    ) {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err(ThumbFetchError::Transient(
                "daemon bridge stopped".to_owned(),
            )));
            let dummy = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("dummy rt")
                .spawn(async {});
            return (
                CancellableOp {
                    abort: dummy.abort_handle(),
                },
                rx,
            );
        };
        let client = self.client.clone();
        let sem = self.thumb_decode_sem.clone();
        let handle = rt.spawn(async move {
            let Ok(_permit) = sem.acquire_owned().await else {
                let _ = tx
                    .send(Err(ThumbFetchError::Transient(
                        "thumb decode semaphore closed".to_owned(),
                    )))
                    .await;
                return;
            };
            let bytes = match client.thumb_bytes(item_id).await {
                Ok(b) => b,
                Err(ClientError::Api { status, .. }) if status.as_u16() == 404 => {
                    let _ = tx.send(Err(ThumbFetchError::NotFound)).await;
                    return;
                }
                Err(err) => {
                    let _ = tx
                        .send(Err(ThumbFetchError::Transient(err.to_string())))
                        .await;
                    return;
                }
            };
            let decoded = tokio::task::spawn_blocking(move || {
                decode_webp_to_render_image(&bytes, max_edge)
            })
            .await;
            let res = match decoded {
                Ok(Ok(img)) => Ok(img),
                Ok(Err(err)) => Err(ThumbFetchError::Transient(err)),
                Err(join_err) => Err(ThumbFetchError::Transient(join_err.to_string())),
            };
            let _ = tx.send(res).await;
        });
        (
            CancellableOp {
                abort: handle.abort_handle(),
            },
            rx,
        )
    }

    /// Fetches high-resolution `GET /v1/items/{id}/preview?max_edge=&frame=` over UDS and
    /// decodes it uncropped off the UI thread for Quick Look / Lightbox.
    #[must_use]
    pub fn fetch_preview_decoded(
        &self,
        item_id: Uuid,
        max_edge: u32,
        frame: Option<u8>,
    ) -> (
        CancellableOp,
        async_channel::Receiver<Result<Arc<RenderImage>, ThumbFetchError>>,
    ) {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err(ThumbFetchError::Transient(
                "daemon bridge stopped".to_owned(),
            )));
            let dummy = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("dummy rt")
                .spawn(async {});
            return (
                CancellableOp {
                    abort: dummy.abort_handle(),
                },
                rx,
            );
        };
        let client = self.client.clone();
        let sem = self.thumb_decode_sem.clone();
        let handle = rt.spawn(async move {
            let Ok(_permit) = sem.acquire_owned().await else {
                let _ = tx
                    .send(Err(ThumbFetchError::Transient(
                        "preview decode semaphore closed".to_owned(),
                    )))
                    .await;
                return;
            };
            let bytes = match client
                .preview_bytes(item_id, Some(max_edge), frame.map(usize::from))
                .await
            {
                Ok(b) => b,
                Err(ClientError::Api { status, .. }) if status.as_u16() == 404 => {
                    let _ = tx.send(Err(ThumbFetchError::NotFound)).await;
                    return;
                }
                Err(err) => {
                    let _ = tx
                        .send(Err(ThumbFetchError::Transient(err.to_string())))
                        .await;
                    return;
                }
            };
            let decoded = tokio::task::spawn_blocking(move || {
                decode_webp_preview_uncropped(&bytes, max_edge)
            })
            .await;
            let res = match decoded {
                Ok(Ok(img)) => Ok(img),
                Ok(Err(err)) => Err(ThumbFetchError::Transient(err)),
                Err(join_err) => Err(ThumbFetchError::Transient(join_err.to_string())),
            };
            let _ = tx.send(res).await;
        });
        (
            CancellableOp {
                abort: handle.abort_handle(),
            },
            rx,
        )
    }

    /// Copies one or more local filesystem paths to the Wayland clipboard as `text/uri-list`
    /// via the configured [`UriClipboard`] (non-blocking `wl-copy` in production).
    #[must_use]
    pub fn copy_files_uri_list(
        &self,
        paths: Vec<PathBuf>,
    ) -> async_channel::Receiver<Result<UriCopyOutcome, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let clip = self.uri_clipboard.clone();
        rt.spawn(async move {
            let res = clip.copy_files(paths).await;
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Executes an abortable `GET /v1/items/{id}/children` fetch for bundle drill-down or filmstrip.
    #[must_use]
    pub fn fetch_bundle_children(
        &self,
        item_id: Uuid,
        subpath: Option<String>,
        recursive_images: bool,
    ) -> (
        CancellableOp,
        async_channel::Receiver<Result<BundleChildrenResponse, String>>,
    ) {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            let dummy = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("dummy rt")
                .spawn(async {});
            return (
                CancellableOp {
                    abort: dummy.abort_handle(),
                },
                rx,
            );
        };
        let client = self.client.clone();
        let handle = rt.spawn(async move {
            let res = client
                .bundle_children(item_id, subpath.as_deref(), recursive_images)
                .await
                .map_err(|e| e.to_string());
            let _ = tx.send(res).await;
        });
        (
            CancellableOp {
                abort: handle.abort_handle(),
            },
            rx,
        )
    }

    /// Fetches and decodes a `.webp` preview for a specific child file inside a bundle off the UI thread.
    #[must_use]
    pub fn fetch_bundle_child_preview_decoded(
        &self,
        item_id: Uuid,
        rel_path: String,
        max_edge: u32,
        cropped: bool,
    ) -> (
        CancellableOp,
        async_channel::Receiver<Result<Arc<RenderImage>, ThumbFetchError>>,
    ) {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err(ThumbFetchError::Transient(
                "daemon bridge stopped".to_owned(),
            )));
            let dummy = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("dummy rt")
                .spawn(async {});
            return (
                CancellableOp {
                    abort: dummy.abort_handle(),
                },
                rx,
            );
        };
        let client = self.client.clone();
        let sem = self.thumb_decode_sem.clone();
        let handle = rt.spawn(async move {
            let Ok(_permit) = sem.acquire_owned().await else {
                let _ = tx
                    .send(Err(ThumbFetchError::Transient(
                        "preview decode semaphore closed".to_owned(),
                    )))
                    .await;
                return;
            };
            let bytes = match client
                .bundle_child_preview_bytes(item_id, &rel_path, Some(max_edge))
                .await
            {
                Ok(b) => b,
                Err(ClientError::Api { status, .. }) if status.as_u16() == 404 => {
                    let _ = tx.send(Err(ThumbFetchError::NotFound)).await;
                    return;
                }
                Err(err) => {
                    let _ = tx
                        .send(Err(ThumbFetchError::Transient(err.to_string())))
                        .await;
                    return;
                }
            };
            let decoded = tokio::task::spawn_blocking(move || {
                if cropped {
                    decode_webp_to_render_image(&bytes, max_edge)
                } else {
                    decode_webp_preview_uncropped(&bytes, max_edge)
                }
            })
            .await;
            let res = match decoded {
                Ok(Ok(img)) => Ok(img),
                Ok(Err(err)) => Err(ThumbFetchError::Transient(err)),
                Err(join_err) => Err(ThumbFetchError::Transient(join_err.to_string())),
            };
            let _ = tx.send(res).await;
        });
        (
            CancellableOp {
                abort: handle.abort_handle(),
            },
            rx,
        )
    }

    /// Executes an abortable `GET /v1/items/{id}` detail fetch on the Tokio runtime.
    #[must_use]
    pub fn fetch_item_detail(
        &self,
        id: Uuid,
    ) -> (
        Option<CancellableOp>,
        async_channel::Receiver<Result<ItemDetail, String>>,
    ) {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return (None, rx);
        };
        let client = self.client.clone();
        let handle = rt.spawn(async move {
            let res = client.get_item(id).await.map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        (
            Some(CancellableOp {
                abort: handle.abort_handle(),
            }),
            rx,
        )
    }

    /// Executes an abortable `POST /v1/search/similar/{id}` query on the Tokio runtime.
    #[must_use]
    pub fn fetch_similar(
        &self,
        id: Uuid,
        query: SimilarQuery,
    ) -> (
        Option<CancellableOp>,
        async_channel::Receiver<Result<SearchResponse, String>>,
    ) {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return (None, rx);
        };
        let client = self.client.clone();
        let handle = rt.spawn(async move {
            let res = client
                .similar_item(id, &query)
                .await
                .map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        (
            Some(CancellableOp {
                abort: handle.abort_handle(),
            }),
            rx,
        )
    }

    /// Executes an abortable `POST /v1/search/similar-file` query on the Tokio runtime
    /// (triggered by dropping an image file onto the Omni-Search bar).
    #[must_use]
    pub fn fetch_similar_file(
        &self,
        path: PathBuf,
        limit: Option<usize>,
    ) -> (
        Option<CancellableOp>,
        async_channel::Receiver<Result<SearchResponse, String>>,
    ) {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return (None, rx);
        };
        let client = self.client.clone();
        let req = SimilarFileRequest { path, limit };
        let handle = rt.spawn(async move {
            let res = client
                .similar_file(&req)
                .await
                .map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        (
            Some(CancellableOp {
                abort: handle.abort_handle(),
            }),
            rx,
        )
    }

    /// Executes `POST /v1/ingest` for an inbound dropped local file on the Tokio runtime.
    #[must_use]
    pub fn ingest_file(
        &self,
        path: &Path,
    ) -> async_channel::Receiver<Result<IngestResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        let req = IngestRequest {
            path: path.to_string_lossy().into_owned(),
            origin_url: None,
            referrer_url: None,
            suggested_filename: None,
            tags: Vec::new(),
            category_slug: None,
            now: false,
            dry_run: false,
        };
        rt.spawn(async move {
            let res = client.ingest(&req).await.map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Resolves a local file path (including symlinks in `~/Downloads/Recentes`) to its
    /// tracked `casierd` item UUID via `GET /v1/items?path=...&limit=1` (100% Thin Client).
    #[must_use]
    pub fn resolve_item_by_path(
        &self,
        path: String,
    ) -> async_channel::Receiver<Result<Option<Uuid>, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        let query = ListItemsQuery {
            path: Some(path),
            limit: Some(1),
            ..ListItemsQuery::default()
        };
        rt.spawn(async move {
            let res = client
                .list_items(&query)
                .await
                .map(|resp| resp.items.into_iter().next().map(|s| s.item.id))
                .map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Executes `POST /v1/items/{id}/move` (recording `routing_feedback`) on the Tokio runtime.
    #[must_use]
    pub fn move_item(
        &self,
        id: Uuid,
        req: MoveRequest,
    ) -> async_channel::Receiver<Result<MoveResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client
                .move_item(id, &req)
                .await
                .map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Executes `POST /v1/items/{id}/pin` on the Tokio runtime.
    #[must_use]
    pub fn set_pin(
        &self,
        id: Uuid,
        pinned: bool,
    ) -> async_channel::Receiver<Result<PinResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client
                .set_pin(id, pinned)
                .await
                .map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Executes `POST /v1/undo` on the Tokio runtime.
    #[must_use]
    pub fn undo(
        &self,
        req: UndoRequest,
    ) -> async_channel::Receiver<Result<UndoResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client.undo(&req).await.map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Executes `POST /v1/inbox` on the Tokio runtime.
    #[must_use]
    pub fn inbox_add(
        &self,
        req: InboxRequest,
    ) -> async_channel::Receiver<Result<InboxResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client.inbox_add(&req).await.map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Invokes `org.freedesktop.FileManager1.ShowItems` via the bridge's Tokio runtime.
    #[must_use]
    pub fn reveal_path(
        &self,
        path: PathBuf,
    ) -> async_channel::Receiver<Result<RevealOutcome, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let revealer = self.revealer.clone();
        rt.spawn(async move {
            let res = revealer.reveal(&path).await;
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Launches a local file or URL in the default desktop app (`xdg-open`) via the Tokio runtime.
    #[must_use]
    pub fn open_external(
        &self,
        target: String,
    ) -> async_channel::Receiver<Result<OpenOutcome, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let opener = self.opener.clone();
        rt.spawn(async move {
            let res = opener.open(&target).await;
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Sends `POST /v1/items/{id}/transcribe` to enqueue on-demand `audio_transcribe`.
    #[must_use]
    pub fn transcribe_item(
        &self,
        item_id: Uuid,
    ) -> async_channel::Receiver<Result<TranscribeResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client
                .transcribe_item(item_id)
                .await
                .map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Executes `POST /v1/gpu/drain` on the Tokio runtime and returns a one-shot async receiver.
    #[must_use]
    pub fn gpu_drain(&self) -> async_channel::Receiver<Result<GpuActionResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client.gpu_drain().await.map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Executes `POST /v1/gpu/evict` on the Tokio runtime and returns a one-shot async receiver.
    #[must_use]
    pub fn gpu_evict(&self) -> async_channel::Receiver<Result<GpuActionResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client.gpu_evict().await.map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Queries `GET /v1/config` (redacted runtime config + profiles).
    #[must_use]
    pub fn fetch_config(&self) -> async_channel::Receiver<Result<ConfigResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client.get_config().await.map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Sends `PATCH /v1/config` (hot-swap active profile or update general/triage/GPU settings).
    #[must_use]
    pub fn patch_config(
        &self,
        req: PatchConfigRequest,
    ) -> async_channel::Receiver<Result<ConfigResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client
                .patch_config(&req)
                .await
                .map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Sends `POST /v1/config/profiles` to register a new local or remote VLM profile.
    #[must_use]
    pub fn create_profile(
        &self,
        req: UpsertProfileRequest,
    ) -> async_channel::Receiver<Result<ConfigResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client
                .create_profile(&req)
                .await
                .map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Sends `PUT /v1/config/profiles/{id}` to update an existing VLM profile.
    #[must_use]
    pub fn update_profile(
        &self,
        id: String,
        req: UpsertProfileRequest,
    ) -> async_channel::Receiver<Result<ConfigResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client
                .update_profile(&id, &req)
                .await
                .map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Sends `DELETE /v1/config/profiles/{id}` to remove an inactive VLM profile.
    #[must_use]
    pub fn delete_profile(
        &self,
        id: String,
    ) -> async_channel::Receiver<Result<ConfigResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client
                .delete_profile(&id)
                .await
                .map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Sends `POST /v1/config/profiles/test` to probe `/v1/models` on a remote endpoint.
    #[must_use]
    pub fn test_profile(
        &self,
        req: TestProfileRequest,
    ) -> async_channel::Receiver<Result<TestProfileResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client
                .test_profile(&req)
                .await
                .map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Queries `GET /v1/people` for named/unnamed/ignored people clusters.
    #[must_use]
    pub fn fetch_people(
        &self,
        query: casier_protocol::ListPeopleQuery,
    ) -> async_channel::Receiver<Result<casier_protocol::ListPeopleResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client
                .list_people(&query)
                .await
                .map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Sends `PATCH /v1/people/{id}` to name, rename, or ignore a person cluster.
    #[must_use]
    pub fn patch_person(
        &self,
        person_id: Uuid,
        req: casier_protocol::PatchPersonRequest,
    ) -> async_channel::Receiver<Result<casier_protocol::PersonSummary, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client
                .patch_person(person_id, &req)
                .await
                .map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Sends `POST /v1/people/merge` to merge `source_id` into `target_id`.
    #[must_use]
    pub fn merge_people(
        &self,
        req: casier_protocol::MergePeopleRequest,
    ) -> async_channel::Receiver<Result<casier_protocol::MergePeopleResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client
                .merge_people(&req)
                .await
                .map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Sends `POST /v1/faces/scan` to enqueue retroactive `cpu_faces` jobs.
    #[must_use]
    pub fn scan_faces(
        &self,
        req: casier_protocol::FacesScanRequest,
    ) -> async_channel::Receiver<Result<casier_protocol::FacesScanResponse, String>> {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err("daemon bridge stopped".to_owned()));
            return rx;
        };
        let client = self.client.clone();
        rt.spawn(async move {
            let res = client
                .scan_faces(&req)
                .await
                .map_err(|err| err.to_string());
            let _ = tx.send(res).await;
        });
        rx
    }

    /// Fetches and decodes a `96×96` `.webp` face avatar crop (`GET /v1/faces/{id}/crop`)
    /// into a BGRA `RenderImage` off the UI thread.
    #[must_use]
    pub fn fetch_face_crop_decoded(
        &self,
        face_id: Uuid,
    ) -> (
        CancellableOp,
        async_channel::Receiver<Result<Arc<RenderImage>, ThumbFetchError>>,
    ) {
        let (tx, rx) = async_channel::bounded(1);
        let Some(ref rt) = self.runtime else {
            let _ = tx.try_send(Err(ThumbFetchError::Transient(
                "daemon bridge stopped".to_owned(),
            )));
            let dummy = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("dummy rt")
                .spawn(async {});
            return (
                CancellableOp {
                    abort: dummy.abort_handle(),
                },
                rx,
            );
        };
        let client = self.client.clone();
        let sem = self.thumb_decode_sem.clone();
        let handle = rt.spawn(async move {
            let Ok(_permit) = sem.acquire_owned().await else {
                let _ = tx
                    .send(Err(ThumbFetchError::Transient(
                        "decode semaphore closed".to_owned(),
                    )))
                    .await;
                return;
            };
            let bytes = match client.face_crop_bytes(face_id).await {
                Ok(b) => b,
                Err(ClientError::Api { status, .. }) if status.as_u16() == 404 => {
                    let _ = tx.send(Err(ThumbFetchError::NotFound)).await;
                    return;
                }
                Err(err) => {
                    let _ = tx
                        .send(Err(ThumbFetchError::Transient(err.to_string())))
                        .await;
                    return;
                }
            };
            let decoded = tokio::task::spawn_blocking(move || {
                crate::thumbs::decode_webp_preview_uncropped(&bytes, 96)
            })
            .await;
            match decoded {
                Ok(Ok(img)) => {
                    let _ = tx.send(Ok(img)).await;
                }
                Ok(Err(err)) => {
                    let _ = tx.send(Err(ThumbFetchError::Transient(err))).await;
                }
                Err(err) => {
                    let _ = tx
                        .send(Err(ThumbFetchError::Transient(err.to_string())))
                        .await;
                }
            }
        });
        (
            CancellableOp {
                abort: handle.abort_handle(),
            },
            rx,
        )
    }

    /// Explicitly signals shutdown and terminates worker threads immediately.
    pub fn shutdown(&mut self) {
        let _ = self.shutdown_tx.send(true);
        self.reconnect_notify.notify_waiters();
        self.event_tx.close();
        if let Some(rt) = self.runtime.take() {
            rt.shutdown_timeout(Duration::from_millis(SHUTDOWN_TIMEOUT_MS));
        }
    }
}

impl Drop for DaemonBridge {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct SseLoopContext {
    socket_path: PathBuf,
    client: CasierClient,
    shutdown_rx: watch::Receiver<bool>,
    reconnect_notify: Arc<Notify>,
    rehydrate_in_flight: Arc<AtomicBool>,
    event_tx: async_channel::Sender<BridgeEvent>,
    gpu_wake_tx: async_channel::Sender<()>,
    gpu_slot: Arc<Mutex<Option<GpuTelemetry>>>,
}

async fn run_sse_loop(mut ctx: SseLoopContext) {
    let mut attempt: u32 = 0;

    loop {
        if *ctx.shutdown_rx.borrow() {
            break;
        }

        let stream_client = ctx.client.clone();
        let event_tx = ctx.event_tx.clone();
        let gpu_wake_tx = ctx.gpu_wake_tx.clone();
        let gpu_slot = ctx.gpu_slot.clone();
        let rehydrate_flag = ctx.rehydrate_in_flight.clone();
        let rehydrate_client = ctx.client.clone();
        let rehydrate_shutdown = ctx.shutdown_rx.clone();
        let handle = tokio::runtime::Handle::current();

        let stream_fut = stream_client.stream_events(move |ev| -> Result<bool, ClientError> {
            if *rehydrate_shutdown.borrow() {
                return Ok(false);
            }
            match ev {
                SseEvent::Connected { version } => {
                    let _ = event_tx.try_send(BridgeEvent::ConnectionChanged(
                        ConnectionState::Connected { version },
                    ));
                    spawn_coalesced_rehydrate(
                        &handle,
                        rehydrate_client.clone(),
                        rehydrate_flag.clone(),
                        event_tx.clone(),
                        rehydrate_shutdown.clone(),
                    );
                }
                SseEvent::GpuStateChanged { telemetry } => {
                    // Latest-wins overwrite + capacity-1 wakeup: zero stale backlog.
                    *gpu_slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(telemetry);
                    let _ = gpu_wake_tx.try_send(());
                }
                SseEvent::Heartbeat { .. } => {}
                other => {
                    let _ = event_tx.try_send(BridgeEvent::CatalogSignal(other));
                }
            }
            Ok(true)
        });

        let outcome = tokio::select! {
            biased;
            () = wait_for_shutdown(&mut ctx.shutdown_rx) => break,
            res = stream_fut => res,
        };

        if *ctx.shutdown_rx.borrow() {
            break;
        }

        let next_state = match outcome {
            Ok(()) => {
                attempt = attempt.saturating_add(1);
                ConnectionState::Reconnecting {
                    attempt,
                    last_error: "SSE stream closed by casierd".to_owned(),
                }
            }
            Err(ClientError::DaemonUnavailable { socket, source }) => {
                attempt = attempt.saturating_add(1);
                if attempt == 1 {
                    ConnectionState::Offline {
                        socket_path: socket,
                        reason: source.to_string(),
                    }
                } else {
                    ConnectionState::Reconnecting {
                        attempt,
                        last_error: format!("socket {}: {source}", ctx.socket_path.display()),
                    }
                }
            }
            Err(err) => {
                attempt = attempt.saturating_add(1);
                ConnectionState::Reconnecting {
                    attempt,
                    last_error: err.to_string(),
                }
            }
        };

        let _ = ctx
            .event_tx
            .try_send(BridgeEvent::ConnectionChanged(next_state));

        let idx = usize::try_from(attempt.saturating_sub(1))
            .unwrap_or(BACKOFF_SCHEDULE_MS.len() - 1)
            .min(BACKOFF_SCHEDULE_MS.len() - 1);
        let delay = Duration::from_millis(BACKOFF_SCHEDULE_MS[idx]);

        tokio::select! {
            biased;
            () = wait_for_shutdown(&mut ctx.shutdown_rx) => break,
            () = ctx.reconnect_notify.notified() => {
                attempt = 0;
            }
            () = tokio::time::sleep(delay) => {}
        }
    }
}

fn spawn_coalesced_rehydrate(
    handle: &tokio::runtime::Handle,
    client: CasierClient,
    in_flight: Arc<AtomicBool>,
    event_tx: async_channel::Sender<BridgeEvent>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    if in_flight
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }

    handle.spawn(async move {
        struct Guard(Arc<AtomicBool>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _guard = Guard(in_flight);

        let fetch_fut = async {
            let (status_res, meta_res, cfg_res) =
                tokio::join!(client.status(), client.meta(), client.get_config());
            match (status_res, meta_res) {
                (Ok(status), Ok(meta)) => Some(BridgeEvent::Hydrated {
                    status: Box::new(status),
                    meta: Box::new(meta),
                    config: cfg_res.ok().map(Box::new),
                }),
                (Err(err), _) | (_, Err(err)) => {
                    tracing::debug!(error = %err, "coalesced re-hydration failed");
                    None
                }
            }
        };

        let maybe_event = tokio::select! {
            biased;
            () = wait_for_shutdown(&mut shutdown_rx) => None,
            ev = fetch_fut => ev,
        };

        if let Some(ev) = maybe_event {
            let _ = event_tx.send(ev).await;
        }
    });
}

async fn wait_for_shutdown(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::time::Instant;

    use casier_protocol::{CategoryMeta, GpuState, ViewCounts};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::UnixListener;

    use super::*;

    fn sample_telemetry(free_mib: u32) -> GpuTelemetry {
        GpuTelemetry {
            state: GpuState::Idle,
            device_name: Some("RTX 4060".to_owned()),
            free_vram_mib: Some(free_mib),
            total_vram_mib: Some(8192),
            util_instant_pct: Some(5),
            util_avg_pct: Some(4.5),
            util_window_secs: 8,
            active_profile: "fast".to_owned(),
            loaded_model: None,
            blocked_by_process: None,
            child_pid: None,
            preemptions: 0,
            is_remote: false,
            profile_label: None,
            active_job: None,
            recent_completions: Vec::new(),
            completed_session_count: 0,
            avg_secs_per_item: None,
            last_completed_filename: None,
            last_completed_category: None,
            last_completed_at: None,
            queue_pending: 0,
            cpu_queue_pending: 0,
        }
    }

    fn sample_status() -> StatusResponse {
        StatusResponse {
            version: "0.1.0-test".to_owned(),
            dry_run: false,
            uptime_secs: 42,
            gpu: sample_telemetry(7800),
            queued_jobs: 0,
            running_jobs: 0,
            failed_jobs: 0,
            total_items: 12,
            cooling_items: 2,
            needs_review_items: 1,
            watcher_active: true,
            cpu_ai: None,
        }
    }

    fn sample_meta() -> MetaResponse {
        MetaResponse {
            categories: vec![CategoryMeta {
                slug: "references-visual".to_owned(),
                folder: "Referências Visuais".to_owned(),
                description: "Visual refs".to_owned(),
                count: 5,
            }],
            counts: ViewCounts {
                total: 12,
                recent: 10,
                cooling: 2,
                needs_review: 1,
                inbox: 3,
                duplicates: 1,
                events: 1,
            },
            top_tags: Vec::new(),
            reserved_tags: Vec::new(),
        }
    }

    #[test]
    fn bridge_drops_cleanly_without_hanging_when_offline() {
        let sock = std::env::temp_dir().join(format!(
            "casier-ui-bridge-offline-{}.sock",
            uuid::Uuid::now_v7()
        ));
        let (bridge, receivers) = DaemonBridge::start(&sock);
        let started = Instant::now();
        drop(bridge);
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "DaemonBridge drop must terminate Tokio runtime promptly"
        );
        // Channel closes once bridge shuts down.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            while receivers.events.recv().await.is_ok() {}
            assert!(receivers.gpu_latest.recv_latest().await.is_none());
        });
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn bridge_hydrates_on_connect_coalesces_gpu_latest_wins_and_reconnects() {
        use std::fmt::Write as _;
        let sock = std::env::temp_dir().join(format!(
            "casier-ui-bridge-mock-{}.sock",
            uuid::Uuid::now_v7()
        ));
        let _ = std::fs::remove_file(&sock);

        let status_hits = Arc::new(AtomicUsize::new(0));
        let meta_hits = Arc::new(AtomicUsize::new(0));
        let sse_connections = Arc::new(AtomicUsize::new(0));

        let server_rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();

        let sock_server = sock.clone();
        let status_hits_srv = status_hits.clone();
        let meta_hits_srv = meta_hits.clone();
        let sse_conns_srv = sse_connections.clone();

        server_rt.spawn(async move {
            let listener = UnixListener::bind(&sock_server).expect("bind mock uds");
            let status_json = serde_json::to_string(&sample_status()).unwrap();
            let meta_json = serde_json::to_string(&sample_meta()).unwrap();

            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let status_json = status_json.clone();
                let meta_json = meta_json.clone();
                let status_hits_srv = status_hits_srv.clone();
                let meta_hits_srv = meta_hits_srv.clone();
                let sse_conns_srv = sse_conns_srv.clone();

                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let Ok(n) = stream.read(&mut buf).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let first_line = req.lines().next().unwrap_or("");

                    if first_line.starts_with("GET /v1/events") {
                        let conn_num = sse_conns_srv.fetch_add(1, Ordering::SeqCst) + 1;
                        let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\r\n";
                        let _ = stream.write_all(headers.as_bytes()).await;

                        let connected = serde_json::to_string(&SseEvent::Connected {
                            version: format!("0.1.0-conn{conn_num}"),
                        })
                        .unwrap();
                        let _ = stream
                            .write_all(format!("event: connected\ndata: {connected}\n\n").as_bytes())
                            .await;

                        // Emit a burst of 20 GPU telemetry updates in one write so latest-wins
                        // deterministically coalesces them without a per-frame syscall race.
                        let mut burst = String::new();
                        for idx in 1..=20_u32 {
                            let ev = serde_json::to_string(&SseEvent::GpuStateChanged {
                                telemetry: sample_telemetry(7000 + idx),
                            })
                            .unwrap();
                            let _ = write!(burst, "event: gpu_state_changed\ndata: {ev}\n\n");
                        }
                        let _ = stream.write_all(burst.as_bytes()).await;
                        let _ = stream.flush().await;
                        if conn_num == 1 {
                            // Force disconnect after first burst to test automatic SSE reconnect.
                            tokio::time::sleep(Duration::from_millis(60)).await;
                        } else {
                            tokio::time::sleep(Duration::from_secs(5)).await;
                        }
                    } else if first_line.starts_with("GET /v1/status") {
                        status_hits_srv.fetch_add(1, Ordering::SeqCst);
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
                            status_json.len(),
                            status_json
                        );
                        let _ = stream.write_all(resp.as_bytes()).await;
                    } else if first_line.starts_with("GET /v1/meta") {
                        meta_hits_srv.fetch_add(1, Ordering::SeqCst);
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
                            meta_json.len(),
                            meta_json
                        );
                        let _ = stream.write_all(resp.as_bytes()).await;
                    }
                });
            }
        });

        let (mut bridge, receivers) = DaemonBridge::start(&sock);

        let verify_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        verify_rt.block_on(async {
            let mut saw_conn1 = false;
            let mut saw_hydrated = false;
            let mut saw_reconnected_conn2 = false;

            let deadline = Instant::now() + Duration::from_secs(4);
            while Instant::now() < deadline && !(saw_conn1 && saw_hydrated && saw_reconnected_conn2)
            {
                if let Ok(Ok(ev)) =
                    tokio::time::timeout(Duration::from_millis(200), receivers.events.recv()).await
                {
                    match ev {
                        BridgeEvent::ConnectionChanged(ConnectionState::Connected { version }) => {
                            if version == "0.1.0-conn1" {
                                saw_conn1 = true;
                            } else if version == "0.1.0-conn2" {
                                saw_reconnected_conn2 = true;
                            }
                        }
                        BridgeEvent::Hydrated { status, meta, .. } => {
                            assert_eq!(status.total_items, 12);
                            assert_eq!(meta.counts.inbox, 3);
                            saw_hydrated = true;
                        }
                        _ => {}
                    }
                }
            }

            assert!(saw_conn1, "should observe initial SSE Connected");
            assert!(saw_hydrated, "should hydrate status + meta on Connected");
            assert!(
                saw_reconnected_conn2,
                "should automatically reconnect SSE after disconnect"
            );

            // Latest-wins GPU slot should deliver the final value (7020) in at most 2 wakes
            // (never accumulating a 20-item backlog).
            let mut wakes = 0_u32;
            let mut last_free = None;
            let gpu_deadline = Instant::now() + Duration::from_millis(500);
            while Instant::now() < gpu_deadline && last_free != Some(7020) {
                if let Ok(Some(tel)) = tokio::time::timeout(
                    Duration::from_millis(200),
                    receivers.gpu_latest.recv_latest(),
                )
                .await
                {
                    wakes += 1;
                    last_free = tel.free_vram_mib;
                }
            }
            assert_eq!(last_free, Some(7020));
            assert!(
                wakes <= 3,
                "latest-wins channel must coalesce 20-event bursts (got {wakes} wakes)"
            );
        });

        assert!(status_hits.load(Ordering::SeqCst) >= 1);
        assert!(meta_hits.load(Ordering::SeqCst) >= 1);
        assert!(sse_connections.load(Ordering::SeqCst) >= 2);

        bridge.shutdown();
        server_rt.shutdown_timeout(Duration::from_millis(200));
        let _ = std::fs::remove_file(&sock);
    }
}
