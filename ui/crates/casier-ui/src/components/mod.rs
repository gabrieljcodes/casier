//! Reusable Swiss Brutalism GPUI components for `casier-ui`.

pub mod capture_modal;
pub mod gpu_popover;
pub mod item_card;
pub mod move_picker;
pub mod quick_look;
pub mod settings_modal;
pub mod text_input;

pub use capture_modal::{
    CaptureModal, CaptureModalEvent, CaptureTab, InboxComposerEvent, InboxInlineComposer,
};
pub use gpu_popover::{GpuPillEvent, GpuPillView};
pub use item_card::{
    CARD_HEIGHT, CardCallbacks, LIST_ROW_HEIGHT, format_bytes, render_item_card,
    render_item_list_row,
};
pub use move_picker::{
    MovePicker, MovePickerEvent, MovePickerTarget, infer_extension,
    normalize_rename_preserving_ext,
};
pub use quick_look::{QuickLookEvent, QuickLookModal};
pub use settings_modal::{SettingsModal, SettingsModalEvent, SettingsTab};
pub use text_input::{TextInput, TextInputEvent, register_text_input_keybindings};
