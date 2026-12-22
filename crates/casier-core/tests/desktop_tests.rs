use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::Path;

use casier_core::desktop::{
    CASIER_ACTION_IDS, CASIER_UI_ACTION_ID, FileRevealer, MockFileRevealer, RevealOutcome,
    ThunarInspectStatus, inspect_thunar_actions, install_thunar_actions,
    install_thunar_actions_with_ui, path_to_file_uri, uninstall_thunar_actions,
};
use casier_core::{CoreError, Database};
use casier_protocol::api::ThunarActionMode;
use tempfile::tempdir;

const USER_UCA_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<actions>
<!-- Existing user comment must stay untouched -->
<action>
	<icon>utilities-terminal</icon>
	<name>Open Terminal Here</name>
	<submenu></submenu>
	<unique-id>1700000000000-1</unique-id>
	<command>exo-open --working-directory %f --launch TerminalEmulator</command>
	<description>Example for a custom action</description>
	<range></range>
	<patterns>*</patterns>
	<startup-notify/>
	<directories/>
</action>
</actions>
"#;

#[test]
fn path_to_file_uri_encodes_spaces_utf8_and_reserved_chars() {
    assert_eq!(
        path_to_file_uri(Path::new(
            "/home/baka/Biblioteca/Referências Visuais/a#1?b%2.png"
        ))
        .unwrap(),
        "file:///home/baka/Biblioteca/Refer%C3%AAncias%20Visuais/a%231%3Fb%252.png"
    );
    assert_eq!(
        path_to_file_uri(Path::new("/tmp/safe_name-1.0~x/file.txt")).unwrap(),
        "file:///tmp/safe_name-1.0~x/file.txt"
    );
    assert!(matches!(
        path_to_file_uri(Path::new("relative/file.txt")),
        Err(CoreError::InvalidInput(_))
    ));
}

#[tokio::test]
async fn mock_file_revealer_handles_shown_and_headless_unavailable() {
    let target = Path::new("/home/baka/Biblioteca/Referências Visuais/art #1.png");
    let mock = MockFileRevealer::new();

    let shown = mock.reveal(target).await.unwrap();
    assert_eq!(
        shown,
        RevealOutcome::Shown {
            path: target.to_path_buf(),
            uri: "file:///home/baka/Biblioteca/Refer%C3%AAncias%20Visuais/art%20%231.png"
                .to_owned(),
        }
    );
    assert_eq!(mock.revealed().len(), 1);

    mock.set_available(false);
    let unavailable = mock.reveal(target).await.unwrap();
    assert!(matches!(unavailable, RevealOutcome::Unavailable { .. }));
    assert_eq!(mock.revealed().len(), 1);
}

#[test]
fn thunar_creates_missing_uca_xml_and_dry_run_makes_no_writes() {
    let dir = tempdir().unwrap();
    let uca = dir.path().join("Thunar").join("uca.xml");
    let bin = Path::new("/usr/bin/casier");

    assert_eq!(inspect_thunar_actions(&uca), ThunarInspectStatus::Missing);

    let preview = install_thunar_actions(&uca, bin, true).unwrap();
    assert!(preview.dry_run);
    assert_eq!(preview.mode, ThunarActionMode::Install);
    assert_eq!(preview.actions_changed, CASIER_ACTION_IDS.len());
    assert!(preview.backup_path.is_none());
    assert!(!uca.exists());
    let xml_preview = preview.xml_preview.expect("dry run preview");
    for id in CASIER_ACTION_IDS {
        assert!(xml_preview.contains(id), "missing {id}");
    }

    let written = install_thunar_actions(&uca, bin, false).unwrap();
    assert!(!written.dry_run);
    assert!(written.backup_path.is_none());
    assert!(uca.exists());
    assert_eq!(
        inspect_thunar_actions(&uca),
        ThunarInspectStatus::Installed { count: 3 }
    );
}

#[test]
fn thunar_preserves_user_actions_comments_is_idempotent_and_uninstalls_only_casier() {
    let dir = tempdir().unwrap();
    let uca = dir.path().join("uca.xml");
    let bin = Path::new("/usr/bin/casier");
    std::fs::write(&uca, USER_UCA_XML).unwrap();

    assert_eq!(
        inspect_thunar_actions(&uca),
        ThunarInspectStatus::NoneInstalled
    );

    let installed = install_thunar_actions(&uca, bin, false).unwrap();
    assert_eq!(installed.actions_changed, 3);
    assert!(!installed.followed_symlink);
    let backup = installed.backup_path.expect("backup created");
    assert_eq!(std::fs::read_to_string(&backup).unwrap(), USER_UCA_XML);

    let content = std::fs::read_to_string(&uca).unwrap();
    assert!(content.contains("<!-- Existing user comment must stay untouched -->"));
    assert!(content.contains("<unique-id>1700000000000-1</unique-id>"));
    assert!(content.contains("<startup-notify/>"));
    assert!(content.contains("<directories/>"));
    for id in CASIER_ACTION_IDS {
        let needle = format!("<unique-id>{id}</unique-id>");
        assert_eq!(content.matches(&needle).count(), 1, "expected 1x {needle}");
    }

    // Reinstalling with same binary is idempotent (0 changes, no extra backup).
    let reinstall = install_thunar_actions(&uca, bin, false).unwrap();
    assert_eq!(reinstall.actions_changed, 0);
    assert!(reinstall.backup_path.is_none());
    assert_eq!(std::fs::read_to_string(&uca).unwrap(), content);

    // Uninstall dry-run does not modify disk.
    let uninstall_preview = uninstall_thunar_actions(&uca, true).unwrap();
    assert_eq!(uninstall_preview.actions_changed, 3);
    assert!(uninstall_preview.xml_preview.is_some());
    assert_eq!(std::fs::read_to_string(&uca).unwrap(), content);

    // Real uninstall removes only casier-* actions and keeps user action + comment.
    let removed = uninstall_thunar_actions(&uca, false).unwrap();
    assert_eq!(removed.mode, ThunarActionMode::Uninstall);
    assert_eq!(removed.actions_changed, 3);
    assert!(removed.backup_path.is_some());
    let after = std::fs::read_to_string(&uca).unwrap();
    assert!(after.contains("<!-- Existing user comment must stay untouched -->"));
    assert!(after.contains("<unique-id>1700000000000-1</unique-id>"));
    assert!(!after.contains("casier-ingest"));
    assert_eq!(
        inspect_thunar_actions(&uca),
        ThunarInspectStatus::NoneInstalled
    );
}

#[test]
fn thunar_escapes_xml_special_chars_in_binary_path() {
    let dir = tempdir().unwrap();
    let uca = dir.path().join("uca.xml");
    let tricky_bin = Path::new("/opt/a&b <c>\"d'/casier");

    let res = install_thunar_actions(&uca, tricky_bin, false).unwrap();
    assert_eq!(res.actions_changed, 3);
    let content = std::fs::read_to_string(&uca).unwrap();
    assert!(content.contains("&amp;"));
    assert!(content.contains("&lt;"));
    assert!(content.contains("&gt;"));
    assert!(content.contains("&quot;"));
    assert!(content.contains("&apos;"));
    // Resulting XML remains valid and inspectable by quick-xml.
    assert_eq!(
        inspect_thunar_actions(&uca),
        ThunarInspectStatus::Installed { count: 3 }
    );
}

#[test]
fn thunar_preserves_writable_symlink_and_rejects_dangling_or_readonly_targets() {
    let dir = tempdir().unwrap();
    let dotfiles_dir = dir.path().join("dotfiles");
    let thunar_dir = dir.path().join("config").join("Thunar");
    std::fs::create_dir_all(&dotfiles_dir).unwrap();
    std::fs::create_dir_all(&thunar_dir).unwrap();

    let real_target = dotfiles_dir.join("uca.xml");
    std::fs::write(&real_target, USER_UCA_XML).unwrap();
    let link_path = thunar_dir.join("uca.xml");
    symlink(&real_target, &link_path).unwrap();

    let res = install_thunar_actions(&link_path, Path::new("/usr/bin/casier"), false).unwrap();
    assert!(res.followed_symlink);
    assert_eq!(
        res.resolved_path,
        std::fs::canonicalize(&real_target).unwrap()
    );
    // Symlink itself must remain a symlink!
    assert!(
        std::fs::symlink_metadata(&link_path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    let backup = res.backup_path.expect("backup next to resolved target");
    assert_eq!(backup.parent(), real_target.parent());
    assert_eq!(std::fs::read_to_string(&backup).unwrap(), USER_UCA_XML);
    assert!(
        std::fs::read_to_string(&real_target)
            .unwrap()
            .contains("casier-ingest")
    );

    // Read-only target is rejected cleanly without breaking the symlink.
    let ro_target = dotfiles_dir.join("readonly.xml");
    std::fs::write(&ro_target, USER_UCA_XML).unwrap();
    let mut perms = std::fs::metadata(&ro_target).unwrap().permissions();
    perms.set_mode(0o444);
    std::fs::set_permissions(&ro_target, perms).unwrap();
    let ro_link = thunar_dir.join("ro_uca.xml");
    symlink(&ro_target, &ro_link).unwrap();
    assert!(matches!(
        install_thunar_actions(&ro_link, Path::new("/usr/bin/casier"), false),
        Err(CoreError::Validation(_))
    ));
    assert!(
        std::fs::symlink_metadata(&ro_link)
            .unwrap()
            .file_type()
            .is_symlink()
    );

    // Restore write permission so TempDir cleanup always succeeds cleanly.
    let mut rw_perms = std::fs::metadata(&ro_target).unwrap().permissions();
    rw_perms.set_mode(0o644);
    std::fs::set_permissions(&ro_target, rw_perms).unwrap();

    // Dangling symlink is rejected cleanly without deleting the symlink.
    let dangling = thunar_dir.join("dangling_uca.xml");
    symlink(dotfiles_dir.join("does-not-exist.xml"), &dangling).unwrap();
    assert!(matches!(
        install_thunar_actions(&dangling, Path::new("/usr/bin/casier"), false),
        Err(CoreError::Validation(_))
    ));
    assert!(
        std::fs::symlink_metadata(&dangling)
            .unwrap()
            .file_type()
            .is_symlink()
    );

    // Symlink into /nix/store is explicitly rejected (even if mocked path doesn't exist).
    assert!(matches!(
        install_thunar_actions(
            Path::new("/nix/store/00000000000000000000000000000000-uca/uca.xml"),
            Path::new("/usr/bin/casier"),
            false
        ),
        Err(CoreError::Validation(_))
    ));
}

#[test]
fn db_quick_check_and_wal_checkpoint_truncate() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("health.db");
    let db = Database::open(&db_path).unwrap();
    assert_eq!(db.quick_check().unwrap(), "ok");
    let (busy, _log, _checkpointed) = db.wal_checkpoint_truncate().unwrap();
    assert_eq!(busy, 0);

    let mem = Database::in_memory().unwrap();
    assert_eq!(mem.quick_check().unwrap(), "ok");
    assert_eq!(mem.wal_checkpoint_truncate().unwrap(), (0, 0, 0));
}

#[test]
fn thunar_install_with_ui_adds_idempotent_casier_inspect_and_cleanly_uninstalls() {
    let dir = tempdir().unwrap();
    let dotfiles_dir = dir.path().join("dotfiles");
    let thunar_dir = dir.path().join("config/Thunar");
    std::fs::create_dir_all(&dotfiles_dir).unwrap();
    std::fs::create_dir_all(&thunar_dir).unwrap();

    let target = dotfiles_dir.join("uca.xml");
    let initial = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<actions>\n<!-- user comment -->\n<action>\n\t<unique-id>user-custom</unique-id>\n\t<name>Custom</name>\n</action>\n</actions>\n";
    std::fs::write(&target, initial).unwrap();
    let link = thunar_dir.join("uca.xml");
    symlink(&target, &link).unwrap();

    let cli_bin = Path::new("/run/current-system/sw/bin/casier");
    let ui_bin = Path::new("/run/current-system/sw/bin/casier-ui");

    // Dry-run previews 4 actions including casier-inspect without mutating target.
    let preview = install_thunar_actions_with_ui(&link, cli_bin, Some(ui_bin), true).unwrap();
    assert_eq!(preview.actions_changed, 4);
    assert!(preview.followed_symlink);
    let preview_xml = preview.xml_preview.expect("dry-run xml preview");
    assert!(preview_xml.contains(CASIER_UI_ACTION_ID));
    assert!(preview_xml.contains("Inspect in casier"));
    assert!(preview_xml.contains("/run/current-system/sw/bin/casier-ui --item %f"));
    assert_eq!(std::fs::read_to_string(&target).unwrap(), initial);

    // Real install preserves symlink, creates backup, and writes all 4 actions.
    let installed = install_thunar_actions_with_ui(&link, cli_bin, Some(ui_bin), false).unwrap();
    assert_eq!(installed.actions_changed, 4);
    assert!(installed.backup_path.as_ref().is_some_and(|p| p.exists()));
    assert!(
        std::fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(
        inspect_thunar_actions(&link),
        ThunarInspectStatus::Installed { count: 4 }
    );
    let written = std::fs::read_to_string(&target).unwrap();
    assert!(written.contains("<!-- user comment -->"));
    assert!(written.contains("<unique-id>user-custom</unique-id>"));
    assert!(written.contains("<unique-id>casier-inspect</unique-id>"));
    assert!(written.contains("<icon>casier</icon>"));

    // Idempotent second run changes 0 actions.
    let second = install_thunar_actions_with_ui(&link, cli_bin, Some(ui_bin), false).unwrap();
    assert_eq!(second.actions_changed, 0);

    // Uninstall removes all 4 casier-* actions (including casier-inspect) while keeping user action.
    let removed = uninstall_thunar_actions(&link, false).unwrap();
    assert_eq!(removed.actions_changed, 4);
    let after = std::fs::read_to_string(&target).unwrap();
    assert!(!after.contains("casier-inspect"));
    assert!(after.contains("<unique-id>user-custom</unique-id>"));
    assert!(after.contains("<!-- user comment -->"));
}
