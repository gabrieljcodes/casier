{
  description = "casier - local-first intelligent downloads organizer, hybrid search & chat-inbox";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    { nixpkgs, rust-overlay, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        overlays = [ rust-overlay.overlays.default ];
        # Keep onnxruntime strictly CPU-only inside the dev shell;
        # GPU inference runs in an isolated llama-server subprocess.
        config = {
          cudaSupport = false;
        };
      };

      # GPUI 0.3.0 requires Rust >= 1.100.0 (stabilized `str::trim_prefix`).
      uiRustToolchain = pkgs.rust-bin.stable.latest.default.override {
        extensions = [
          "clippy"
          "rustfmt"
          "rust-analyzer"
          "rust-src"
        ];
      };

      tesseractPkg = pkgs.tesseract.override {
        enableLanguages = [
          "eng"
          "por"
        ];
      };

      baseNativeDeps = with pkgs; [
        # Build / native dependencies
        pkg-config
        openssl
        sqlite
        cmake
        clang
        libclang
        gcc

        # CPU AI, OCR, media & PDF extraction tools
        onnxruntime
        ffmpeg
        poppler-utils
        tesseractPkg
      ];

      basePackages =
        (with pkgs; [
          # Rust toolchain (Phase 1)
          rustc
          cargo
          clippy
          rustfmt
          rust-analyzer
        ])
        ++ baseNativeDeps;

      uiRuntimeLibs = with pkgs; [
        wayland
        libxkbcommon
        vulkan-loader
        fontconfig
        freetype
        libxcb
        libx11
        libxcursor
        libxi
        libxrandr
        libGL
      ];

      uiFontsDir = pkgs.symlinkJoin {
        name = "casier-ui-fonts";
        paths = [
          pkgs.inter
          pkgs.jetbrains-mono
        ];
      };
    in
    {
      devShells.${system} = {
        default = pkgs.mkShell {
          packages = basePackages;

          ORT_DYLIB_PATH = "${pkgs.onnxruntime}/lib/libonnxruntime.so";
          LIBCLANG_PATH = "${pkgs.libclang.lib}/lib";
          RUST_BACKTRACE = "1";

          shellHook = ''
            echo "casier devShell ready"
            echo "  rustc:       $(rustc --version)"
            echo "  cargo:       $(cargo --version)"
            echo "  onnxruntime: ${pkgs.onnxruntime.version} (CPU, ORT_DYLIB_PATH=$ORT_DYLIB_PATH)"
            echo "  tesseract:   $(tesseract --version 2>&1 | head -n1) [$(tesseract --list-langs 2>/dev/null | tail -n +2 | paste -sd, -)]"
            echo "  ffmpeg:      $(ffmpeg -version 2>&1 | head -n1)"
            echo "  pdftoppm:    $(pdftoppm -v 2>&1 | head -n1)"
            echo "  sqlite:      $(sqlite3 --version)"
          '';
        };

        ui = pkgs.mkShell {
          packages =
            [ uiRustToolchain ]
            ++ baseNativeDeps
            ++ uiRuntimeLibs
            ++ [
              pkgs.inter
              pkgs.jetbrains-mono
            ];

          ORT_DYLIB_PATH = "${pkgs.onnxruntime}/lib/libonnxruntime.so";
          LIBCLANG_PATH = "${pkgs.libclang.lib}/lib";
          CASIER_UI_FONTS_DIR = "${uiFontsDir}/share/fonts";
          LD_LIBRARY_PATH = "/run/opengl-driver/lib:${pkgs.lib.makeLibraryPath uiRuntimeLibs}";
          RUST_BACKTRACE = "1";

          shellHook = ''
            echo "casier UI devShell ready (Wayland + Vulkan + GPUI)"
            echo "  rustc:               $(rustc --version)"
            echo "  cargo:               $(cargo --version)"
            echo "  CASIER_UI_FONTS_DIR: $CASIER_UI_FONTS_DIR"
          '';
        };
      };

      # Optional Home Manager module (zero home-manager flake input required).
      homeManagerModules.default =
        {
          config,
          lib,
          pkgs,
          ...
        }:
        let
          cfg = config.services.casierd;
          tomlFormat = pkgs.formats.toml { };
          generatedConfig = tomlFormat.generate "casier-config.toml" cfg.settings;
          effectiveConfigPath =
            if cfg.configFile != null then
              cfg.configFile
            else if cfg.settings != { } then
              "${config.xdg.configHome}/casier/config.toml"
            else
              null;
          execArgs =
            [ "${lib.getExe' cfg.package "casierd"}" ]
            ++ lib.optionals (effectiveConfigPath != null) [
              "--config"
              effectiveConfigPath
            ];
        in
        {
          options.services.casierd = {
            enable = lib.mkEnableOption "casierd local-first Downloads organizer and hybrid search daemon";

            package = lib.mkOption {
              type = lib.types.package;
              default = pkgs.casier or (throw "services.casierd.package must be set to your casier package");
              description = "Package providing the casierd binary.";
            };

            configFile = lib.mkOption {
              type = lib.types.nullOr lib.types.str;
              default = null;
              description = "Explicit path to an existing config.toml passed to casierd via --config.";
            };

            settings = lib.mkOption {
              type = tomlFormat.type;
              default = { };
              description = "Declarative casier config.toml written to xdg.configHome/casier/config.toml when non-empty.";
            };

            extraEnv = lib.mkOption {
              type = lib.types.attrsOf lib.types.str;
              default = {
                RUST_LOG = "info";
              };
              description = "Extra environment variables passed to the casierd systemd user service.";
            };
          };

          config = lib.mkIf cfg.enable {
            assertions = [
              {
                assertion = !(cfg.configFile != null && cfg.settings != { });
                message = "services.casierd: set either configFile or settings, not both.";
              }
            ];

            xdg.configFile."casier/config.toml" = lib.mkIf (cfg.configFile == null && cfg.settings != { }) {
              source = generatedConfig;
            };

            systemd.user.services.casierd = {
              Unit = {
                Description = "casier local-first Downloads organizer and hybrid search daemon";
                After = [ "graphical-session.target" ];
                PartOf = [ "graphical-session.target" ];
              };

              Service = {
                Type = "notify";
                ExecStart = lib.escapeShellArgs execArgs;
                Restart = "on-failure";
                RestartSec = 5;
                TimeoutStopSec = 15;
                KillMode = "mixed";
                Environment = lib.mapAttrsToList (name: value: "${name}=${value}") cfg.extraEnv;
              };

              Install = {
                WantedBy = [ "default.target" ];
              };
            };
          };
        };
    };
}
