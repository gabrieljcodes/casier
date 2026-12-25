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
    {
      self,
      nixpkgs,
      rust-overlay,
    }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        overlays = [ rust-overlay.overlays.default ];
        # Keep onnxruntime strictly CPU-only inside the dev shell and packages;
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

      uiRustPlatform = pkgs.makeRustPlatform {
        cargo = uiRustToolchain;
        rustc = uiRustToolchain;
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
        whisper-cpp-vulkan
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

      casierPkg = pkgs.rustPlatform.buildRustPackage {
        pname = "casier";
        version = "0.1.0";
        src = pkgs.lib.cleanSource ./.;
        cargoLock.lockFile = ./Cargo.lock;

        nativeBuildInputs = with pkgs; [
          pkg-config
          cmake
          clang
          makeWrapper
        ];

        buildInputs = with pkgs; [
          openssl
          sqlite
          onnxruntime
        ];

        ORT_DYLIB_PATH = "${pkgs.onnxruntime}/lib/libonnxruntime.so";
        LIBCLANG_PATH = "${pkgs.libclang.lib}/lib";

        # Run full offline unit/integration tests during package build.
        checkInputs = [
          pkgs.ffmpeg
          pkgs.poppler-utils
          tesseractPkg
        ];

        postInstall = ''
          for bin in casierd casier; do
            if [ -x "$out/bin/$bin" ]; then
              wrapProgram "$out/bin/$bin" \
                --set-default ORT_DYLIB_PATH "${pkgs.onnxruntime}/lib/libonnxruntime.so" \
                --prefix PATH : "${pkgs.lib.makeBinPath [ pkgs.ffmpeg pkgs.poppler-utils tesseractPkg pkgs.whisper-cpp-vulkan ]}"
            fi
          done
        '';

        meta = with pkgs.lib; {
          description = "Local-first Downloads organizer, hybrid semantic search, and Chat-Inbox daemon & CLI";
          license = licenses.agpl3Only;
          platforms = [ system ];
          mainProgram = "casier";
        };
      };

      casierUiPkg = uiRustPlatform.buildRustPackage {
        pname = "casier-ui";
        version = "0.1.0";
        src = pkgs.lib.cleanSource ./.;
        cargoRoot = "ui";
        buildAndTestSubdir = "ui";
        cargoLock.lockFile = ./ui/Cargo.lock;

        nativeBuildInputs = with pkgs; [
          pkg-config
          cmake
          clang
          makeWrapper
        ];

        buildInputs = (with pkgs; [ openssl ]) ++ uiRuntimeLibs;

        LIBCLANG_PATH = "${pkgs.libclang.lib}/lib";
        CASIER_UI_FONTS_DIR = "${uiFontsDir}/share/fonts";

        postInstall = ''
          install -Dm644 assets/desktop/casier.desktop "$out/share/applications/casier.desktop"
          install -Dm644 assets/brand/casier-icon.svg "$out/share/icons/hicolor/scalable/apps/casier.svg"
          wrapProgram "$out/bin/casier-ui" \
            --prefix PATH : "${pkgs.lib.makeBinPath [ pkgs.wl-clipboard ]}" \
            --prefix LD_LIBRARY_PATH : "/run/opengl-driver/lib:${pkgs.lib.makeLibraryPath uiRuntimeLibs}" \
            --set-default CASIER_UI_FONTS_DIR "${uiFontsDir}/share/fonts"
        '';

        meta = with pkgs.lib; {
          description = "Native Linux/Wayland GPUI desktop client for casier";
          license = licenses.agpl3Only;
          platforms = [ system ];
          mainProgram = "casier-ui";
        };
      };

      hmModuleEval = pkgs.lib.evalModules {
        modules = [
          (
            { lib, ... }:
            {
              options = {
                assertions = lib.mkOption {
                  type = lib.types.listOf lib.types.attrs;
                  default = [ ];
                };
                home.packages = lib.mkOption {
                  type = lib.types.listOf lib.types.package;
                  default = [ ];
                };
                xdg.configHome = lib.mkOption {
                  type = lib.types.str;
                  default = "/home/test/.config";
                };
                xdg.configFile = lib.mkOption {
                  type = lib.types.attrsOf (lib.types.attrsOf lib.types.anything);
                  default = { };
                };
                systemd.user.services = lib.mkOption {
                  type = lib.types.attrsOf (lib.types.attrsOf lib.types.anything);
                  default = { };
                };
              };
            }
          )
          self.homeManagerModules.default
          {
            _module.args = { inherit pkgs; };
            services.casierd = {
              enable = true;
              package = pkgs.hello;
              settings.general.dry_run = true;
              ui = {
                enable = true;
                package = pkgs.hello;
              };
            };
          }
        ];
      };
    in
    {
      packages.${system} = {
        casier = casierPkg;
        casier-ui = casierUiPkg;
        default = casierPkg;
      };

      checks.${system} = {
        hm-module-eval =
          let
            cfg = hmModuleEval.config;
            hasService = cfg.systemd.user.services ? casierd;
            hasUiPkg = builtins.length cfg.home.packages == 1;
            hasConfig = cfg.xdg.configFile ? "casier/config.toml";
            allAssertsOk = builtins.all (a: a.assertion) cfg.assertions;
          in
          assert hasService && hasUiPkg && hasConfig && allAssertsOk;
          pkgs.runCommand "casier-hm-module-eval-ok" { } ''
            mkdir -p "$out"
            echo "hm-module-eval: ok (casierd + ui.enable validated)" > "$out/result"
          '';
      };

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
          defaultCasierPkg =
            self.packages.${pkgs.stdenv.hostPlatform.system}.casier
              or (pkgs.casier or (throw "services.casierd.package must be set to your casier package"));
          defaultUiPkg =
            self.packages.${pkgs.stdenv.hostPlatform.system}.casier-ui
              or (pkgs.casier-ui or (throw "services.casierd.ui.package must be set to your casier-ui package"));
        in
        {
          options.services.casierd = {
            enable = lib.mkEnableOption "casierd local-first Downloads organizer and hybrid search daemon";

            package = lib.mkOption {
              type = lib.types.package;
              default = defaultCasierPkg;
              description = "Package providing the casierd and casier binaries.";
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

            ui = {
              enable = lib.mkEnableOption "casier-ui native Linux/Wayland GPUI desktop client";

              package = lib.mkOption {
                type = lib.types.package;
                default = defaultUiPkg;
                description = "Package providing the wrapped casier-ui binary, desktop entry, and icon.";
              };
            };
          };

          config = lib.mkMerge [
            (lib.mkIf cfg.enable {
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
            })
            (lib.mkIf cfg.ui.enable {
              home.packages = [ cfg.ui.package ];
            })
          ];
        };
    };
}
