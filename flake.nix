{
  description = "casier - local-first intelligent downloads organizer, hybrid search & chat-inbox";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        # Keep onnxruntime strictly CPU-only inside the dev shell;
        # GPU inference runs in an isolated llama-server subprocess.
        config = {
          cudaSupport = false;
        };
      };

      tesseractPkg = pkgs.tesseract.override {
        enableLanguages = [
          "eng"
          "por"
        ];
      };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          # Rust toolchain
          rustc
          cargo
          clippy
          rustfmt
          rust-analyzer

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
    };
}
