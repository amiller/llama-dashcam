{
  description = "Nix-built Docker image for Hermes agent terminal backend — content-addressed, reproducible";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-24.11";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };

      # Rich Python env — everything the agent might want to use
      # All pinned by nixpkgs rev, content-addressed, reproducible
      python = pkgs.python311.withPackages (ps: with ps; [
        pip setuptools

        # data / math
        numpy scipy pandas sympy

        # visualization
        matplotlib pillow

        # web
        requests beautifulsoup4

        # formats
        pyyaml

        # media
        imageio

        # crypto/hashing
        cryptography
      ]);
    in {
      packages.${system} = {
        docker-image = pkgs.dockerTools.buildImage {
          name = "hermes-terminal";
          tag = "nix";

          copyToRoot = pkgs.buildEnv {
            name = "hermes-terminal-env";
            paths = with pkgs; [
              python
              nodejs_20
              ffmpeg
              ripgrep git curl wget
              coreutils bash gnugrep gnused gawk
              findutils gnutar gzip which less file
              cacert
            ];
            pathsToLink = [ "/bin" "/lib" "/share" "/etc" ];
          };

          config = {
            Cmd = [ "${pkgs.bash}/bin/bash" ];
            WorkingDir = "/workspace";
            Env = [
              "PATH=/bin:/usr/bin"
              "HOME=/root"
              "SSL_CERT_FILE=/etc/ssl/certs/combined-ca.pem"
              "NIX_SSL_CERT_FILE=/etc/ssl/certs/combined-ca.pem"
              "PYTHONDONTWRITEBYTECODE=1"
              "REQUESTS_CA_BUNDLE=/etc/ssl/certs/combined-ca.pem"
              "CURL_CA_BUNDLE=/etc/ssl/certs/combined-ca.pem"
              # Force matplotlib to not try to open display
              "MPLBACKEND=Agg"
            ];
          };

          extraCommands = ''
            mkdir -p workspace root tmp
            chmod 1777 tmp
          '';
        };

        default = self.packages.${system}.docker-image;
      };
    };
}
