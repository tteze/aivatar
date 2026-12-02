#!/bin/bash
set -ex

export LD_LIBRARY_PATH=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')

if [ -n "${HF_TOKEN}" ]; then
  uvx hf auth login --token "${HF_TOKEN}"
fi

# Compile (une seule fois grâce au volume /app/target) puis lance le serveur.
CARGO_TARGET_DIR=/app/target cargo install --features cuda moshi-server@0.6.4

# Chemin complet : le paquet Python `moshi` installe aussi un binaire `moshi-server`.
/root/.cargo/bin/moshi-server "$@"
