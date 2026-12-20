# syntax=docker/dockerfile:1
# FitVerse AI: website + API + headless Blender avatar pipeline in one image, CPU only.
#
#   docker build -t fitverse .
#   docker run -p 8000:8000 -v fitverse-data:/data fitverse
#
# Everything the server needs is downloaded and checksum-verified at build time: Blender, MPFB,
# the MakeHuman CC0 assets and the Marqo-FashionSigLIP ONNX model (2.3 GB to pull, 6.4 GB on disk).
# User data (database, avatars, try-ons, garment renders) lives in the /data volume.
# For a public server use docker-compose.yml (HTTPS via Caddy); see docs/DEPLOY.md.

ARG BASE_IMAGE=ubuntu:24.04
ARG NODE_IMAGE=node:22-bookworm-slim

# ---------------------------------------------------------------- website
FROM ${NODE_IMAGE} AS web
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json ./
COPY frontend/scripts ./scripts
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---------------------------------------------------------------- downloads (verified)
FROM ${BASE_IMAGE} AS assets
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git xz-utils zip \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /dl
# sha256  url  dest
COPY <<'EOF' /dl/files.txt
32949925325bb85ee4273ea4c05841aa7abad81c5549c1543409f6824bc182fe https://download.blender.org/release/Blender5.3/blender-5.3.1-linux-x64.tar.xz blender.tar.xz
b542127a8e25547c7c29c19f2d1d2adb9a664c80396ecd694095dbc8028a0107 https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip mh/system.zip
a5a723b0e84a109bb190fcfeac7f1de4138d875da3e30fe5b3340eac9f38bcd3 https://files.makehumancommunity.org/asset_packs/shirts01/shirts01_cc0.zip mh/shirts01.zip
e4e0ec60db34f279be291a83cfd7b342a7c5cf09bb7676682a5f39f4f6ac4ad9 https://files.makehumancommunity.org/asset_packs/pants01/pants01_cc0.zip mh/pants01.zip
293fa0c15e28e8dcea8dfff20cae31aa4b0d1268a6e6ba0a53a92ebb0f36c882 https://files.makehumancommunity.org/asset_packs/skirts01/skirts01_cc0.zip mh/skirts01.zip
f49ba54a3c93acd3c3307cc5a96cfc65daf8abfed9212a7e580791d821c9e93a https://files.makehumancommunity.org/asset_packs/dress01/dress01_cc0.zip mh/dress01.zip
ded3f70428505eabbf1f6d7b5f61196a7366ef20757103d276ad0ed336c35ada https://files.makehumancommunity.org/asset_packs/shoes01/shoes01_cc0.zip mh/shoes01.zip
a7e773846b27a699c45ba7e3978514b7fca420662d7e69e3b9226982f09f4a13 https://huggingface.co/Marqo/marqo-fashionSigLIP/resolve/c56244cc94f92419e8369fa71efdaf403b124ce8/onnx/vision_model.onnx fashion-siglip/vision_model.onnx
c1d501b23bddf27ba828c037b0780e44fdf47ca4c0b925ef190ab5bcf7aaf6e6 https://huggingface.co/Marqo/marqo-fashionSigLIP/resolve/c56244cc94f92419e8369fa71efdaf403b124ce8/onnx/text_model.onnx fashion-siglip/text_model.onnx
5bc9b16db0e7adf5c9a2bd57f8f9c8e6ebdaabe75679cc956d007f78036d5b4a https://huggingface.co/Marqo/marqo-fashionSigLIP/resolve/c56244cc94f92419e8369fa71efdaf403b124ce8/tokenizer.json fashion-siglip/tokenizer.json
EOF
RUN set -eu; while read -r sum url dest; do \
      mkdir -p "$(dirname "$dest")"; \
      curl -fsSL --retry 4 -o "$dest" "$url"; \
      echo "$sum  $dest" | sha256sum -c -; \
    done < files.txt
RUN mkdir -p /opt/blender && tar -xJf blender.tar.xz -C /opt/blender --strip-components=1 && rm blender.tar.xz
# MPFB 2.0.18 (GPL-3.0), pinned to the tag's commit, packaged as a Blender extension
RUN git clone --depth 1 --branch v2.0.18 https://github.com/makehumancommunity/mpfb2.git mpfb2 \
    && test "$(git -C mpfb2 rev-parse HEAD)" = d0a32e57a7f915cb2f2b95410e2117648c7bbb7e \
    && (cd mpfb2/src/mpfb && zip -qr /dl/mpfb.zip .)

# ---------------------------------------------------------------- runtime
# Ubuntu 24.04: Python 3.12 is its own, and it is the OS this was tested on.
FROM ${BASE_IMAGE}
# GL/X libraries for Blender and MediaPipe; Mesa's software renderer stands in for a GPU.
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.12 python3.12-venv \
      libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libglx-mesa0 libgles2 libopengl0 libglib2.0-0t64 libxt6t64 \
      libx11-6 libxext6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6 \
      libwayland-client0 libdecor-0-0 libgomp1 tini \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 fitverse
WORKDIR /app

ENV PATH=/opt/venv/bin:$PATH
COPY backend/requirements.lock backend/requirements.lock
RUN python3.12 -m venv /opt/venv && pip install --no-cache-dir -r backend/requirements.lock

COPY --from=assets /opt/blender /opt/blender
ENV BLENDER_EXE=/opt/blender/blender \
    MAKEHUMAN_DIR=/app/ml/makehuman/blender_user \
    BLENDER_USER_RESOURCES=/app/ml/makehuman/blender_user
RUN --mount=type=bind,from=assets,source=/dl,target=/dl \
    /opt/blender/blender -b --factory-startup --command extension install-file -r user_default -e /dl/mpfb.zip \
    && d=$MAKEHUMAN_DIR/extensions/.user/user_default/mpfb/data && mkdir -p "$d" \
    && for z in /dl/mh/*.zip; do python -m zipfile -e "$z" "$d"; done \
    && test -d "$d/skins" && test -d "$d/clothes" \
    && chown -R fitverse:fitverse /app/ml/makehuman
COPY --from=assets /dl/fashion-siglip /app/ml/models/fashion-siglip

COPY ml/blender ml/blender
COPY backend/app backend/app
COPY --from=web /src/frontend/dist frontend/dist

ENV DATA_DIR=/data \
    FASHION_MODEL_DIR=/app/ml/models/fashion-siglip \
    FRONTEND_DIST=/app/frontend/dist \
    AVATAR_ENGINE=makehuman \
    LOCAL_MODEL=off \
    API_DOCS=false \
    PYTHONUNBUFFERED=1 \
    FORWARDED_ALLOW_IPS=127.0.0.1 \
    ORT_DISABLE_TELEMETRY=1
RUN mkdir -p /data && chown fitverse:fitverse /data
USER fitverse
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status == 200 else 1)"
WORKDIR /app/backend
# One worker on purpose: Blender jobs run in-process, one at a time (see docs/DEPLOY.md).
ENTRYPOINT ["tini", "--"]
# FORWARDED_ALLOW_IPS: proxies whose X-Forwarded-For is believed (docker-compose.yml sets it).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", \
     "--proxy-headers", "--no-server-header"]
